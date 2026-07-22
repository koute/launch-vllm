#!/usr/bin/env -S uv run --pre

import os
import json

os.nice(20)

import sys
from pathlib import Path
from dataclasses import make_dataclass
from typing import Literal
from jsonargparse import CLI

cwd = Path(os.path.dirname(os.path.abspath(__file__)))
os.chdir(cwd)

os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cwd / "compile_cache" / "torch")
os.environ["TRITON_CACHE_DIR"] = str(cwd / "compile_cache" / "triton")
os.environ["VLLM_CACHE_ROOT"] = str(cwd / "compile_cache" / "vllm")
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "1"
os.environ["TORCHINDUCTOR_AUTOGRAD_CACHE"] = "1"

os.environ["VLLM_DO_NOT_TRACK"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"

import torch

torch.backends.fp32_precision = "tf32"
torch.backends.cuda.matmul.fp32_precision = "tf32"
torch.backends.cudnn.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "tf32"
torch.backends.cudnn.rnn.fp32_precision = "tf32"

import vllm
import uvloop

from vllm.entrypoints.serve.utils.api_utils import cli_env_setup
from vllm.entrypoints.openai.api_server import run_server
from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
from vllm.utils.argparse_utils import FlexibleArgumentParser

import plugins
from plugins._base import COMPILE_ENV, DEFAULT_SAMPLER_ENV

METHODS = plugins.discover()

def _make_args_class():
    fields = [
        ("host", str, "127.0.0.1"),
        ("port", int, 9001),
        ("seed", int, 234785107),
        ("enforce_eager", bool, False),
        ("cfg", Path),
        ("default_sampler", Literal[tuple(("default", *METHODS))], "default"),
        ("sampler_compile", bool, True),
    ]

    for method in METHODS.values():
        for hp in method.PARAMS:
            fields.append((hp.key, type(hp.default), hp.default))
    return make_dataclass("Args", fields, kw_only=True)

def _dashed_to_underscored(argv):
    out = []
    for arg in argv:
        if arg.startswith("--"):
            key, sep, val = arg.partition("=")
            arg = "--" + key[2:].replace("-", "_") + sep + val
        out.append(arg)
    return out

if __name__ == '__main__':
    sys.argv[1:] = _dashed_to_underscored(sys.argv[1:])
    cmdline_args = CLI(_make_args_class(), as_positional=False)
    with open(cmdline_args.cfg, "r") as fp:
        config = json.loads(fp.read())

    spec_decode = any(
        arg.split("=", 1)[0] in ("--speculative-config", "--speculative_config")
        for arg in config["args"]
    )

    if spec_decode and cmdline_args.default_sampler != "default":
        sys.exit(f"error: --default_sampler={cmdline_args.default_sampler} needs the "
                 "sampling plugins, which vLLM does not support with speculative "
                 "decoding (config has --speculative-config)")
    if spec_decode:
        print("speculative decoding config: custom sampling plugins disabled", file=sys.stderr)
    else:
        os.environ[DEFAULT_SAMPLER_ENV] = cmdline_args.default_sampler
        os.environ[COMPILE_ENV] = "1" if cmdline_args.sampler_compile else "0"
        for method in METHODS.values():
            for hp in method.PARAMS:
                os.environ[hp.env] = str(getattr(cmdline_args, hp.key))
        os.environ["PYTHONPATH"] = os.pathsep.join([str(cwd)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))

    cli_env_setup()
    parser = FlexibleArgumentParser(description="vLLM OpenAI-Compatible RESTful API server.")
    parser = make_arg_parser(parser)
    # .venv/lib/python3.12/site-packages/vllm/engine/arg_utils.py
    args = [
        "--host", (cmdline_args.host),
        "--port", str(cmdline_args.port),
        "--seed", str(cmdline_args.seed),
        "--download-dir", str(cwd / "models"),
        "--enable-prefix-caching",
        "--scheduling-policy", "priority",
        "--async-scheduling",
        "--enforce-eager", str(cmdline_args.enforce_eager),
    ]

    if not spec_decode:
        args += ["--logits-processors"] + [
            f"{m.__module__}:{m.__qualname__}" for m in METHODS.values()]

        if cmdline_args.default_sampler != "default":
            args += ["--override-generation-config", json.dumps({"temperature": 1.0, "top_p": 1.0, "top_k": 0})]

    args = args + config["args"]
    args = parser.parse_args(args)
    validate_parsed_serve_args(args)
    uvloop.run(run_server(args))
