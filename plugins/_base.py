# SPDX-License-Identifier: Apache-2.0
"""Shared infrastructure for the custom sampling-method logits processors.

Each sampling method (top-h, p-less, min-k) lives in its own module and
subclasses `MethodSamplerBase`. A request is processed by method NAME iff

  * the request carries vllm_xargs {"sampler": NAME}, or
  * the server-wide default sampler (--default_sampler on launch-vllm.py,
    forwarded via the SAMPLING_PLUGIN_DEFAULT_SAMPLER env var) is NAME and the
    request does not specify a "sampler" key at all.

A request can always force stock vLLM behavior with {"sampler": "default"}.

Greedy requests (temperature == 0) are never touched: all three methods are
pure truncations that keep the most-likely token, so they cannot change
greedy output.

Performance notes: per-request state tensors are cached and rebuilt only when
the batch composition changes; position/weight arange buffers are cached per
processor; when every batch row uses the method (the --default_sampler case)
the row gather/scatter is skipped entirely. Kernels write -inf into the
logits in place (no [rows, vocab] mask/softmax intermediates: top-h takes
topk on raw logits + a logsumexp, p-less works entirely in log space), and
can run under torch.compile — see maybe_compile.
"""

import os
from dataclasses import dataclass
from typing import Callable

import torch

from vllm import SamplingParams
from vllm.v1.sample.logits_processor.builtin import process_dict_updates
from vllm.v1.sample.logits_processor.interface import (
    BatchUpdate,
    LogitsProcessor,
)

SAMPLER_XARG = "sampler"
DEFAULT_SAMPLER_ENV = "SAMPLING_PLUGIN_DEFAULT_SAMPLER"
COMPILE_ENV = "SAMPLING_PLUGIN_COMPILE"

_GREEDY_EPS = 1e-5


def canon(name) -> str:
    """Normalize a sampler name: 'Top_H' -> 'top-h'."""
    return str(name).strip().lower().replace("_", "-")


def parse_float(value, key: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"vllm_xargs[{key!r}] must be a number, got {value!r}")


def parse_int(value, key: str) -> int:
    f = parse_float(value, key)
    if f != int(f):
        raise ValueError(f"vllm_xargs[{key!r}] must be an integer, got {value!r}")
    return int(f)


def parse_bool(value, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "yes", "on"):
            return True
        if v in ("0", "false", "no", "off"):
            return False
    raise ValueError(
        f"vllm_xargs[{key!r}] must be a boolean (1/0/'true'/'false'), got {value!r}"
    )


def env_default(var: str, fallback, parse):
    raw = os.environ.get(var)
    return fallback if raw is None or raw == "" else parse(raw, var)


@dataclass(frozen=True)
class Hyperparam:
    """One per-request tunable of a sampling method, declared in PARAMS.

    `key` triples as the vllm_xargs key, the launch-vllm.py CLI flag name,
    and (uppercased, with the SAMPLING_PLUGIN_ prefix) the env var carrying
    the server-wide default. The python type of `default` becomes the CLI
    type. Everything downstream — request validation (including rejection of
    misspelled method-prefixed keys), env/CLI wiring in launch-vllm.py, and
    default resolution — is derived from these declarations.
    """
    key: str
    default: object
    parse: Callable  # (value, key) -> parsed value, raises ValueError
    check: Callable = lambda v: v  # parsed value -> value, raises ValueError

    @property
    def env(self) -> str:
        return "SAMPLING_PLUGIN_" + self.key.upper()

    def from_value(self, value):
        return self.check(self.parse(value, self.key))

    def resolve_default(self):
        raw = os.environ.get(self.env)
        return self.default if raw is None or raw == "" else self.from_value(raw)


def maybe_compile(fn):
    """torch.compile(dynamic=True) unless SAMPLING_PLUGIN_COMPILE=0.

    Verified bit-identical to eager. Wall-clock is a wash (the kernels are
    dominated by softmax/topk/sort library calls), but fusion is a large
    transient-memory win at batch > 1: ~8x less peak scratch for p-less and
    ~2x for top-h at 64 rows x 152k vocab, because the [rows, vocab]
    intermediates (logits/temp, probs^2) never materialize. min-k is
    unaffected either way (its footprint is the full-vocab sort). Disable
    with SAMPLING_PLUGIN_COMPILE=0 (launch-vllm.py --sampler_compile=false).
    Compilation is lazy: the first request pays it once, then inductor's
    on-disk cache reuses the artifact across restarts.
    """
    if os.environ.get(COMPILE_ENV, "1").strip().lower() in ("0", "false", "no", "off"):
        return fn
    return torch.compile(fn, dynamic=True)


class MethodSamplerBase(LogitsProcessor):
    NAME: str = ""  # set by subclasses, e.g. "top-h"
    PARAMS: tuple[Hyperparam, ...] = ()

    # NAME -> subclass, populated by __init_subclass__. Complete in any
    # process that imported the plugin modules (vLLM's FQCN loader does so
    # in both the API and engine processes; plugins.discover() at launch).
    _registry: dict[str, type["MethodSamplerBase"]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls.NAME:
            MethodSamplerBase._registry[cls.NAME] = cls

    @classmethod
    def sampler_names(cls) -> tuple[str, ...]:
        return ("default", *sorted(MethodSamplerBase._registry))

    def __init__(self, vllm_config, device, is_pin_memory):
        del vllm_config, is_pin_memory
        self.device = torch.device(device)
        self.default_sampler = canon(os.environ.get(DEFAULT_SAMPLER_ENV, "default"))
        self.defaults = {p.key: p.resolve_default() for p in self.PARAMS}
        # persistent-batch index -> per-request state tuple
        self.rows: dict[int, tuple] = {}
        # caches, rebuilt lazily when the batch composition changes
        self._dirty = True
        self._idx_list: list[int] = []
        self._idx: torch.Tensor | None = None
        self._state = None
        self._pos: torch.Tensor | None = None
        self._pos_f: torch.Tensor | None = None

    def is_argmax_invariant(self) -> bool:
        # Truncation always keeps the top token, but returning False places us
        # in the pre-temperature stage of the sampler, where raw logits are
        # visible (min-k needs them; top-h/p-less apply the request's
        # temperature themselves). Greedy rows are skipped in _row_state.
        return False

    @classmethod
    def validate_params(cls, sampling_params: SamplingParams):
        ea = sampling_params.extra_args or {}
        choice = ea.get(SAMPLER_XARG)
        if choice is not None and canon(choice) not in cls.sampler_names():
            raise ValueError(
                f"vllm_xargs['sampler'] must be one of "
                f"{list(cls.sampler_names())}, got {choice!r}"
            )
        # This method's key namespace is its own: any key with our prefix
        # that is not a declared hyperparameter is a typo -> reject with 400
        # instead of silently ignoring it.
        prefix = cls.NAME.replace("-", "_") + "_"
        known = {p.key for p in cls.PARAMS}
        for key in ea:
            if key.startswith(prefix) and key not in known:
                raise ValueError(
                    f"unknown vllm_xargs key {key!r} for sampler "
                    f"{cls.NAME!r}; known keys: {sorted(known)}"
                )
        for p in cls.PARAMS:
            if p.key in ea:
                p.from_value(ea[p.key])

    def _resolve(self, extra_args: dict) -> dict:
        """Effective hyperparameter values: request xargs over server defaults."""
        return {p.key: (p.from_value(extra_args[p.key])
                        if p.key in extra_args else self.defaults[p.key])
                for p in self.PARAMS}

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        if process_dict_updates(self.rows, batch_update, self._row_state):
            self._dirty = True

    def _row_state(self, params: SamplingParams, prompt_ids, output_ids):
        del prompt_ids, output_ids
        ea = params.extra_args or {}
        choice = ea.get(SAMPLER_XARG)
        choice = canon(choice) if choice is not None else self.default_sampler
        if choice != self.NAME:
            return None
        if params.temperature < _GREEDY_EPS:
            return None  # greedy sampling: truncation can have no effect
        return self._make_state(params, ea)

    def _make_state(self, params: SamplingParams, extra_args: dict) -> tuple:
        raise NotImplementedError

    def _state_tensors(self, states: list[tuple]):
        """Turn row-state tuples into the device tensors `_fill` needs."""
        raise NotImplementedError

    def _fill(self, x: torch.Tensor, state) -> None:
        """Write -inf into removed tokens of the active rows `x`, in place."""
        raise NotImplementedError

    def _get_batch(self, num_rows: int):
        """(idx, state) for tracked rows among the `num_rows` logits rows.

        idx is None when the active rows are exactly 0..num_rows-1, enabling
        the gather-free full-batch path. Returns None when nothing applies.
        """
        if self._dirty:
            items = sorted(self.rows.items())
            self._idx_list = [i for i, _ in items]
            self._idx = torch.tensor(self._idx_list, device=self.device)
            self._state = self._state_tensors([s for _, s in items])
            self._dirty = False
        if not self._idx_list:
            return None
        if self._idx_list[-1] >= num_rows:
            # Tracked rows beyond this step's logits; filter for this step
            # only, leaving the cache intact.
            items = [(i, s) for i, s in sorted(self.rows.items()) if i < num_rows]
            if not items:
                return None
            idx = torch.tensor([i for i, _ in items], device=self.device)
            return idx, self._state_tensors([s for _, s in items])
        if len(self._idx_list) == num_rows:
            return None, self._state  # rows are exactly 0..num_rows-1
        return self._idx, self._state

    def _positions(self, size: int) -> torch.Tensor:
        """Cached arange(size) on the processor's device."""
        if self._pos is None or self._pos.numel() < size:
            self._pos = torch.arange(size, device=self.device)
        return self._pos[:size]

    def _positions_f(self, size: int) -> torch.Tensor:
        """Cached float32 arange(size) on the processor's device."""
        if self._pos_f is None or self._pos_f.numel() < size:
            self._pos_f = torch.arange(size, device=self.device,
                                       dtype=torch.float32)
        return self._pos_f[:size]

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.rows:
            return logits
        batch = self._get_batch(logits.shape[0])
        if batch is None:
            return logits
        idx, state = batch
        if idx is None:
            self._fill(logits, state)
        else:
            x = logits[idx]
            self._fill(x, state)
            logits[idx] = x
        return logits
