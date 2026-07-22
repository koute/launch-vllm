# SPDX-License-Identifier: Apache-2.0
"""Min-k sampling (arXiv:2604.11012) as a vLLM V1 logits processor.

Truncation from relative logit dynamics, decoupled from temperature: sort the
RAW logits descending, normalize the consecutive drops by the total dynamic
range, weight each drop by 1/rank, and cut at the largest weighted drop (the
"cliff"). A fallback k_min = tau / range guards against collapse to k=1 when
the distribution is nearly flat and has no distinct cliff. Because the
truncation is computed on raw logits, the kept set is invariant to the
sampling temperature applied afterwards.

Implementation: a full-vocab sort is avoided for larger batches. The cliff
search runs on the top-HEAD logits only (default 1024, env
SAMPLING_PLUGIN_MIN_K_HEAD), together with a per-row exactness certificate:
a drop at rank i carries weight 1/(i+1), so no tail drop can weigh more than
(head_min - row_min) / (range * head). Rows whose best head drop strictly
beats that bound (and whose k fits in the head) provably match the full
sort; the rare rows that don't (plateau of >= head near-equal logits, or
near-uniform rows with k_min > head) fall back to the full-sort kernel.
This cuts peak scratch ~45x at 64 rows x 152k vocab with bit-identical
results (verified end-to-end: identical seeded 256-token generations).
Because checking the certificate costs a small GPU->CPU sync each step, the
hybrid only engages at >= SAMPLING_PLUGIN_MIN_K_HYBRID_ROWS active rows
(default 8); below that the full sort is cheap anyway and stays sync-free.

Activation and hyperparameter per request (vllm_xargs):
  {"sampler": "min-k", "min_k_tau": 3.0}
Server-side default comes from SAMPLING_PLUGIN_MIN_K_TAU
(set by launch-vllm.py --min_k_tau). Paper default: tau = 3.0.
"""

import torch

from plugins._base import (
    Hyperparam,
    MethodSamplerBase,
    env_default,
    maybe_compile,
    parse_float,
    parse_int,
)

TAU_XARG = "min_k_tau"
# Implementation-tuning knobs (env-only, not per-request hyperparameters)
HEAD_ENV = "SAMPLING_PLUGIN_MIN_K_HEAD"
HYBRID_ROWS_ENV = "SAMPLING_PLUGIN_MIN_K_HYBRID_ROWS"
DEFAULT_HEAD = 1024
# Below this many active rows the full sort runs instead of the hybrid: its
# scratch is small there (~7.4 MB/row at 152k vocab) and the hybrid's
# per-step certificate sync costs latency, measured ~1.3 ms/step at batch-1
# on a contended GPU. At >= 8 rows the sync amortizes and the hybrid is
# both faster and ~45x lighter.
DEFAULT_HYBRID_ROWS = 8

_FMIN = torch.finfo(torch.float32).min


def _check_tau(tau: float) -> float:
    if tau <= 0:
        raise ValueError(f"{TAU_XARG} must be positive, got {tau}")
    return tau


def _min_k_plan(x: torch.Tensor, tau: torch.Tensor, pos: torch.Tensor,
                weights: torch.Tensor):
    """Full-sort truncation plan (sorted_idx, src); the caller scatters src
    back in place (sorted_idx is a permutation, so it overwrites every
    position). Pure function: mutating a graph input under torch.compile
    would make functionalization allocate a full-size buffer."""
    sorted_logits, sorted_idx = torch.sort(x, dim=-1, descending=True)
    # Earlier processors (min_tokens, logit_bias) may have already put -inf
    # in some rows; clamp a view for the range/drop arithmetic (clamp is
    # monotone, so clamping after the sort is equivalent). The raw sorted
    # values are what gets scattered back, so kept tokens keep their values.
    sc = sorted_logits.clamp_min(_FMIN)

    rng = sc[:, :1] - sc[:, -1:] + 1e-8  # [rows, 1]
    drops = (sc[:, :-1] - sc[:, 1:]) / rng
    cliff = (drops / weights).argmax(dim=-1)  # first max, as in reference

    k = cliff + 1
    k_min = (tau / rng.squeeze(1)).long()  # int() truncation, cf. reference
    k = torch.maximum(k, k_min).clamp(min=1, max=x.shape[-1])

    src = torch.where(pos.unsqueeze(0) < k.unsqueeze(1), sorted_logits,
                      float("-inf"))
    return sorted_idx, src


def _min_k_head_plan(x: torch.Tensor, tau: torch.Tensor, pos: torch.Tensor,
                     weights: torch.Tensor):
    """Head-only truncation plan (head_idx, src, certified).

    pos = arange(head), weights = arange(1, head). Certified rows are
    bit-identical to the full sort (a head weight strictly above the tail
    bound also settles argmax-first-occurrence semantics, and head ties
    resolve in the same sorted order). The caller fills certified rows with
    -inf and scatters src back; for uncertified rows src restores their own
    head values (a no-op), leaving them intact for the full-sort fallback.
    """
    n = pos.shape[0]
    head_raw, head_idx = torch.topk(x, n, dim=-1)  # sorted desc
    head = head_raw.clamp_min(_FMIN)
    row_min = x.min(dim=-1).values.clamp_min(_FMIN)

    rng = head[:, 0] - row_min + 1e-8  # [rows]
    drops = (head[:, :-1] - head[:, 1:]) / rng.unsqueeze(1)
    weighted = drops / weights
    best = weighted.max(dim=-1).values
    cliff = weighted.argmax(dim=-1)

    k = torch.maximum(cliff + 1, (tau / rng).long()).clamp(min=1)
    tail_bound = (head[:, -1] - row_min) / (rng * n)
    certified = (best > tail_bound) & (k <= n)

    keep = pos.unsqueeze(0) < k.unsqueeze(1)
    src = torch.where(keep | ~certified.unsqueeze(1), head_raw, float("-inf"))
    return head_idx, src, certified


_min_k_plan_c = maybe_compile(_min_k_plan)
_min_k_head_plan_c = maybe_compile(_min_k_head_plan)


class MinKLogitsProcessor(MethodSamplerBase):
    NAME = "min-k"
    PARAMS = (Hyperparam(TAU_XARG, 3.0, parse_float, _check_tau),)  # paper default

    def __init__(self, vllm_config, device, is_pin_memory):
        super().__init__(vllm_config, device, is_pin_memory)
        self.head = max(2, env_default(HEAD_ENV, DEFAULT_HEAD, parse_int))
        self.hybrid_min_rows = max(
            0, env_default(HYBRID_ROWS_ENV, DEFAULT_HYBRID_ROWS, parse_int))

    def _make_state(self, params, extra_args):
        return (self._resolve(extra_args)[TAU_XARG],)

    def _state_tensors(self, states):
        tau = torch.tensor([s[0] for s in states], device=self.device,
                           dtype=torch.float32)
        return (tau,)

    def _full_fill(self, x, tau):
        vocab = x.shape[-1]
        sorted_idx, src = _min_k_plan_c(x, tau, self._positions(vocab),
                                        self._positions_f(vocab)[1:])
        x.scatter_(1, sorted_idx, src)

    def _fill(self, x, state):
        (tau,) = state
        if x.shape[-1] <= self.head or x.shape[0] < self.hybrid_min_rows:
            self._full_fill(x, tau)
            return
        head_idx, src, certified = _min_k_head_plan_c(
            x, tau, self._positions(self.head), self._positions_f(self.head)[1:])
        x.masked_fill_(certified.unsqueeze(1), float("-inf"))
        x.scatter_(1, head_idx, src)
        # One-byte GPU->CPU sync per step; in exchange the full-vocab sort
        # (~7.4 MB/row scratch) only runs for rows the certificate cannot
        # vouch for, which realistic logit distributions essentially never
        # produce.
        if not bool(certified.all()):
            bad = (~certified).nonzero().flatten()
            xb = x[bad]
            self._full_fill(xb, tau[bad])
            x[bad] = xb
