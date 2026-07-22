# SPDX-License-Identifier: Apache-2.0
"""Top-H sampling (arXiv:2509.02510) as a vLLM V1 logits processor.

Entropy-bounded truncation: sort the temperature-scaled probabilities, take
the top_n candidates, and keep the shortest prefix whose cumulative entropy
mass stays within alpha times the entropy of the whole candidate set. This is
the greedy ECMM procedure of the paper and reproduces the reference
TopH_LogitsProcessor exactly (its stop rule reduces to
cum_entropy(kept) <= alpha * cum_entropy(top_n); at least one token is always
kept). Lower alpha -> tighter/more coherent, higher alpha -> more diverse.

Activation and hyperparameters per request (vllm_xargs):
  {"sampler": "top-h", "top_h_alpha": 0.4, "top_h_top_n": 100}
Server-side defaults come from SAMPLING_PLUGIN_TOP_H_ALPHA / SAMPLING_PLUGIN_TOP_H_TOP_N
(set by launch-vllm.py --top_h_alpha / --top_h_top_n).
"""

import torch

from plugins._base import (
    Hyperparam,
    MethodSamplerBase,
    maybe_compile,
    parse_float,
    parse_int,
)

ALPHA_XARG = "top_h_alpha"
TOP_N_XARG = "top_h_top_n"


def _check_alpha(alpha: float) -> float:
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"{ALPHA_XARG} must be in (0, 1], got {alpha}")
    return alpha


def _check_top_n(top_n: int) -> int:
    if top_n < 1:
        raise ValueError(f"{TOP_N_XARG} must be >= 1, got {top_n}")
    return top_n


def _top_h_plan(x: torch.Tensor, alpha: torch.Tensor, top_n: torch.Tensor,
                temp: torch.Tensor, pos: torch.Tensor):
    """Truncation plan (head_idx, src) for rows x; pos is arange(max_n).

    topk runs on the raw logits (softmax is monotone, so the order is the
    same) and only the head probabilities are formed via exp(l/T - lse), so
    no [rows, vocab] softmax output is materialized. The pure-function shape
    matters: the caller applies the [rows, vocab]-sized fill/scatter eagerly
    in place, because mutating a graph input under torch.compile makes
    functionalization allocate a full-size buffer.
    """
    head, head_idx = torch.topk(x, pos.shape[0], dim=-1)  # sorted desc
    lse = torch.logsumexp(x / temp, dim=-1, keepdim=True)
    probs = torch.exp(head / temp - lse)

    in_window = pos.unsqueeze(0) < top_n  # respect each row's own top_n
    # -p*ln(p), with entr(0) == 0; the reference uses log2 but the stop
    # rule below compares entropies against each other, so the base cancels
    ent = torch.special.entr(probs) * in_window
    cum = ent.cumsum(dim=-1)
    budget = alpha * cum[:, -1:]  # alpha * H(candidate set)

    # Keep the longest prefix with cum <= budget, at minimum 1 token.
    keep_count = ((cum <= budget) & in_window).sum(dim=-1).clamp(min=1)
    keep = pos.unsqueeze(0) < keep_count.unsqueeze(1)

    src = torch.where(keep, head, float("-inf"))
    return head_idx, src


_top_h_plan_c = maybe_compile(_top_h_plan)


class TopHLogitsProcessor(MethodSamplerBase):
    NAME = "top-h"
    # Paper defaults: alpha = 0.4 (Sec. 4), top_n = 100 (reference impl.)
    PARAMS = (
        Hyperparam(ALPHA_XARG, 0.4, parse_float, _check_alpha),
        Hyperparam(TOP_N_XARG, 100, parse_int, _check_top_n),
    )

    def _make_state(self, params, extra_args):
        v = self._resolve(extra_args)
        return (v[ALPHA_XARG], v[TOP_N_XARG], float(params.temperature))

    def _state_tensors(self, states):
        alpha = torch.tensor([s[0] for s in states], device=self.device,
                             dtype=torch.float32).unsqueeze(1)
        top_n = torch.tensor([s[1] for s in states],
                             device=self.device).unsqueeze(1)
        temp = torch.tensor([s[2] for s in states], device=self.device,
                            dtype=torch.float32).unsqueeze(1)
        max_top_n = max(s[1] for s in states)
        return alpha, top_n, temp, max_top_n

    def _fill(self, x, state):
        alpha, top_n, temp, max_top_n = state
        pos = self._positions(min(max_top_n, x.shape[-1]))
        head_idx, src = _top_h_plan_c(x, alpha, top_n, temp, pos)
        x.fill_(float("-inf"))
        x.scatter_(1, head_idx, src)
