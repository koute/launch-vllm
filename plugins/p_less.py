# SPDX-License-Identifier: Apache-2.0
"""p-less sampling (arXiv:2509.23234) as a vLLM V1 logits processor.

Hyperparameter-free truncation: with p the temperature-scaled token
probabilities, admit every token whose probability is at least the collision
probability sum(p^2) (the "p-less" threshold). The threshold is derived from
the whole distribution each step and guarantees a non-empty candidate set
(max(p) >= sum(p^2) always). The relaxed "p-less-norm" variant uses
(V*sum(p^2) - 1) / (V - 1), admitting more tokens; the paper recommends it
for tasks favoring diversity over coherence.

Activation per request (vllm_xargs):
  {"sampler": "p-less"}                    # p-less
  {"sampler": "p-less", "p_less_norm": 1}  # p-less-norm
Server-side default variant comes from SAMPLING_PLUGIN_P_LESS_NORM
(set by launch-vllm.py --p_less_norm).
"""

import torch

from plugins._base import (
    Hyperparam,
    MethodSamplerBase,
    maybe_compile,
    parse_bool,
)

NORM_XARG = "p_less_norm"


def _p_less_fill(x: torch.Tensor, norm: torch.Tensor,
                 temp: torch.Tensor) -> torch.Tensor:
    """In-place truncation of rows x (fp32), computed entirely in log space.

    With a = l/T and lse_k = logsumexp(k*a): sum(p^2) = exp(lse2 - 2*lse1)
    and p_i < thr  <=>  a_i < lse1 + log(thr), so the method needs only two
    reductions and a fused compare -- the softmax is never materialized.
    """
    a = x / temp
    lse1 = torch.logsumexp(a, dim=-1, keepdim=True)
    lse2 = torch.logsumexp(2.0 * a, dim=-1, keepdim=True)
    p_sq = torch.exp(lse2 - 2.0 * lse1)  # collision probability sum(p^2)

    vocab = x.shape[-1]
    threshold = torch.where(
        norm, ((vocab * p_sq - 1.0) / (vocab - 1.0)).clamp_min(0.0), p_sq)
    cutoff = lse1 + threshold.log()  # log(0) -> -inf removes nothing

    # In exact arithmetic max(p) >= threshold always; the amax clause keeps
    # that guarantee under float rounding (never drop the argmax / its ties).
    amax = a.max(dim=-1, keepdim=True).values
    x.masked_fill_((a < cutoff) & (a < amax), float("-inf"))
    return x


_p_less_fill_c = maybe_compile(_p_less_fill)


class PLessLogitsProcessor(MethodSamplerBase):
    NAME = "p-less"
    PARAMS = (Hyperparam(NORM_XARG, False, parse_bool),)

    def _make_state(self, params, extra_args):
        return (self._resolve(extra_args)[NORM_XARG], float(params.temperature))

    def _state_tensors(self, states):
        norm = torch.tensor([s[0] for s in states], device=self.device,
                            dtype=torch.bool).unsqueeze(1)
        temp = torch.tensor([s[1] for s in states], device=self.device,
                            dtype=torch.float32).unsqueeze(1)
        return norm, temp

    def _fill(self, x, state):
        norm, temp = state
        _p_less_fill_c(x, norm, temp)
