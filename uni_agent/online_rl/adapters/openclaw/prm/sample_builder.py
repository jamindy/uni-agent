"""Convert a captured OpenClaw main turn into a verl ``RolloutSample``."""

from __future__ import annotations

from typing import Optional

import numpy as np

from uni_agent.online_rl.sample_builder import build_rollout_sample as _build_rollout_sample
from uni_agent.online_rl.tensors import left_pad as _left_pad  # noqa: F401  (back-compat re-export)
from uni_agent.online_rl.tensors import right_pad as _right_pad  # noqa: F401  (back-compat re-export)
from verl.experimental.fully_async_policy.detach_utils import RolloutSample


def build_rollout_sample(
    *,
    prompt_ids: list[int],
    response_ids: list[int],
    response_logprobs: list[float],
    score: float,
    sample_id: str,
    uid: str,
    pad_token_id: int,
    prompt_length: int,
    response_length: int,
    param_version: int,
    rollout_status: Optional[dict] = None,
    generate_seconds: float = 0.0,
    turn: int = 0,
    has_next_state: bool = True,
) -> RolloutSample:
    """Build a single-row :class:`RolloutSample` from a captured main turn.

    Neutral keys (``prm_score`` / ``has_next_state`` / ``turn``) plus OpenClaw
    aliases used by existing dumps and eval.
    """
    return _build_rollout_sample(
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        response_logprobs=response_logprobs,
        score=score,
        sample_id=sample_id,
        uid=uid,
        pad_token_id=pad_token_id,
        prompt_length=prompt_length,
        response_length=response_length,
        param_version=param_version,
        rollout_status=rollout_status,
        generate_seconds=generate_seconds,
        turn=turn,
        has_next_state=has_next_state,
        extra_non_tensors={
            "openclaw_prm_score": np.array([float(score)], dtype=object),
            "openclaw_has_next_state": np.array([bool(has_next_state)], dtype=object),
            "openclaw_turn": np.array([int(turn)], dtype=object),
        },
    )
