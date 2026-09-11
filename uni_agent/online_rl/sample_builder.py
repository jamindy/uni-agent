"""Build a per-turn ``RolloutSample`` (history in prompt, loss on this response)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from uni_agent.online_rl.tensors import build_base_tensors
from verl import DataProto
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
    extra_non_tensors: Optional[dict] = None,
) -> RolloutSample:
    """Build a single-row :class:`RolloutSample` from a captured turn.

    Neutral non-tensor keys: ``prm_score``, ``has_next_state``, ``turn``.
    Callers (e.g. OpenClaw) may pass ``extra_non_tensors`` for legacy aliases.
    """
    base = build_base_tensors(
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        response_logprobs=response_logprobs,
        pad_token_id=pad_token_id,
        prompt_length=prompt_length,
        response_length=response_length,
    )

    rm_scores_t = torch.zeros((1, response_length), dtype=torch.float32)
    rm_scores_t[0, base.valid_response_length - 1] = float(score)

    tensors = {**base.tensors, "rm_scores": rm_scores_t}

    non_tensors = {
        "uid": np.array([uid], dtype=object),
        "__num_turns__": np.array([1], dtype=np.int32),
        "min_global_steps": np.array([int(param_version)], dtype=object),
        "max_global_steps": np.array([int(param_version)], dtype=object),
        "prm_score": np.array([float(score)], dtype=object),
        "has_next_state": np.array([bool(has_next_state)], dtype=object),
        "turn": np.array([int(turn)], dtype=object),
    }
    if extra_non_tensors:
        non_tensors.update(extra_non_tensors)

    meta_info = {
        # Consumed by detach_utils.addition_process -> processing_times / tool_calls_times.
        "metrics": [{"generate_sequences": float(generate_seconds), "tool_calls": 0.0}],
    }

    full_batch = DataProto.from_dict(tensors=tensors, non_tensors=non_tensors, meta_info=meta_info)

    return RolloutSample(
        full_batch=full_batch,
        sample_id=sample_id,
        epoch=0,
        rollout_status=rollout_status or {},
    )
