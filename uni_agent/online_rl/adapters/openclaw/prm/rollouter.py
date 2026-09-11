"""OpenClaw RL rollouter: online-RL rollouter + OpenClaw PRM scorer."""

from __future__ import annotations

from typing import Optional

import ray
from omegaconf import OmegaConf

from uni_agent.online_rl.adapters.openclaw import scorers
from uni_agent.online_rl.adapters.openclaw.common.http import post_json as _post_json
from uni_agent.online_rl.adapters.openclaw.prm.sample_builder import build_rollout_sample
from uni_agent.online_rl.rollouter import _OnlineRLRollouterImpl


class _OpenClawRLRollouterImpl(_OnlineRLRollouterImpl):
    """OpenClaw Binary RL: next-state PRM judge + OpenClaw session protocol.

    Proxy/protocol/scorer classes come from ``rollout.custom.online_rl`` FQNs. This
    subclass only builds the GenRM-backed inner scorer and OpenClaw sample keys.
    """

    _sample_prefix = "openclaw"

    def _build_genrm_generate_fn(self):
        addr = getattr(self.reward_loop_manager, "reward_router_address", None)
        if not addr:
            return None
        rm_cfg = self.config.reward.reward_model
        model_name = rm_cfg.model_path
        prm_cfg = OmegaConf.select(self.config, "reward.reward_model.openclaw", default={}) or {}
        temperature = float(prm_cfg.get("temperature", 0.6))
        max_tokens = int(prm_cfg.get("max_tokens", 2048))

        async def _generate(messages: list[dict]) -> str:
            payload = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            out = await _post_json(f"http://{addr}/v1/chat/completions", payload)
            return out["choices"][0]["message"]["content"] or ""

        return _generate

    def _make_scorer(self) -> Optional[scorers.GenericPRMScorer]:
        """Hook: build the per-turn scorer (online: PRM majority-vote judge)."""
        generate_fn = self._build_genrm_generate_fn()
        if generate_fn is None:
            return None
        prm_cfg = OmegaConf.select(self.config, "reward.reward_model.openclaw", default={}) or {}
        prm_m = int(prm_cfg.get("prm_m", 3))
        return scorers.GenericPRMScorer(generate_fn, prm_m=prm_m)

    def _build_sample(self, *, session_id, turn, sample_id, uid, rollout_status, **kwargs):
        """Hook: build the per-turn ``RolloutSample`` (online: reward-only)."""
        rollout_cfg = self.config.actor_rollout_ref.rollout
        return build_rollout_sample(
            prompt_ids=kwargs["prompt_ids"],
            response_ids=kwargs["response_ids"],
            response_logprobs=kwargs["response_logprobs"],
            score=kwargs["score"],
            sample_id=sample_id,
            uid=uid,
            pad_token_id=self.tokenizer.pad_token_id,
            prompt_length=rollout_cfg.prompt_length,
            response_length=rollout_cfg.response_length,
            param_version=self._current_param_version,
            rollout_status=rollout_status,
            turn=turn,
            has_next_state=kwargs.get("has_next_state", True),
        )


OpenClawRLRollouter = ray.remote(num_cpus=10, max_concurrency=100)(_OpenClawRLRollouterImpl)
