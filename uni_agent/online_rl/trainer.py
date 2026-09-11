"""Online RL trainer for verl ``fully_async_policy`` (reward-direct advantage)."""

from __future__ import annotations

import ray
from omegaconf import OmegaConf

from verl.experimental.fully_async_policy.fully_async_trainer import (
    FullyAsyncTrainer as _FullyAsyncTrainerActor,
)
from verl.utils.debug import marked_timer

_FullyAsyncTrainerBase = _FullyAsyncTrainerActor.__ray_actor_class__


class _OnlineRLTrainerImpl(_FullyAsyncTrainerBase):
    """Broadcast the signed per-sample score onto every response token."""

    def _metrics_prefix(self) -> str:
        cfg = OmegaConf.select(self.config, "actor_rollout_ref.rollout.custom.online_rl", default={}) or {}
        prefix = cfg.get("metrics_prefix") if hasattr(cfg, "get") else None
        return str(prefix or "online_rl")

    def _fit_compute_advantage(self, batch):
        metrics = self.metrics
        timing_raw = self.timing_raw
        reward_tensor = self.reward_tensor  # [B, response_len], score on the last response token

        with marked_timer("adv", timing_raw, color="brown"):
            batch.batch["token_level_scores"] = reward_tensor
            batch.batch["token_level_rewards"] = reward_tensor

            response_mask = batch.batch["response_mask"].to(reward_tensor.dtype)
            seq_score = reward_tensor.sum(dim=-1, keepdim=True)  # [B, 1]
            advantages = seq_score * response_mask
            batch.batch["advantages"] = advantages
            batch.batch["returns"] = advantages

            scores = seq_score.squeeze(-1)
            if scores.numel() > 0:
                prefix = self._metrics_prefix()
                metrics[f"{prefix}/reward_mean"] = scores.mean().item()
                metrics[f"{prefix}/reward_pos_frac"] = (scores > 0).float().mean().item()
                metrics[f"{prefix}/reward_neg_frac"] = (scores < 0).float().mean().item()
                metrics[f"{prefix}/learnable_frac"] = (scores != 0).float().mean().item()
        return batch


OnlineRLTrainer = ray.remote(num_cpus=10)(_OnlineRLTrainerImpl)
