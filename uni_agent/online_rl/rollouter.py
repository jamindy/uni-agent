"""Client-driven online RL rollouter for verl ``fully_async_policy``."""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import time
from uuid import uuid4

import ray
from omegaconf import OmegaConf

from uni_agent.gateway.config import GatewayActorConfig
from uni_agent.gateway.manager import GatewayManager
from uni_agent.online_rl.protocol import DefaultClientProtocol
from uni_agent.online_rl.proxy import OnlineRLProxy
from uni_agent.online_rl.sample_builder import build_rollout_sample
from uni_agent.online_rl.scorer import ExternalRewardScorer
from verl.experimental.fully_async_policy.fully_async_rollouter import (
    FullyAsyncRollouter as _FullyAsyncRollouterActor,
)
from verl.trainer.ppo.utils import need_reward_model
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.tracking import ValidationGenerationsLogger

logger = logging.getLogger(__name__)

_FullyAsyncRollouterBase = _FullyAsyncRollouterActor.__ray_actor_class__


class _OnlineRLRollouterImpl(_FullyAsyncRollouterBase):
    """Implementation class (decorated with ``@ray.remote`` below).

    Subclasses customise only the per-turn data path via the template-method
    hooks :meth:`_make_scorer`, :meth:`_make_server` and :meth:`_build_sample`;
    the shared proxy launch (:meth:`_start_proxy`) and MessageQueue submission
    (:meth:`_submit_sample`) live here once.

    ``__init__`` does not call ``super()``: the parent always builds a
    dataloader from ``data.train_files``. Online traffic is client-driven.
    """

    _sample_prefix = "online"

    def __init__(self, config, tokenizer, processor=None, device_name=None):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine

        assert not self.hybrid_engine
        assert self.config.data.train_batch_size == 0, "train_batch_size must be zero"
        assert self.config.data.gen_batch_size == 1, "gen_batch_size must be one"
        assert self.config.async_training.staleness_threshold >= 0, "staleness_threshold must larger than 0"
        assert self.config.async_training.trigger_parameter_sync_step >= 1, (
            "trigger_parameter_sync_step must larger or equal than 1"
        )

        self.use_reference_policy = False
        self.use_rm = need_reward_model(self.config)
        if self.use_rm:
            assert self.config.reward.reward_model.enable_resource_pool, (
                "GenRM in fully async mode requires standalone mode (enable_resource_pool=True)."
            )
        self.use_critic = False
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )
        self.ref_in_actor = False
        self.kl_ctrl_in_reward = False
        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)
        self._init_dump_executor()

        self._validate_config()
        self.train_dataloader = None
        self.val_dataloader = None
        total_rollout_steps = self.config.rollout.get("total_rollout_steps", None)
        assert total_rollout_steps is not None and int(total_rollout_steps) > 0, (
            "online training requires rollout.total_rollout_steps > 0"
        )
        self.total_rollout_steps = int(total_rollout_steps)
        self.total_train_steps = None
        print(f"[{type(self).__name__}] online mode: skipping dataset, total_rollout_steps={self.total_rollout_steps}")

        self.message_queue_client = None
        self.async_rollout_manager = None
        self._hybrid_worker_group = None

        self.staleness_threshold = config.async_training.get("staleness_threshold", 1)
        self.require_batches = config.async_training.require_batches
        self.required_samples = config.actor_rollout_ref.actor.ppo_mini_batch_size * self.require_batches
        self.concurrent_samples_per_replica = config.async_training.get("concurrent_samples_per_replica", 16)
        self.max_required_samples = None
        self.max_concurrent_samples = None
        self.max_queue_size = None

        self.total_generated_samples = 0
        self.staleness_samples = 0
        self.dropped_stale_samples = 0
        self.processed_sample_count = 0
        self._step_generated_samples = 0
        self._STEP_HISTORY_SIZE = 10
        self._step_samples_history = collections.deque(maxlen=self._STEP_HISTORY_SIZE)
        self._completed_steps = 1
        self.global_steps = 1
        self.idle_start_time = time.time()
        self.step_start_time = time.time()

        self.paused = False
        self.running = True
        self.dataloader_lock = asyncio.Lock()
        self.pending_queue = asyncio.Queue(maxsize=128)
        self.active_tasks = set()
        self._active_count_history = [(time.time(), 0, 0)]

        self._current_param_version = 0
        self._server: OnlineRLProxy | None = None
        self._gateway_manager: GatewayManager | None = None

    def load_checkpoint(self):
        print(f"[{type(self).__name__}] online mode: skipping dataloader checkpoint load")
        return 0

    async def save_checkpoint(self, local_global_step_folder: str):
        print(f"[{type(self).__name__}] online mode: skipping dataloader checkpoint save")

    def do_validate(self):
        return {}

    async def reset_staleness(self):
        self._current_param_version += 1
        return await super().reset_staleness()

    def _cfg_sources(self) -> list:
        """Config dicts searched by :meth:`_cfg_get` (override to add adapter sources)."""
        sources = []
        online = OmegaConf.select(self.config, "actor_rollout_ref.rollout.custom.online_rl", default={}) or {}
        sources.append(online)
        legacy = OmegaConf.select(self.config, "online_rl", default={}) or {}
        if legacy:
            sources.append(legacy)
        return sources

    def _cfg_get(self, *keys, default=None, env=None):
        for key in keys:
            for src in self._cfg_sources():
                if hasattr(src, "get"):
                    val = src.get(key)
                elif isinstance(src, dict):
                    val = src.get(key)
                else:
                    val = None
                if val not in (None, ""):
                    return val
        if env:
            for name in env:
                val = os.environ.get(name)
                if val not in (None, ""):
                    return val
        return default

    def _gateway_count(self) -> int:
        return int(
            self._cfg_get(
                "gateway_count",
                default="1",
                env=("ONLINE_RL_GATEWAY_COUNT",),
            )
        )

    async def _ensure_gateway_manager(self) -> None:
        if self._gateway_manager is not None:
            return
        gateway_actor_config = GatewayActorConfig(
            tokenizer=self.tokenizer,
            processor=self.processor,
            tool_parser_name=self.config.actor_rollout_ref.rollout.get("multi_turn", {}).get("format"),
            prompt_length=self.config.actor_rollout_ref.rollout.prompt_length,
            response_length=self.config.actor_rollout_ref.rollout.response_length,
        )
        self._gateway_manager = GatewayManager(
            llm_client=self.llm_server_manager.get_client(),
            gateway_count=self._gateway_count(),
            gateway_actor_config=gateway_actor_config,
        )
        logger.info("[%s] gateway manager enabled with count=%d", type(self).__name__, self._gateway_count())

    async def _shutdown_gateway_manager(self) -> None:
        if self._gateway_manager is None:
            return
        await self._gateway_manager.shutdown()
        self._gateway_manager = None

    def _make_scorer(self):
        """Hook: build the per-turn scorer. Default: none (zero scores)."""
        return None

    def _make_protocol(self):
        fqn = self._cfg_get("protocol_class")
        if not fqn:
            return DefaultClientProtocol()
        cls = load_class_from_fqn(str(fqn), "ClientProtocol")
        return cls()

    def _make_online_scorer(self, inner):
        fqn = self._cfg_get("scorer_class")
        if not fqn:
            return ExternalRewardScorer()
        cls = load_class_from_fqn(str(fqn), "OnlineScorer")
        try:
            return cls(inner)
        except TypeError:
            return cls()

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

    async def _submit_sample(self, *, session_id, turn, **build_kwargs) -> None:
        """Build a per-turn sample (via :meth:`_build_sample`) and push it to the MQ."""
        sample_id = f"{self._sample_prefix}_{session_id}_t{turn}_{uuid4().hex[:8]}"
        uid = f"{session_id}-t{turn}-{uuid4().hex[:8]}"
        rollout_status = await self.get_statistics()
        rs = self._build_sample(
            session_id=session_id,
            turn=turn,
            sample_id=sample_id,
            uid=uid,
            rollout_status=rollout_status,
            **build_kwargs,
        )
        success = await self.message_queue_client.put_sample(sample=ray.cloudpickle.dumps(rs))
        self.staleness_samples += 1
        if success:
            self.total_generated_samples += 1
        else:
            self.dropped_stale_samples += 1
        self.processed_sample_count += 1

    def _proxy_params(self) -> tuple[str, int, str, int]:
        """Resolve ``(host, port, api_key, max_tokens)`` for the embedded proxy."""
        host = self._cfg_get(
            "host",
            default="0.0.0.0",
            env=("ONLINE_RL_HOST",),
        )
        port = int(
            self._cfg_get(
                "port",
                default="30000",
                env=("ONLINE_RL_PORT",),
            )
        )
        api_key = self._cfg_get(
            "api_key",
            default="",
            env=("ONLINE_RL_API_KEY",),
        ) or ""
        max_tokens = int(self.config.actor_rollout_ref.rollout.response_length)
        return str(host), port, str(api_key), max_tokens

    def _make_server(self, scorer, *, max_tokens: int, host: str, port: int, api_key: str, gateway_manager=None):
        """Hook: construct the proxy from ``protocol_class`` / ``scorer_class`` / ``proxy_class``."""
        fqn = self._cfg_get("proxy_class")
        cls = load_class_from_fqn(str(fqn), "OnlineRLProxy") if fqn else OnlineRLProxy
        return cls(
            submit_fn=self._submit_sample,
            is_paused=lambda: self.paused,
            scorer=scorer,
            protocol=self._make_protocol(),
            online_scorer=self._make_online_scorer(scorer),
            model_name=self.config.actor_rollout_ref.model.path,
            default_max_tokens=max_tokens,
            host=host,
            port=port,
            api_key=api_key,
            admin_api_key=str(self._cfg_get("admin_api_key", default="") or ""),
            retry_after_seconds=int(self._cfg_get("retry_after_seconds", default=1) or 1),
            session_timeout_seconds=int(self._cfg_get("session_timeout_seconds", default=3600) or 3600),
            gateway_manager=gateway_manager,
        )

    def _start_proxy(self) -> None:
        host, port, api_key, max_tokens = self._proxy_params()
        scorer = self._make_scorer()
        self._server = self._make_server(
            scorer,
            max_tokens=max_tokens,
            host=host,
            port=port,
            api_key=api_key,
            gateway_manager=self._gateway_manager,
        )
        self._server.start()
        logger.info("[%s] proxy started on %s:%d", type(self).__name__, host, port)

    async def _streaming_generation_main(self):
        """Run the embedded proxy and manage pause/back-pressure until done."""
        if self.async_rollout_manager is None:
            await self._init_async_rollout_manager()

        await self._ensure_gateway_manager()
        self._start_proxy()
        print(f"[{type(self).__name__}] streaming via online-rl proxy; waiting for client traffic")

        try:
            while True:
                async with self.lock:
                    if not self.running:
                        break
                should_pause = await self._should_pause_generation()
                async with self.lock:
                    self.paused = should_pause
                    if self.total_generated_samples >= self.total_rollout_steps:
                        print(
                            f"[{type(self).__name__}] reached total_rollout_steps "
                            f"({self.total_generated_samples} >= {self.total_rollout_steps}), stopping"
                        )
                        self.running = False
                        break
                await asyncio.sleep(0.5)
        finally:
            if self._server is not None:
                self._server.stop()
            await self._shutdown_gateway_manager()
            await self.message_queue_client.put_sample(sample=None)
            async with self.lock:
                self.running = False
        print(f"[{type(self).__name__}] streaming generation finished")


OnlineRLRollouter = ray.remote(num_cpus=10, max_concurrency=100)(_OnlineRLRollouterImpl)
