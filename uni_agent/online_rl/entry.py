"""Client-driven fully-async entry: TaskRunner subclass picks Rollouter/Trainer by FQN."""

from __future__ import annotations

from time import time

import hydra
import ray
from omegaconf import OmegaConf

from uni_agent.online_rl.compat import sanitize_vendor_versions

sanitize_vendor_versions()

from verl.experimental.fully_async_policy.fully_async_main import FullyAsyncTaskRunner
from verl.experimental.separation.utils import create_resource_pool_manager
from verl.trainer.ppo.utils import Role
from verl.utils.import_utils import load_class_from_fqn

_FullyAsyncTaskRunnerBase = FullyAsyncTaskRunner.__ray_actor_class__


def _online_rl_cfg(config):
    return OmegaConf.select(config, "actor_rollout_ref.rollout.custom.online_rl", default={}) or {}


def _class_fqn(config, name: str) -> str | None:
    cfg = _online_rl_cfg(config)
    fqn = cfg.get(name) if hasattr(cfg, "get") else None
    if fqn is None:
        return None
    text = str(fqn).strip()
    if not text or text.lower() in {"null", "none"}:
        return None
    return text


def resolve_online_actor_classes(config) -> tuple[type, type]:
    """Load Rollouter/Trainer from ``rollout.custom.online_rl`` FQNs."""
    from uni_agent.online_rl.rollouter import OnlineRLRollouter
    from uni_agent.online_rl.trainer import OnlineRLTrainer

    rollouter_fqn = _class_fqn(config, "rollouter_class")
    trainer_fqn = _class_fqn(config, "trainer_class")
    rollouter_cls = load_class_from_fqn(rollouter_fqn, "OnlineRLRollouter") if rollouter_fqn else OnlineRLRollouter
    trainer_cls = load_class_from_fqn(trainer_fqn, "OnlineRLTrainer") if trainer_fqn else OnlineRLTrainer
    return rollouter_cls, trainer_cls


class _OnlineAsyncTaskRunnerImpl(_FullyAsyncTaskRunnerBase):
    """Same fully_async loop; Rollouter/Trainer come from yaml FQNs."""

    def _create_rollouter(self, config) -> None:
        print("[ASYNC MAIN] Starting create rollouter...")
        rollouter_cls, _ = resolve_online_actor_classes(config)
        print(f"[ASYNC MAIN] Using rollouter class {rollouter_cls}")
        rollouter = rollouter_cls.remote(
            config=config,
            tokenizer=self.components["tokenizer"],
            processor=self.components["processor"],
            device_name=config.trainer.device,
        )

        if "hybrid_worker_group" in self.components:
            ray.get(rollouter.set_hybrid_worker_group.remote(self.components["hybrid_worker_group"]))
            print("[ASYNC MAIN] Hybrid worker group injected into rollouter")

        ray.get(rollouter.init_workers.remote())
        ray.get(rollouter.set_max_required_samples.remote())

        self.components["rollouter"] = rollouter
        print("[ASYNC MAIN] Rollouter created and initialized successfully")

    def _create_trainer(self, config) -> None:
        print("[ASYNC MAIN] Starting create trainer...")
        trainer_role_mapping = {
            role: worker_cls
            for role, worker_cls in self.components["role_worker_mapping"].items()
            if role != Role.Rollout
        }
        _, trainer_cls = resolve_online_actor_classes(config)
        print(f"[ASYNC MAIN] Using trainer class {trainer_cls}")
        trainer = trainer_cls.remote(
            config=config,
            tokenizer=self.components["tokenizer"],
            role_worker_mapping=trainer_role_mapping,
            resource_pool_manager=create_resource_pool_manager(config, roles=list(trainer_role_mapping.keys())),
            ray_worker_group_cls=self.components["ray_worker_group_cls"],
            device_name=config.trainer.device,
        )

        ray.get(trainer.init_workers.remote())
        self.components["trainer"] = trainer
        print("[ASYNC MAIN] Trainer created and initialized successfully")


OnlineAsyncTaskRunner = ray.remote(num_cpus=1)(_OnlineAsyncTaskRunnerImpl)


def run(config) -> None:
    """Run fully-async training with online Rollouter/Trainer selected by yaml FQNs."""
    from verl.experimental.reward_loop import migrate_legacy_reward_impl
    from verl.trainer.main_ppo import run_ppo
    from verl.utils.device import auto_set_device

    start_time = time()
    auto_set_device(config)
    config.actor_rollout_ref.rollout.nnodes = config.rollout.nnodes
    config.actor_rollout_ref.rollout.n_gpus_per_node = config.rollout.n_gpus_per_node
    config = migrate_legacy_reward_impl(config)
    run_ppo(config, task_runner_class=OnlineAsyncTaskRunner)
    print(f"total time: {time() - start_time:.2f} seconds")


@hydra.main(config_path="config", config_name="online_rl_base", version_base=None)
def main(config):
    run(config)


if __name__ == "__main__":
    main()
