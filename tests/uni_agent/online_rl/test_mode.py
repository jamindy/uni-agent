"""Online RL is a uni_agent stack: custom.online_rl FQNs + TaskRunner subclass."""

from __future__ import annotations

from omegaconf import OmegaConf

from uni_agent.online_rl.entry import resolve_online_actor_classes
from uni_agent.online_rl.protocol import DefaultClientProtocol
from uni_agent.online_rl.rollouter import OnlineRLRollouter, _OnlineRLRollouterImpl
from uni_agent.online_rl.scorer import ExternalRewardScorer
from uni_agent.online_rl.trainer import OnlineRLTrainer


def _config(**online_rl):
    return OmegaConf.create(
        {"actor_rollout_ref": {"rollout": {"custom": {"online_rl": dict(online_rl)}}}}
    )


def test_resolve_defaults_to_online_classes():
    rollouter_cls, trainer_cls = resolve_online_actor_classes(_config())
    assert rollouter_cls is OnlineRLRollouter
    assert trainer_cls is OnlineRLTrainer


def test_resolve_loads_yaml_fqns():
    rollouter_cls, trainer_cls = resolve_online_actor_classes(
        _config(
            rollouter_class="uni_agent.online_rl.rollouter.OnlineRLRollouter",
            trainer_class="uni_agent.online_rl.adapters.openclaw.opd.trainer.OpenClawOPDTrainer",
        )
    )
    from uni_agent.online_rl.adapters.openclaw.opd.trainer import OpenClawOPDTrainer

    assert rollouter_cls is OnlineRLRollouter
    assert trainer_cls is OpenClawOPDTrainer


def test_resolve_treats_null_trainer_as_default():
    _, trainer_cls = resolve_online_actor_classes(_config(trainer_class=None))
    assert trainer_cls is OnlineRLTrainer


def test_cfg_get_reads_custom_online_rl():
    rollouter = object.__new__(_OnlineRLRollouterImpl)
    rollouter.config = _config(port=31000)
    assert rollouter._cfg_get("port") == 31000
    assert rollouter._cfg_get("missing", default="x") == "x"


def test_no_patch_fully_async():
    import uni_agent.online_rl.entry as entry

    assert hasattr(entry, "run")
    assert hasattr(entry, "OnlineAsyncTaskRunner")


def test_make_protocol_and_scorer_from_fqn():
    rollouter = object.__new__(_OnlineRLRollouterImpl)
    rollouter.config = _config(
        protocol_class="uni_agent.online_rl.protocol.DefaultClientProtocol",
        scorer_class="uni_agent.online_rl.scorer.ExternalRewardScorer",
    )
    assert isinstance(rollouter._make_protocol(), DefaultClientProtocol)
    assert isinstance(rollouter._make_online_scorer(None), ExternalRewardScorer)
