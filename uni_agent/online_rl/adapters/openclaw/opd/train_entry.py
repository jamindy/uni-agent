"""Hydra launcher for OpenClaw OPD (registers loss modes, then online_rl.entry)."""

from __future__ import annotations

import hydra

from uni_agent.online_rl.adapters.openclaw.losses import ensure_registered

# Register openclaw_opd / openclaw_combine / forward_kl_topk-compatible losses
# before Hydra instantiates DistillationLossConfig (driver-side validation).
ensure_registered()

from uni_agent.online_rl.entry import run  # noqa: E402


@hydra.main(config_path="config", config_name="openclaw_opd", version_base=None)
def main(config):
    run(config)


if __name__ == "__main__":
    main()
