"""Hydra launcher for OpenClaw RL (config_path convenience over online_rl.entry)."""

from __future__ import annotations

import hydra

from uni_agent.online_rl.entry import run


@hydra.main(config_path="config", config_name="openclaw_rl", version_base=None)
def main(config):
    run(config)


if __name__ == "__main__":
    main()
