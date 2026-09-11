"""OpenClaw adapter for the generic online-RL stack.

OpenClaw is a black-box personal agent that talks to the online-RL proxy.
This package is the adapter: session protocol, PRM/OPD scorers, custom
losses, and fully-async rollouter/trainer wiring.

It is **not** a sandbox :class:`~uni_agent.agents.base.Agent` and is not
registered in :data:`uni_agent.agents.registry.AGENT_MODULES`.
Training scripts live under ``examples/openclaw/``.
"""

from uni_agent.online_rl.adapters.openclaw import protocol, scorers

__all__ = ["protocol", "scorers"]
