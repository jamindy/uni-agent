"""Client adapters for online RL (not sandbox :class:`~uni_agent.agents.base.Agent`).

Each adapter plugs an external agent product into the generic online-RL proxy
via ``ClientProtocol`` / ``OnlineScorer`` / rollouter FQNs on
``actor_rollout_ref.rollout.custom.online_rl``.
"""
