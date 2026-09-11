"""Client-driven online RL: OpenAI proxy, pluggable protocol/reward, fully-async train.

Black-box agents redirect their LLM base URL at the proxy. Each trainable turn
becomes one ``RolloutSample`` (history in ``prompt_ids``, loss only on this
turn's ``response_ids``). Agent-specific session semantics and scoring live in
``ClientProtocol`` / ``OnlineScorer`` adapters under ``online_rl.adapters``.
"""

from uni_agent.online_rl.protocol import ClientProtocol, DefaultClientProtocol
from uni_agent.online_rl.scorer import (
    CapturedTurn,
    ExternalRewardScorer,
    OnlineScorer,
    ScoredTurn,
    SessionBuffer,
    SessionEvent,
    ZeroScoreScorer,
)

__all__ = [
    "CapturedTurn",
    "ClientProtocol",
    "DefaultClientProtocol",
    "ExternalRewardScorer",
    "OnlineScorer",
    "ScoredTurn",
    "SessionBuffer",
    "SessionEvent",
    "ZeroScoreScorer",
]
