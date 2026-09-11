"""OpenClaw adapter over the generic online-RL OpenAI proxy."""

from __future__ import annotations

from uni_agent.online_rl.adapters.openclaw.protocol import OpenClawClientProtocol
from uni_agent.online_rl.adapters.openclaw.scorers import OpenClawPRMScorer
from uni_agent.online_rl.proxy import OnlineRLProxy
from uni_agent.online_rl.scorer import CapturedTurn

# Historical name used by OPD/Combine pending-turn subclasses.
_PendingTurn = CapturedTurn


class OpenClawRLServer(OnlineRLProxy):
    """FastAPI proxy that turns live OpenClaw client traffic into per-turn samples."""

    _log_prefix = "OpenClawRL"
    _app_title = "OpenClaw RL Proxy (verl fully_async)"

    def __init__(self, *, scorer=None, protocol=None, online_scorer=None, **kwargs):
        protocol = protocol or OpenClawClientProtocol()
        if online_scorer is None:
            online_scorer = OpenClawPRMScorer(scorer)
        super().__init__(scorer=scorer, protocol=protocol, online_scorer=online_scorer, **kwargs)

    def _stamp_capture_flag(self, forward_body, capture_turn: bool) -> None:
        super()._stamp_capture_flag(forward_body, capture_turn)
        # Older OpenClaw clients / gateways still read this flag name.
        forward_body["openclaw_capture_turn"] = bool(capture_turn)
