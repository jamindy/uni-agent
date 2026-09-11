"""Event-based scoring for client-driven online RL.

The proxy does not assume next-state PRM. It emits :class:`SessionEvent`s and
an :class:`OnlineScorer` decides when a captured turn becomes a training sample.

- Delayed next-state (OpenClaw PRM): score on ``INBOUND``; last turn with no
  next state scores 0 on ``SESSION_DONE``.
- Episode outcome: buffer on ``TURN``; assign credit to 1..N turns on
  ``SESSION_DONE``. Each returned sample is still one per-turn row (history in
  the prompt, loss only on that turn's response).
- External reward: ``POST /rl/set_reward`` emits ``REWARD``; episode credit is
  applied on ``SESSION_DONE``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol


class SessionEvent(str, Enum):
    TURN = "turn"
    INBOUND = "inbound"
    SESSION_DONE = "session_done"
    REWARD = "reward"


class CapturedTurn:
    """One captured assistant turn waiting to be scored / submitted.

    Slot layout matches the historical OpenClaw ``_PendingTurn`` so OPD/Combine
    can subclass it (e.g. to stash ``messages`` / ``tools``).
    """

    __slots__ = (
        "turn",
        "prompt_ids",
        "response_ids",
        "response_logprobs",
        "response_text",
        "interaction_id",
    )

    def __init__(
        self,
        turn,
        prompt_ids,
        response_ids,
        response_logprobs,
        response_text,
        interaction_id=None,
    ):
        self.turn = turn
        self.prompt_ids = prompt_ids
        self.response_ids = response_ids
        self.response_logprobs = response_logprobs
        self.response_text = response_text
        self.interaction_id = interaction_id


@dataclass
class ScoredTurn:
    """A captured turn that is ready to become a ``RolloutSample``."""

    prompt_ids: list[int]
    response_ids: list[int]
    response_logprobs: list[float]
    score: float
    extras: dict[str, Any] = field(default_factory=dict)
    turn: int = 0
    has_next_state: bool = True

    @classmethod
    def from_captured(
        cls,
        pending: CapturedTurn,
        *,
        score: float,
        has_next_state: bool,
        extras: dict[str, Any] | None = None,
    ) -> ScoredTurn:
        return cls(
            prompt_ids=list(pending.prompt_ids),
            response_ids=list(pending.response_ids),
            response_logprobs=list(pending.response_logprobs),
            score=float(score),
            extras=dict(extras) if extras else {},
            turn=int(pending.turn),
            has_next_state=bool(has_next_state),
        )


@dataclass
class SessionBuffer:
    """Per-session state passed into :meth:`OnlineScorer.handle`."""

    session_id: str
    turn_count: int = 0
    pending: CapturedTurn | None = None
    turns: list[CapturedTurn] = field(default_factory=list)
    inbound: dict[str, Any] | None = None
    reward: float | None = None
    reward_turn: int | None = None
    rewards: dict[int, float] = field(default_factory=dict)


class OnlineScorer(Protocol):
    """Decide when captured turns become training samples."""

    async def handle(self, event: SessionEvent, session: SessionBuffer) -> list[ScoredTurn]: ...


class ZeroScoreScorer:
    """Submit pending turns with score 0 (no learnable signal).

    Used when no judge is configured: ``INBOUND`` / ``SESSION_DONE`` still
    produce a sample so the online loop keeps moving.
    """

    async def handle(self, event: SessionEvent, session: SessionBuffer) -> list[ScoredTurn]:
        pending = session.pending
        if pending is None:
            return []
        if event == SessionEvent.INBOUND:
            return [ScoredTurn.from_captured(pending, score=0.0, has_next_state=session.inbound is not None)]
        if event == SessionEvent.SESSION_DONE:
            return [ScoredTurn.from_captured(pending, score=0.0, has_next_state=False)]
        return []


class ExternalRewardScorer:
    """Credit from ``POST /rl/set_reward``.

    Per-turn rewards (``turn`` / ``interaction_id``) emit immediately on
    ``REWARD``. Episode-level rewards are stored on the session and applied to
    every captured turn on ``SESSION_DONE``. A ``SESSION_DONE`` with only
    ``pending`` set (the delayed-PRM finalize path) is ignored so OpenClaw /
    ZeroScore still own that hook.

    OpenClaw continues to use :class:`OpenClawPRMScorer` and does not require
    this API.
    """

    async def handle(self, event: SessionEvent, session: SessionBuffer) -> list[ScoredTurn]:
        if event == SessionEvent.REWARD:
            return self._immediate(session)
        if event == SessionEvent.SESSION_DONE:
            return self._episode(session)
        return []

    def _immediate(self, session: SessionBuffer) -> list[ScoredTurn]:
        if session.reward is None or session.reward_turn is None:
            return []
        match = self._turn_by_index(session, session.reward_turn)
        if match is None:
            return []
        return [
            ScoredTurn.from_captured(
                match,
                score=float(session.reward),
                has_next_state=True,
            )
        ]

    def _episode(self, session: SessionBuffer) -> list[ScoredTurn]:
        turns = list(session.turns)
        if not turns:
            return []
        out: list[ScoredTurn] = []
        for turn in turns:
            if turn.turn in session.rewards:
                score = session.rewards[turn.turn]
            elif session.reward is not None:
                score = session.reward
            else:
                score = 0.0
            out.append(ScoredTurn.from_captured(turn, score=float(score), has_next_state=False))
        return out

    @staticmethod
    def _turn_by_index(session: SessionBuffer, turn_index: int) -> CapturedTurn | None:
        pending = session.pending
        if pending is not None and pending.turn == turn_index:
            return pending
        for turn in session.turns:
            if turn.turn == turn_index:
                return turn
        return None
