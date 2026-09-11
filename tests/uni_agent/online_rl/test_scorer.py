"""Event-state-machine tests for delayed-PRM vs episode-outcome scorers."""

from __future__ import annotations

import asyncio

from uni_agent.online_rl.scorer import (
    CapturedTurn,
    ExternalRewardScorer,
    ScoredTurn,
    SessionBuffer,
    SessionEvent,
    ZeroScoreScorer,
)


def _pending(turn: int = 0) -> CapturedTurn:
    return CapturedTurn(turn, [1, 2], [3, 4], [-0.1, -0.2], "resp")


def _run(coro):
    return asyncio.run(coro)


def test_zero_scorer_inbound_and_session_done():
    scorer = ZeroScoreScorer()
    pending = _pending(2)
    inbound = _run(
        scorer.handle(
            SessionEvent.INBOUND,
            SessionBuffer(session_id="s", pending=pending, inbound={"role": "user", "content": "ok"}),
        )
    )
    assert len(inbound) == 1
    assert inbound[0].score == 0.0
    assert inbound[0].has_next_state is True
    assert inbound[0].turn == 2

    done = _run(
        scorer.handle(SessionEvent.SESSION_DONE, SessionBuffer(session_id="s", pending=pending))
    )
    assert len(done) == 1
    assert done[0].score == 0.0
    assert done[0].has_next_state is False

    turn = _run(scorer.handle(SessionEvent.TURN, SessionBuffer(session_id="s", pending=pending)))
    assert turn == []


class _DelayedPRM:
    """Stand-in for OpenClaw next-state PRM: score only on INBOUND."""

    def __init__(self, score: float):
        self.score = score

    async def handle(self, event: SessionEvent, session: SessionBuffer) -> list[ScoredTurn]:
        pending = session.pending
        if pending is None or event == SessionEvent.TURN:
            return []
        if event == SessionEvent.INBOUND:
            return [
                ScoredTurn.from_captured(
                    pending, score=self.score, has_next_state=session.inbound is not None
                )
            ]
        if event == SessionEvent.SESSION_DONE:
            return [ScoredTurn.from_captured(pending, score=0.0, has_next_state=False)]
        return []


def test_delayed_prm_scores_on_inbound_zero_on_session_done():
    scorer = _DelayedPRM(score=1.0)
    pending = _pending(0)
    assert _run(scorer.handle(SessionEvent.TURN, SessionBuffer("s", pending=pending))) == []

    inbound = _run(
        scorer.handle(
            SessionEvent.INBOUND,
            SessionBuffer("s", pending=pending, inbound={"role": "user", "content": "thanks"}),
        )
    )
    assert len(inbound) == 1
    assert inbound[0].score == 1.0
    assert inbound[0].has_next_state is True
    assert inbound[0].response_ids == [3, 4]

    done = _run(scorer.handle(SessionEvent.SESSION_DONE, SessionBuffer("s", pending=pending)))
    assert done[0].score == 0.0
    assert done[0].has_next_state is False


class _OutcomeScorer:
    """Episode outcome: buffer on TURN, assign the same score to every turn at end."""

    def __init__(self, outcome: float):
        self.outcome = outcome

    async def handle(self, event: SessionEvent, session: SessionBuffer) -> list[ScoredTurn]:
        if event == SessionEvent.TURN:
            return []
        if event != SessionEvent.SESSION_DONE:
            return []
        turns = list(session.turns)
        if session.pending is not None and session.pending not in turns:
            turns.append(session.pending)
        return [
            ScoredTurn.from_captured(t, score=self.outcome, has_next_state=False) for t in turns
        ]


def test_episode_outcome_emits_one_sample_per_turn():
    t0 = _pending(0)
    t1 = _pending(1)
    scorer = _OutcomeScorer(outcome=-1.0)
    buf = SessionBuffer(session_id="s", turns=[t0, t1], pending=t1)
    assert _run(scorer.handle(SessionEvent.TURN, buf)) == []
    assert _run(scorer.handle(SessionEvent.INBOUND, buf)) == []
    scored = _run(scorer.handle(SessionEvent.SESSION_DONE, buf))
    assert len(scored) == 2
    assert [s.turn for s in scored] == [0, 1]
    assert all(s.score == -1.0 for s in scored)
    assert all(s.has_next_state is False for s in scored)


def test_external_reward_emits_on_reward_event():
    t0 = _pending(0)
    scorer = ExternalRewardScorer()
    buf = SessionBuffer(
        session_id="s",
        turns=[t0],
        pending=t0,
        reward=1.0,
        reward_turn=0,
        rewards={0: 1.0},
    )
    assert _run(scorer.handle(SessionEvent.TURN, buf)) == []
    assert _run(scorer.handle(SessionEvent.INBOUND, buf)) == []
    scored = _run(scorer.handle(SessionEvent.REWARD, buf))
    assert len(scored) == 1
    assert scored[0].turn == 0
    assert scored[0].score == 1.0
    assert scored[0].has_next_state is True


def test_external_reward_episode_on_session_done():
    t0 = _pending(0)
    t1 = _pending(1)
    scorer = ExternalRewardScorer()
    buf = SessionBuffer(
        session_id="s",
        turns=[t0, t1],
        reward=0.5,
        rewards={1: -1.0},
    )
    # pending-only SESSION_DONE (delayed-PRM finalize path) is ignored
    assert _run(scorer.handle(SessionEvent.SESSION_DONE, SessionBuffer("s", pending=t1))) == []

    scored = _run(scorer.handle(SessionEvent.SESSION_DONE, buf))
    assert [s.turn for s in scored] == [0, 1]
    assert scored[0].score == 0.5
    assert scored[1].score == -1.0
    assert all(s.has_next_state is False for s in scored)


def test_external_reward_zero_when_no_reward_set():
    t0 = _pending(0)
    scorer = ExternalRewardScorer()
    scored = _run(scorer.handle(SessionEvent.SESSION_DONE, SessionBuffer("s", turns=[t0])))
    assert len(scored) == 1
    assert scored[0].score == 0.0
