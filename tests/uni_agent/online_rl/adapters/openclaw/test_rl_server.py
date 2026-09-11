"""OpenClaw sticky-session proxy: capture + pause still serves inference."""

from __future__ import annotations

from fastapi.testclient import TestClient

from uni_agent.online_rl.adapters.openclaw.prm.server import OpenClawRLServer
from uni_agent.gateway.session import TurnCapture
from uni_agent.online_rl.scorer import ZeroScoreScorer


class _FakeGateway:
    def __init__(self):
        self.sessions: dict[str, object] = {}
        self.chat_payloads: list[dict] = []
        self._seq = 0

    async def create_session(self, session_id: str, **kwargs):
        handle = object()
        self.sessions[session_id] = handle
        return handle

    async def abort_session(self, session_id: str):
        self.sessions.pop(session_id, None)

    async def chat_completions(self, session_id: str, payload: dict):
        self.chat_payloads.append(dict(payload))
        return {
            "id": f"chatcmpl-{len(self.chat_payloads)}",
            "object": "chat.completion",
            "created": 1,
            "model": "stub",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": "stop",
                }
            ],
        }

    async def pop_turn_captures(self, session_id: str):
        if not self.chat_payloads or not self.chat_payloads[-1].get("capture_turn"):
            return []
        self._seq += 1
        return [
            TurnCapture(
                turn_index=self._seq,
                seq=self._seq,
                prompt_ids=[1, 2],
                response_ids=[3, 4],
                response_logprobs=[-0.1, -0.2],
                assistant_msg={"role": "assistant", "content": "hi"},
                finish_reason="stop",
                messages=[],
            )
        ]


def _server(*, paused=False):
    submitted: list[dict] = []
    gw = _FakeGateway()
    paused_flag = [paused]

    async def _submit(**kwargs):
        submitted.append(kwargs)

    server = OpenClawRLServer(
        submit_fn=_submit,
        is_paused=lambda: paused_flag[0],
        online_scorer=ZeroScoreScorer(),
        model_name="stub",
        gateway_manager=gw,
    )
    return server, submitted, paused_flag, gw


def test_openclaw_sticky_path_still_captures():
    server, submitted, _, gw = _server()
    client = TestClient(server.app)
    body = {
        "messages": [{"role": "user", "content": "q"}],
        "session_id": "oc1",
        "turn_type": "main",
    }
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200
    assert gw.chat_payloads[-1]["capture_turn"] is True
    assert gw.chat_payloads[-1]["openclaw_capture_turn"] is True
    end = client.post("/rl/end_session", json={"session_id": "oc1"})
    assert end.status_code == 200
    assert len(submitted) == 1
    assert submitted[0]["score"] == 0.0


def test_openclaw_pause_still_serves_chat():
    server, _, paused, gw = _server()
    client = TestClient(server.app)
    paused[0] = True
    body = {
        "messages": [{"role": "user", "content": "q"}],
        "session_id": "oc1",
        "turn_type": "main",
    }
    resp = client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 200
    assert gw.chat_payloads[-1]["capture_turn"] is False
    assert gw.chat_payloads[-1]["openclaw_capture_turn"] is False
