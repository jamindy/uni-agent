"""HTTP tests for the online-RL control plane, auth, and pause backpressure."""

from __future__ import annotations

from fastapi.testclient import TestClient

from uni_agent.gateway.session import TurnCapture
from uni_agent.online_rl.proxy import OnlineRLProxy
from uni_agent.online_rl.scorer import ExternalRewardScorer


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


def _proxy(*, paused=False, api_key="", admin_api_key="", online_scorer=None, gateway=None):
    submitted: list[dict] = []
    gw = gateway if gateway is not None else _FakeGateway()

    async def _submit(**kwargs):
        submitted.append(kwargs)

    paused_flag = [paused]
    server = OnlineRLProxy(
        submit_fn=_submit,
        is_paused=lambda: paused_flag[0],
        online_scorer=online_scorer or ExternalRewardScorer(),
        model_name="stub",
        api_key=api_key,
        admin_api_key=admin_api_key,
        retry_after_seconds=2,
        gateway_manager=gw,
    )
    return server, submitted, paused_flag, gw


def _chat_body(session_id: str, content: str = "hello", session_done: bool = False):
    body = {
        "messages": [{"role": "user", "content": content}],
        "session_id": session_id,
    }
    if session_done:
        body["session_done"] = True
    return body


def test_rl_control_plane_episode_reward():
    server, submitted, _, gw = _proxy()
    client = TestClient(server.app)

    start = client.post("/rl/start_session", json={"task_id": "task-1"})
    assert start.status_code == 200
    session_id = start.json()["session_id"]
    assert session_id == "task-1"

    chat = client.post("/v1/chat/completions", json=_chat_body(session_id))
    assert chat.status_code == 200
    assert gw.chat_payloads[-1]["capture_turn"] is True

    reward = client.post("/rl/set_reward", json={"session_id": session_id, "reward": 1.0})
    assert reward.status_code == 200
    assert submitted == []

    end = client.post("/rl/end_session", json={"session_id": session_id})
    assert end.status_code == 200
    assert len(submitted) == 1
    assert submitted[0]["score"] == 1.0
    assert submitted[0]["turn"] == 0
    assert submitted[0]["has_next_state"] is False
    assert session_id not in gw.sessions


def test_set_reward_immediate_on_turn():
    server, submitted, _, _ = _proxy()
    client = TestClient(server.app)
    client.post("/rl/start_session", json={"session_id": "s1"})
    client.post("/v1/chat/completions", json=_chat_body("s1"))
    resp = client.post("/rl/set_reward", json={"session_id": "s1", "reward": 0.25, "turn": 0})
    assert resp.status_code == 200
    assert len(submitted) == 1
    assert submitted[0]["score"] == 0.25
    assert submitted[0]["has_next_state"] is True

    client.post("/rl/end_session", json={"session_id": "s1"})
    assert len(submitted) == 1


def test_set_reward_by_interaction_id():
    server, submitted, _, _ = _proxy()
    client = TestClient(server.app)
    client.post("/rl/start_session", json={"session_id": "s1"})
    chat = client.post("/v1/chat/completions", json=_chat_body("s1"))
    interaction_id = chat.json()["id"]
    resp = client.post(
        "/rl/set_reward",
        json={"session_id": "s1", "reward": 1.0, "interaction_id": interaction_id},
    )
    assert resp.status_code == 200
    assert len(submitted) == 1
    assert submitted[0]["score"] == 1.0


def test_admin_falls_back_to_session_key():
    server, _, _, _ = _proxy(api_key="shared")
    client = TestClient(server.app)
    assert client.post("/rl/start_session", json={"task_id": "t"}).status_code == 401
    ok = client.post(
        "/rl/start_session",
        json={"task_id": "t"},
        headers={"Authorization": "Bearer shared"},
    )
    assert ok.status_code == 200


def test_admin_vs_session_key():
    server, _, _, _ = _proxy(api_key="sess", admin_api_key="admin")
    client = TestClient(server.app)
    headers_admin = {"Authorization": "Bearer admin"}
    headers_sess = {"Authorization": "Bearer sess"}

    denied = client.post("/rl/start_session", json={"task_id": "t"}, headers=headers_sess)
    assert denied.status_code == 401
    ok = client.post("/rl/start_session", json={"task_id": "t"}, headers=headers_admin)
    assert ok.status_code == 200

    denied_chat = client.post("/v1/chat/completions", json=_chat_body("t"), headers=headers_admin)
    assert denied_chat.status_code == 401
    chat = client.post("/v1/chat/completions", json=_chat_body("t"), headers=headers_sess)
    assert chat.status_code == 200

    denied_reward = client.post(
        "/rl/set_reward", json={"session_id": "t", "reward": 1.0}, headers=headers_admin
    )
    assert denied_reward.status_code == 401
    reward = client.post(
        "/rl/set_reward", json={"session_id": "t", "reward": 1.0}, headers=headers_sess
    )
    assert reward.status_code == 200


def test_pause_allows_inference_without_capture():
    server, submitted, paused, gw = _proxy()
    client = TestClient(server.app)
    client.post("/rl/start_session", json={"session_id": "s1"})
    paused[0] = True

    health = client.get("/healthz")
    assert health.json()["accepting"] is False

    started = client.post("/rl/start_session", json={"session_id": "s2"})
    assert started.status_code == 429
    assert started.headers.get("retry-after") == "2"

    chat = client.post("/v1/chat/completions", json=_chat_body("s1"))
    assert chat.status_code == 200
    assert chat.json()["choices"][0]["message"]["content"] == "hi"
    assert gw.chat_payloads[-1]["capture_turn"] is False
    assert submitted == []


def test_gateway_not_ready_is_503():
    submitted: list[dict] = []

    async def _submit(**kwargs):
        submitted.append(kwargs)

    server = OnlineRLProxy(
        submit_fn=_submit,
        is_paused=lambda: False,
        online_scorer=ExternalRewardScorer(),
        gateway_manager=None,
    )
    client = TestClient(server.app)
    resp = client.post("/v1/chat/completions", json=_chat_body("s1"))
    assert resp.status_code == 503
    assert "gateway" in resp.json()["detail"]
