"""OpenAI-compatible proxy that turns live agent traffic into per-turn samples."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from uni_agent.gateway.manager import GatewayManager
from uni_agent.gateway.session import TurnCapture
from uni_agent.online_rl.protocol import ClientProtocol, DefaultClientProtocol
from uni_agent.online_rl.scorer import (
    CapturedTurn,
    ExternalRewardScorer,
    OnlineScorer,
    ScoredTurn,
    SessionBuffer,
    SessionEvent,
)

if TYPE_CHECKING:
    from uni_agent.gateway.session import SessionHandle

logger = logging.getLogger(__name__)

# submit_fn(prompt_ids, response_ids, response_logprobs, score, session_id, turn, has_next_state, **extras)
SubmitFn = Callable[..., Awaitable[None]]


class _SessionState:
    """Per-session bookkeeping: turn counter + the captured turn awaiting a score."""

    def __init__(self):
        self.turn_count = 0
        self.pending: CapturedTurn | None = None
        self.turns: list[CapturedTurn] = []
        self.episode_reward: float | None = None
        self.turn_rewards: dict[int, float] = {}


class OnlineRLProxy:
    """FastAPI proxy that records token-level turns and hands them to a scorer."""

    _log_prefix = "OnlineRL"
    _app_title = "Online RL Proxy (verl fully_async)"

    def __init__(
        self,
        *,
        submit_fn: SubmitFn,
        is_paused: Callable[[], bool],
        scorer: Any = None,
        online_scorer: Optional[OnlineScorer] = None,
        protocol: ClientProtocol | None = None,
        model_name: str = "",
        default_max_tokens: int = 1024,
        host: str = "0.0.0.0",
        port: int = 30000,
        api_key: str = "",
        admin_api_key: str = "",
        retry_after_seconds: int = 1,
        session_timeout_seconds: int = 3600,
        gateway_manager: GatewayManager,
    ):
        self.submit_fn = submit_fn
        self.is_paused = is_paused
        self._scorer = scorer
        self._protocol: ClientProtocol = protocol or DefaultClientProtocol()
        self._online_scorer: OnlineScorer = online_scorer or ExternalRewardScorer()
        self.model_name = model_name
        self.default_max_tokens = int(default_max_tokens)
        self.host = host
        self.port = int(port)
        self.api_key = api_key
        self.admin_api_key = admin_api_key
        self.retry_after_seconds = int(retry_after_seconds)
        self.session_timeout_seconds = int(session_timeout_seconds)
        self.gateway_manager = gateway_manager

        if self._scorer is None and online_scorer is None:
            logger.warning(
                "[%s] no judge configured; turns score 0 unless POST /rl/set_reward "
                "is used. Enable reward.reward_model (GenRM) or pass an OnlineScorer.",
                self._log_prefix,
            )

        self._sessions: dict[str, _SessionState] = {}
        self._gateway_sessions: dict[str, SessionHandle] = {}
        self._submitted: dict[str, set[int]] = {}
        self._sessions_lock = asyncio.Lock()
        self._background_tasks: set[asyncio.Task] = set()

        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self.app = self._build_app()

    # ------------------------------------------------------------------ app
    def _build_app(self) -> FastAPI:
        app = FastAPI(title=self._app_title)
        app.state.owner = self

        @app.get("/healthz")
        async def healthz():
            return {"ok": True, "accepting": not self.is_paused()}

        @app.post("/rl/start_session")
        async def start_session(
            request: Request,
            authorization: Optional[str] = Header(default=None),
        ):
            owner: OnlineRLProxy = request.app.state.owner
            owner._check_admin_auth(authorization)
            body = await owner._read_json_object(request)
            session_id = (
                str(body.get("session_id") or body.get("task_id") or "").strip() or uuid4().hex
            )
            await owner._start_session(session_id)
            return {"session_id": session_id, "api_key": owner.api_key}

        @app.post("/rl/end_session")
        async def end_session(
            request: Request,
            authorization: Optional[str] = Header(default=None),
            x_session_id: Optional[str] = Header(default=None),
        ):
            owner: OnlineRLProxy = request.app.state.owner
            owner._check_session_auth(authorization)
            body = await owner._read_json_object(request)
            session_id = owner._protocol.parse_session_id(x_session_id, body)
            await owner._end_session(session_id)
            return {"ok": True, "session_id": session_id}

        @app.post("/rl/set_reward")
        async def set_reward(
            request: Request,
            authorization: Optional[str] = Header(default=None),
            x_session_id: Optional[str] = Header(default=None),
        ):
            owner: OnlineRLProxy = request.app.state.owner
            owner._check_session_auth(authorization)
            body = await owner._read_json_object(request)
            if "reward" not in body:
                raise HTTPException(status_code=400, detail="reward is required")
            try:
                reward = float(body["reward"])
            except (TypeError, ValueError) as e:
                raise HTTPException(status_code=400, detail="reward must be a number") from e
            session_id = owner._protocol.parse_session_id(x_session_id, body)
            await owner._set_reward(
                session_id,
                reward,
                turn=body.get("turn"),
                interaction_id=body.get("interaction_id"),
            )
            return {"ok": True, "session_id": session_id}

        @app.post("/v1/chat/completions")
        async def chat_completions(
            request: Request,
            authorization: Optional[str] = Header(default=None),
            x_session_id: Optional[str] = Header(default=None),
            x_turn_type: Optional[str] = Header(default=None),
            x_session_done: Optional[str] = Header(default=None),
        ):
            owner: OnlineRLProxy = request.app.state.owner
            owner._check_session_auth(authorization)
            if owner.gateway_manager is None:
                raise HTTPException(status_code=503, detail="gateway manager not ready")

            body = await request.json()
            proto = owner._protocol
            session_id = proto.parse_session_id(x_session_id, body)
            turn_type = proto.parse_turn_type(x_turn_type, body)
            session_done = proto.is_session_done(x_session_done, body)

            result = await owner._handle_request(body, session_id, turn_type, session_done)
            if bool(body.get("stream", False)):
                return StreamingResponse(owner._stream_response(result), media_type="text/event-stream")
            return JSONResponse(content=result["response"])

        return app

    async def _read_json_object(self, request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception:
            return {}
        return body if isinstance(body, dict) else {}

    def _bearer_token(self, authorization: Optional[str]) -> str | None:
        if not authorization or not authorization.startswith("Bearer "):
            return None
        return authorization.split(" ", 1)[1].strip()

    def _require_bearer(self, authorization: Optional[str], expected: str) -> None:
        token = self._bearer_token(authorization)
        if token is None:
            raise HTTPException(status_code=401, detail="missing bearer token")
        if token != expected:
            raise HTTPException(status_code=401, detail="invalid api key")

    def _check_admin_auth(self, authorization: Optional[str]) -> None:
        expected = self.admin_api_key or self.api_key
        if not expected:
            return
        self._require_bearer(authorization, expected)

    def _check_session_auth(self, authorization: Optional[str]) -> None:
        if not self.api_key:
            return
        self._require_bearer(authorization, self.api_key)

    def _check_auth(self, authorization: Optional[str]) -> None:
        """Back-compat alias for session-key auth."""
        self._check_session_auth(authorization)

    def _paused_error(self) -> HTTPException:
        return HTTPException(
            status_code=429,
            detail="submission paused for weight update",
            headers={"Retry-After": str(self.retry_after_seconds)},
        )

    # -------------------------------------------------------- request handling
    async def _handle_request(
        self, body: dict[str, Any], session_id: str, turn_type: str, session_done: bool
    ) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")

        if self._protocol.is_trainable(turn_type):
            state = await self._get_or_create_session(session_id)

            # The latest inbound message is the next state for the previous
            # trainable turn (the user/tool reply that followed the assistant).
            if state.pending is not None:
                prev, next_state = state.pending, messages[-1]
                state.pending = None
                self._spawn(self._score_and_submit(session_id, prev, next_state))

            output, capture = await self._forward_main_turn(messages, body, session_id=session_id)
            assistant_msg = output.get("choices", [{}])[0].get("message", {})
            content = assistant_msg.get("content") or ""
            if capture is not None:
                prompt_ids, response_ids, response_logprobs = capture
                turn_index = state.turn_count
                state.turn_count += 1
                pending = self._make_pending_turn(
                    turn_index,
                    prompt_ids,
                    response_ids,
                    response_logprobs,
                    content,
                    messages=messages,
                    body=body,
                    interaction_id=output.get("id"),
                )
                state.pending = pending
                state.turns.append(pending)
                self._spawn(self._emit_turn(session_id, pending, state))
                logger.info(
                    "[%s] MAIN session=%s turn=%d prompt_msgs=%d resp_len=%d",
                    self._log_prefix,
                    session_id,
                    turn_index,
                    len(messages),
                    len(content),
                )
            else:
                logger.info(
                    "[%s] MAIN session=%s inference-only (paused or no capture)",
                    self._log_prefix,
                    session_id,
                )
        else:
            output = await self._forward_side(messages, body, session_id=session_id)
            logger.info("[%s] SIDE session=%s -> not captured", self._log_prefix, session_id)

        if session_done:
            await self._on_session_done(session_id)

        output["session_id"] = session_id
        return {"response": output}

    def _make_pending_turn(
        self,
        turn_index,
        prompt_ids,
        response_ids,
        response_logprobs,
        content,
        *,
        messages,
        body,
        interaction_id=None,
    ) -> CapturedTurn:
        """Hook: OPD/Combine stash extra fields (messages/tools) on the pending turn."""
        return CapturedTurn(
            turn_index,
            prompt_ids,
            response_ids,
            response_logprobs,
            content,
            interaction_id=interaction_id,
        )

    async def _emit_turn(self, session_id: str, pending: CapturedTurn, state: _SessionState) -> None:
        buf = SessionBuffer(
            session_id=session_id,
            turn_count=state.turn_count,
            pending=pending,
            turns=list(state.turns),
        )
        try:
            scored = await self._online_scorer.handle(SessionEvent.TURN, buf)
        except Exception as e:
            logger.warning("[%s] TURN scorer failed session=%s turn=%d: %s", self._log_prefix, session_id, pending.turn, e)
            return
        await self._submit_scored_turns(session_id, scored)

    async def _start_session(self, session_id: str) -> None:
        if self.is_paused():
            raise self._paused_error()
        async with self._sessions_lock:
            exists = session_id in self._sessions
        if exists:
            await self._on_session_done(session_id, wait=True)
        await self._get_or_create_session(session_id)
        logger.info("[%s] start_session session=%s", self._log_prefix, session_id)

    async def _end_session(self, session_id: str) -> None:
        async with self._sessions_lock:
            exists = session_id in self._sessions or session_id in self._gateway_sessions
        if not exists:
            raise HTTPException(status_code=404, detail="session not found")
        await self._on_session_done(session_id, wait=True)

    def _resolve_reward_turn(
        self,
        state: _SessionState,
        turn: Any,
        interaction_id: Any,
    ) -> int | None:
        if turn is not None:
            try:
                return int(turn)
            except (TypeError, ValueError) as e:
                raise HTTPException(status_code=400, detail="turn must be an integer") from e
        if interaction_id is None:
            return None
        for captured in state.turns:
            if captured.interaction_id is not None and captured.interaction_id == interaction_id:
                return captured.turn
        try:
            return int(interaction_id)
        except (TypeError, ValueError) as e:
            raise HTTPException(status_code=404, detail="interaction_id not found") from e

    async def _set_reward(
        self,
        session_id: str,
        reward: float,
        *,
        turn: Any = None,
        interaction_id: Any = None,
    ) -> None:
        async with self._sessions_lock:
            state = self._sessions.get(session_id)
            if state is None:
                raise HTTPException(status_code=404, detail="session not found")
            target = self._resolve_reward_turn(state, turn, interaction_id)
            if target is None:
                state.episode_reward = float(reward)
            else:
                state.turn_rewards[target] = float(reward)
            buf = SessionBuffer(
                session_id=session_id,
                turn_count=state.turn_count,
                pending=state.pending,
                turns=list(state.turns),
                reward=float(reward),
                reward_turn=target,
                rewards=dict(state.turn_rewards),
            )
        try:
            scored = await self._online_scorer.handle(SessionEvent.REWARD, buf)
        except Exception as e:
            logger.warning(
                "[%s] set_reward scorer failed session=%s: %s",
                self._log_prefix,
                session_id,
                e,
            )
            return
        await self._submit_scored_turns(session_id, scored)

    async def _on_session_done(self, session_id: str, *, wait: bool = False) -> None:
        async with self._sessions_lock:
            state = self._sessions.pop(session_id, None)
        if state is None:
            await self._close_gateway_session(session_id)
            return
        pending = state.pending
        state.pending = None
        buf = SessionBuffer(
            session_id=session_id,
            turn_count=state.turn_count,
            pending=None,
            turns=list(state.turns),
            reward=state.episode_reward,
            rewards=dict(state.turn_rewards),
        )

        async def _finish():
            # Delayed-PRM / OPD/Combine still own the dangling pending via
            # ``_score_and_submit`` (no next state). Episode scorers emit from
            # the full ``turns`` list below.
            if pending is not None:
                await self._score_and_submit(session_id, pending, None)
            await self._emit_session_done(session_id, buf)
            self._submitted.pop(session_id, None)
            await self._close_gateway_session(session_id)
            logger.info("[%s] session=%s done", self._log_prefix, session_id)

        if wait:
            await _finish()
        else:
            self._spawn(_finish())

    async def _emit_session_done(self, session_id: str, buf: SessionBuffer) -> None:
        try:
            scored = await self._online_scorer.handle(SessionEvent.SESSION_DONE, buf)
        except Exception as e:
            logger.warning(
                "[%s] SESSION_DONE scorer failed session=%s: %s",
                self._log_prefix,
                session_id,
                e,
            )
            return
        await self._submit_scored_turns(session_id, scored)

    async def _score_and_submit(self, session_id: str, pending: CapturedTurn, next_state: dict | None) -> None:
        """Score one pending turn (INBOUND or SESSION_DONE) and submit samples."""
        event = SessionEvent.SESSION_DONE if next_state is None else SessionEvent.INBOUND
        buf = SessionBuffer(
            session_id=session_id,
            turn_count=pending.turn + 1,
            pending=pending,
            inbound=next_state,
        )
        try:
            scored = await self._online_scorer.handle(event, buf)
        except Exception as e:
            logger.warning(
                "[%s] scoring failed session=%s turn=%d: %s",
                self._log_prefix,
                session_id,
                pending.turn,
                e,
            )
            scored = [
                ScoredTurn.from_captured(
                    pending,
                    score=0.0,
                    has_next_state=next_state is not None,
                )
            ]
        await self._submit_scored_turns(session_id, scored)

    async def _submit_scored_turns(self, session_id: str, scored: list[ScoredTurn]) -> None:
        submitted = self._submitted.setdefault(session_id, set())
        for item in scored:
            if item.turn in submitted:
                continue
            submitted.add(item.turn)
            try:
                await self.submit_fn(
                    prompt_ids=item.prompt_ids,
                    response_ids=item.response_ids,
                    response_logprobs=item.response_logprobs,
                    score=item.score,
                    session_id=session_id,
                    turn=item.turn,
                    has_next_state=item.has_next_state,
                    **item.extras,
                )
            except Exception as e:
                submitted.discard(item.turn)
                logger.exception(
                    "[%s] submit failed session=%s turn=%d: %s",
                    self._log_prefix,
                    session_id,
                    item.turn,
                    e,
                )
                continue
            logger.info(
                "[%s] submitted session=%s turn=%d score=%.1f",
                self._log_prefix,
                session_id,
                item.turn,
                item.score,
            )

    async def _ensure_gateway_session(self, session_id: str) -> SessionHandle:
        if self.gateway_manager is None:
            raise RuntimeError("gateway_manager is not configured")
        handle = self._gateway_sessions.get(session_id)
        if handle is not None:
            return handle
        handle = await self.gateway_manager.create_session(session_id)
        self._gateway_sessions[session_id] = handle
        return handle

    async def _close_gateway_session(self, session_id: str) -> None:
        if self.gateway_manager is None:
            return
        handle = self._gateway_sessions.pop(session_id, None)
        if handle is None:
            return
        try:
            await self.gateway_manager.abort_session(session_id)
        except KeyError:
            pass

    async def _forward_via_gateway(
        self,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        body: dict[str, Any],
        capture_turn: bool,
    ) -> tuple[dict[str, Any], TurnCapture | None]:
        if self.gateway_manager is None:
            raise RuntimeError("gateway_manager is not configured")
        await self._ensure_gateway_session(session_id)
        forward_body = self._build_forward_body(messages, body)
        self._stamp_capture_flag(forward_body, capture_turn)
        output = await self.gateway_manager.chat_completions(session_id=session_id, payload=forward_body)
        if not capture_turn:
            return output, None
        captures = await self.gateway_manager.pop_turn_captures(session_id=session_id)
        if not captures:
            return output, None
        if len(captures) > 1:
            logger.warning(
                "[%s] session=%s has %d queued captures; using latest",
                self._log_prefix,
                session_id,
                len(captures),
            )
        return output, captures[-1]

    # ------------------------------------------------------------ rollout I/O
    async def _get_or_create_session(self, session_id: str) -> _SessionState:
        async with self._sessions_lock:
            state = self._sessions.get(session_id)
            if state is None:
                state = _SessionState()
                self._sessions[session_id] = state
            return state

    def _stamp_capture_flag(self, forward_body: dict[str, Any], capture_turn: bool) -> None:
        forward_body["capture_turn"] = bool(capture_turn)

    def _build_forward_body(self, messages: list[dict], body: dict[str, Any]) -> dict[str, Any]:
        forward = self._protocol.strip_non_standard_keys(body)
        forward["messages"] = messages
        forward["stream"] = False
        forward.pop("stream_options", None)
        if self.model_name:
            forward["model"] = self.model_name
        forward.setdefault("max_tokens", self.default_max_tokens)
        # Request per-token log-probs so we can build training samples.
        forward["logprobs"] = True
        forward.setdefault("top_logprobs", 0)
        return forward

    async def _forward_main_turn(
        self,
        messages: list[dict],
        body: dict[str, Any],
        *,
        session_id: str,
        capture_turn: bool | None = None,
    ):
        """Forward one trainable turn and capture token-level data.

        During pause (weight sync) we still serve inference but skip capture so
        online agents keep running. Pass ``capture_turn`` to override.
        """
        if capture_turn is None:
            capture_turn = not self.is_paused()
        output, capture = await self._forward_via_gateway(
            session_id=session_id,
            messages=messages,
            body=body,
            capture_turn=capture_turn,
        )
        if capture is None:
            return output, None
        return output, (
            list(capture.prompt_ids),
            list(capture.response_ids),
            list(capture.response_logprobs),
        )

    async def _forward_side(self, messages: list[dict], body: dict[str, Any], *, session_id: str) -> dict[str, Any]:
        output, _ = await self._forward_via_gateway(
            session_id=session_id,
            messages=messages,
            body=body,
            capture_turn=False,
        )
        return output

    # --------------------------------------------------------------- tasks
    def _spawn(self, coro) -> None:
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        task.add_done_callback(self._task_done_cb)

    def _task_done_cb(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error("[%s] background task failed: %s", self._log_prefix, exc, exc_info=exc)

    # --------------------------------------------------------------- stream
    async def _stream_response(self, result: dict[str, Any]):
        import json

        payload = result["response"]
        choice = payload.get("choices", [{}])[0]
        message = choice.get("message", {})
        delta = {"role": "assistant", "content": message.get("content", "") or ""}
        if message.get("tool_calls"):
            delta["tool_calls"] = message["tool_calls"]
        base = {
            "id": payload.get("id", ""),
            "object": "chat.completion.chunk",
            "created": payload.get("created", int(time.time())),
            "model": payload.get("model", ""),
            "session_id": payload.get("session_id", ""),
        }
        first = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        final = {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason", "stop")}]}
        yield f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps(final, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        config = uvicorn.Config(self.app, host=self.host, port=self.port, log_level="info")
        self._server = uvicorn.Server(config=config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        logger.info("[%s] proxy listening on %s:%d", self._log_prefix, self.host, self.port)

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5)
