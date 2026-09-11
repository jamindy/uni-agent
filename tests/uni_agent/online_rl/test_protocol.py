"""Unit tests for the generic online-RL client protocol."""

from uni_agent.online_rl.protocol import DefaultClientProtocol


def test_default_protocol_all_turns_trainable():
    proto = DefaultClientProtocol()
    assert proto.parse_session_id(None, {}) == "default"
    assert proto.parse_session_id("s1", {"session_id": "ignored"}) == "s1"
    assert proto.parse_session_id(None, {"session_id": "s2"}) == "s2"
    assert proto.parse_turn_type(None, {}) == "main"
    assert proto.is_trainable("side") is True
    assert proto.is_trainable("main") is True
    assert proto.is_session_done(None, {}) is False
    assert proto.is_session_done("true", {}) is True
    assert proto.is_session_done(None, {"session_done": "yes"}) is True


def test_default_protocol_strips_control_keys():
    proto = DefaultClientProtocol()
    body = {"messages": [], "turn_type": "main", "session_id": "x", "temperature": 0.6}
    forward = proto.strip_non_standard_keys(body)
    assert "turn_type" not in forward
    assert "session_id" not in forward
    assert forward["temperature"] == 0.6
    assert forward["messages"] == []
