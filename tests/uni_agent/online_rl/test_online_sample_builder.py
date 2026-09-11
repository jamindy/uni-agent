"""Tensor layout for per-turn online-RL samples."""

from __future__ import annotations

from uni_agent.online_rl.tensors import build_base_tensors, left_pad, right_pad


def test_left_pad_and_right_pad():
    tokens, attn = left_pad([1, 2, 3], 5, pad_id=0)
    assert tokens == [0, 0, 1, 2, 3]
    assert attn == [0, 0, 1, 1, 1]

    tokens, attn = right_pad([1, 2, 3], 5, pad_id=0)
    assert tokens == [1, 2, 3, 0, 0]
    assert attn == [1, 1, 1, 0, 0]

    assert left_pad([1, 2, 3, 4], 2, pad_id=0)[0] == [3, 4]
    assert right_pad([1, 2, 3, 4], 2, pad_id=0)[0] == [1, 2]


def test_build_base_tensors_prompt_holds_history_response_is_this_turn():
    prompt_length, response_length = 6, 4
    # prompt = history (user0+assistant0+user1), response = this turn only
    base = build_base_tensors(
        prompt_ids=[11, 12, 13],
        response_ids=[21, 22],
        response_logprobs=[-0.1, -0.2],
        pad_token_id=0,
        prompt_length=prompt_length,
        response_length=response_length,
    )
    t = base.tensors
    assert base.valid_response_length == 2
    assert t["prompts"][0].tolist() == [0, 0, 0, 11, 12, 13]
    assert t["responses"][0].tolist() == [21, 22, 0, 0]
    assert t["response_mask"][0].tolist() == [1, 1, 0, 0]


def test_rollout_sample_neutral_keys():
    from uni_agent.online_rl.sample_builder import build_rollout_sample

    common = dict(
        prompt_ids=[11, 12],
        response_ids=[21],
        response_logprobs=[-0.3],
        score=1.0,
        sample_id="s",
        uid="u",
        pad_token_id=0,
        prompt_length=4,
        response_length=3,
        param_version=7,
        turn=2,
        has_next_state=True,
    )
    generic = build_rollout_sample(**common)
    nt = generic.full_batch.non_tensor_batch
    assert nt["prm_score"][0] == 1.0
    assert nt["has_next_state"][0] is True
    assert nt["turn"][0] == 2
    assert nt["__num_turns__"][0] == 1
    assert "openclaw_prm_score" not in nt
