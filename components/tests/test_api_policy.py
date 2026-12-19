"""Synthetic wire receipts only. These tests require no API connection."""

import pytest
from aclarai.api_policy import (
    INPUT,
    MAX_OUTPUT,
    MODEL,
    OUTPUT,
    input_bound,
    request_settings,
    reserve_cost,
    validate_response,
)
from aclarai.workflow import Held


def receipt() -> dict:
    return {
        "model": MODEL,
        "service_tier": "default",
        "status": "completed",
        "usage": {"input_tokens": 203, "output_tokens": 64, "total_tokens": 267},
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "{}"}]}
        ],
    }


def test_text_only_request_policy():
    expected = {
        "model": "gpt-6.1-terra",
        "store": False,
        "service_tier": "default",
        "prompt_cache_options": {"mode": "explicit"},
        "reasoning": {"effort": "none"},
        "max_output_tokens": 1024,
    }
    assert request_settings() == expected
    assert (INPUT, OUTPUT) == (1000, 5000)


def test_reservation_uses_utf8_bytes_and_rejects_long_context():
    assert input_bound("é") == 1026
    assert reserve_cost("é") == 1026 * 1000 + 1024 * 5000
    largest = "a" * (272_000 - 1024)
    assert input_bound(largest) == 272_000
    with pytest.raises(Held):
        reserve_cost(largest + "a")


def test_usage_accounted_before_semantic_review_including_abstention():
    body = receipt()
    assert validate_response(body, "test") == ("{}", 203, 64, 523_000)
    body["usage"]["input_tokens_details"] = {
        "cached_tokens": 0,
        "cache_write_tokens": 0,
        "cache_write_tokens_details": {"ttl_30m_tokens": 0, "ttl_12h_tokens": 0},
    }
    body["usage"]["output_tokens_details"] = {"reasoning_tokens": 9}
    assert validate_response(body, "test") == ("{}", 203, 64, 523_000)


def test_full_receipt_is_bounded_by_reservation():
    body = receipt()
    src = input_bound("test")
    body["usage"] = {
        "input_tokens": src,
        "output_tokens": MAX_OUTPUT,
        "total_tokens": src + MAX_OUTPUT,
    }
    assert validate_response(body, "test")[-1] == reserve_cost("test")


@pytest.mark.parametrize("key", ["model", "service_tier", "status", "usage", "output"])
def test_missing_required_field(key):
    body = receipt()
    del body[key]
    with pytest.raises(Held):
        validate_response(body, "test")


@pytest.mark.parametrize(
    "patch",
    [
        {"model": "gpt-6.1-terra-unreviewed"},
        {"service_tier": "priority"},
        {"status": "incomplete"},
        {"incomplete_details": {"reason": "max_output_tokens"}},
        {"error": {}},
        {"store": True},
        {"tools": [{"type": "web_search"}]},
        {"object": "not_a_response"},
        {"max_output_tokens": 500000},
        {"prompt_cache_options": {"mode": "auto"}},
        {"usage": None},
        {"output": []},
        {"output": receipt()["output"] * 2},
        {"output": [{"type": "function_call"}]},
    ],
)
def test_wrong_or_ambiguous_response(patch):
    with pytest.raises(Held):
        validate_response(receipt() | patch, "test")


@pytest.mark.parametrize(
    "patch",
    [
        {"input_tokens": True, "total_tokens": 65},
        {"output_tokens": 64.0},
        {"total_tokens": 267.0},
        {"total_tokens": 266},
        {"input_tokens": 0, "total_tokens": 64},
        {"output_tokens": 0, "total_tokens": 203},
        {"input_tokens": 1029, "total_tokens": 1093},
        {"output_tokens": 1025, "total_tokens": 1228},
        {"input_tokens_details": {"cached_tokens": 1}},
        {"input_tokens_details": {"cache_write_tokens": 1}},
        {"input_tokens_details": {"cache_write_tokens": False}},
        {"input_tokens_details": {"cache_write_tokens_details": {"ttl_12h_tokens": 1}}},
        {"input_tokens_details": {"cache_write_tokens_details": None}},
        {"output_tokens_details": {"reasoning_tokens": 65}},
        {"output_tokens_details": {"audio_tokens": 1}},
        {"output_tokens_details": {"image_tokens": 1}},
        {"input_tokens_details": {"image_tokens": 1}},
        {"unexpected": 17},
        {"output_tokens_details": []},
    ],
)
def test_invalid_usage(patch):
    body = receipt()
    body["usage"].update(patch)
    with pytest.raises(Held):
        validate_response(body, "test")


@pytest.mark.parametrize(
    "patch",
    [
        {"role": "user"},
        {"status": "incomplete"},
        {"content": [{"type": "refusal"}]},
        {"content": [{"type": "output_text", "text": " "}]},
        {"content": [{"type": "output_text", "text": "a"}] * 2},
    ],
)
def test_requires_unambiguous_assistant_message(patch):
    body = receipt()
    body["output"][0].update(patch)
    with pytest.raises(Held):
        validate_response(body, "test")


def test_explicit_cache_defaults_do_not_authorize_writes():
    echo = receipt() | {
        "prompt_cache_options": {"mode": "explicit", "ttl": "30m", "prewarm": False}
    }
    assert validate_response(echo, "test")[-1] == 523000
    echo["prompt_cache_options"]["prewarm"] = True
    with pytest.raises(Held):
        validate_response(echo, "test")


def test_opaque_reasoning_is_ignored_but_tools_are_not():
    echo = receipt() | {"reasoning": {"effort": "low"}}
    echo["output"].insert(0, {"type": "reasoning", "encrypted_content": "opaque"})
    assert validate_response(echo, "test", "low")[0] == "{}"
    echo["output"][0]["type"] = "function_call"
    with pytest.raises(Held):
        validate_response(echo, "test", "low")
