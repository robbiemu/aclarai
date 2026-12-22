"""Request and accounting rules for a single, text-only Responses call."""

from .workflow import Held

# Standard, short-context pricing on api.openai.com in nanodollars per token.
# https://developers.openai.com/api/docs/models/gpt-6.1-terra
MODEL = "gpt-6.1-terra"
INPUT = 1_000
OUTPUT = 5_000
MAX_OUTPUT = 1_024
_SHORT_CONTEXT = 272_000


def request_settings(effort: str = "none") -> dict[str, object]:
    """Return the non-input fields for both approval and dispatch."""
    if effort not in ("none", "low"):
        raise Held("unreviewed reasoning effort")
    return {
        "model": MODEL,
        "store": False,
        "service_tier": "default",
        # No explicit breakpoints means no cache reads or premium cache writes.
        "prompt_cache_options": {"mode": "explicit"},
        "reasoning": {"effort": effort},
        "max_output_tokens": MAX_OUTPUT,
    }


def input_bound(prompt: str) -> int:
    """Reserve one token per UTF-8 byte plus a plain-text framing allowance."""
    bound = len(prompt.encode("utf-8")) + 1_024
    if bound > _SHORT_CONTEXT:
        raise Held("input exceeds short-context pricing limit")
    return bound


def reserve_cost(prompt: str) -> int:
    return input_bound(prompt) * INPUT + MAX_OUTPUT * OUTPUT


def _check_details(usage: dict, out: int) -> None:
    """Reject unexpected cache activity, media usage or inconsistent subtotals."""
    src_details = usage.get("input_tokens_details", {})
    out_details = usage.get("output_tokens_details", {})
    if not isinstance(src_details, dict) or not isinstance(out_details, dict):
        raise Held("invalid usage details")
    writes = src_details.get("cache_write_tokens_details", {})
    if not isinstance(writes, dict):
        raise Held("invalid cache details")
    if set(usage) - {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "input_tokens_details",
        "output_tokens_details",
    }:
        raise Held("unexpected usage category")
    for count in (
        *(n for k, n in src_details.items() if k != "cache_write_tokens_details"),
        *(n for k, n in out_details.items() if k != "reasoning_tokens"),
        *writes.values(),
    ):
        if type(count) is not int or count != 0:
            raise Held("unexpected cache or media usage")
    reasoning = out_details.get("reasoning_tokens", 0)
    if type(reasoning) is not int or not 0 <= reasoning <= out:
        raise Held("invalid reasoning token usage")


def _single_item(items: object, kind: str) -> dict:
    if (
        not isinstance(items, list)
        or len(items) != 1
        or not isinstance(items[0], dict)
        or items[0].get("type") != kind
    ):
        raise Held("ambiguous provider output")
    return items[0]


def _explicit(options: object) -> bool:
    """An echo may contain defaults. No implicit breakpoints or prewarming."""
    return (
        isinstance(options, dict)
        and not (set(options) - {"mode", "ttl", "prewarm"})
        and options.get("mode") == "explicit"
        and options.get("ttl") in (None, "30m")
        and options.get("prewarm", False) is False
    )


def validate_response(
    body: object, prompt: str, effort: str = "none"
) -> tuple[str, int, int, int]:
    """Return text, input tokens, output tokens and charge before draft review."""
    if (
        not isinstance(body, dict)
        or body.get("status") != "completed"
        or body.get("error") is not None
        or body.get("incomplete_details") is not None
        or body.get("model") != MODEL
        or body.get("service_tier") != "default"
        or body.get("store", False) is not False
        or body.get("tools", []) != []
        or body.get("object", "response") != "response"
        or body.get("max_output_tokens", MAX_OUTPUT) != MAX_OUTPUT
        or not _explicit(body.get("prompt_cache_options", {"mode": "explicit"}))
    ):
        raise Held("incomplete response or unexpected provider settings")
    usage = body.get("usage")
    if not isinstance(usage, dict):
        raise Held("missing provider usage")
    src = usage.get("input_tokens")
    out = usage.get("output_tokens")
    total = usage.get("total_tokens")
    if (
        type(src) is not int
        or type(out) is not int
        or type(total) is not int
        or not 0 < src <= input_bound(prompt)
        or not 0 < out <= MAX_OUTPUT
        or total != src + out
    ):
        raise Held("ambiguous provider usage")
    _check_details(usage, out)

    if "reasoning" in body:
        reported = body["reasoning"]
        if not isinstance(reported, dict) or reported.get("effort") != effort:
            raise Held("unexpected reasoning effort")
    # The API can prepend an opaque reasoning item on stateless calls. It is
    # never part of the answer and must not be saved or supplied to a new call.
    items = body.get("output")
    if (
        isinstance(items, list)
        and len(items) == 2
        and isinstance(items[0], dict)
        and items[0].get("type") == "reasoning"
    ):
        items = items[1:]
    message = _single_item(items, "message")
    if (
        message.get("status", "completed") != "completed"
        or message.get("role", "assistant") != "assistant"
    ):
        raise Held("unexpected provider message")
    answer = _single_item(message.get("content"), "output_text").get("text")
    if not isinstance(answer, str) or not answer.strip():
        raise Held("empty provider output")
    # output_tokens already includes any non-visible reasoning and formatting.
    return answer, src, out, src * INPUT + out * OUTPUT
