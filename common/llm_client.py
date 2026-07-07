"""Thin wrapper around the Anthropic API used by every other module.

Kept in one place so retry/parsing logic isn't duplicated across the
dataset builder, generator, and evaluator.
"""
import json
import os
import re
import time

from dotenv import load_dotenv

load_dotenv()

MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")

_client = None


def get_client():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    return _client


def complete(system: str, user: str, max_tokens: int = 1024, retries: int = 5) -> str:
    """Single-turn completion with exponential backoff on transient errors.

    No `temperature` param - claude-sonnet-5 rejects it outright
    ("temperature is deprecated for this model"), so sampling is left at
    the model's default.
    """
    client = get_client()
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=MODEL,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            # This model emits extended-thinking blocks before the actual
            # text block, so index 0 isn't reliably the answer - find the
            # text block explicitly.
            for block in resp.content:
                if getattr(block, "type", None) == "text":
                    return block.text
            raise ValueError(f"no text block in response content: {resp.content!r}")
        except Exception as e:  # noqa: BLE001 - want to retry on anything transient
            last_err = e
            if attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 20))
    raise last_err  # pragma: no cover


def _extract_json(text: str) -> dict:
    text = text.strip()
    # Models sometimes wrap JSON in ```json fences despite instructions.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        # Fall back to the first {...} block in the response.
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        if brace:
            text = brace.group(0)
    return json.loads(text)


def complete_json(system: str, user: str, max_tokens: int = 1024, retries: int = 4) -> dict:
    """Ask for a JSON object and parse it, retrying on malformed output."""
    last_err = None
    for attempt in range(retries):
        raw = complete(system, user, max_tokens=max_tokens)
        try:
            return _extract_json(raw)
        except (json.JSONDecodeError, AttributeError) as e:
            last_err = e
            user = user + "\n\nYour previous reply was not valid JSON. Return ONLY a single valid JSON object, no prose, no markdown fences."
    raise ValueError(f"Failed to get valid JSON after {retries} attempts: {last_err}")
