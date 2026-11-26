import hashlib
import json
import os
import time
from typing import Literal

from openai import BadRequestError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

BASE_URL = "https://api.groq.com/openai/v1"
MODEL = "qwen/qwen3.8-27b"
IN_PER_1M, OUT_PER_1M = 0.80, 4.00
MAX_ATTEMPTS = 4
_client: OpenAI | None = None


class TicketPred(BaseModel):
    ticket_id: str
    priority: Literal["Low", "Medium", "High", "Critical"]


def get_client() -> OpenAI:
    global _client
    if _client is None:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is missing in .env")
        _client = OpenAI(base_url=BASE_URL, api_key=key)
    return _client


def make_cache_key(tag: str, sys_msg: str, usr_msg: str) -> str:
    payload = json.dumps({"tag": tag, "model": MODEL, "sys": sys_msg, "usr": usr_msg}, sort_keys=True)
    return f"{tag}:{hashlib.sha256(payload.encode()).hexdigest()}"


def classify_ticket(
    tag: str, sys_msg: str, usr_msg: str, ticket_id: str, cache: dict, use_cache: bool = True
) -> dict:
    ckey = make_cache_key(tag, sys_msg, usr_msg)
    if use_cache and ckey in cache:
        return {**cache[ckey], "cache_hit": True}

    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]
    t0 = time.perf_counter()
    cost, tokens = 0.0, 0

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = get_client().chat.completions.create(
                model=MODEL,
                temperature=0.0,
                max_tokens=600,
                response_format={"type": "json_object"},
                messages=messages,
            )
            time.sleep(2.1)
        except RateLimitError:
            print(f"  [429] {ticket_id} rate-limited, retrying in {3 * attempt}s...", flush=True)
            if attempt < MAX_ATTEMPTS:
                time.sleep(3 * attempt)
            continue
        except BadRequestError:
            print(f"  [400] {ticket_id} JSON failed, retrying...", flush=True)
            continue

        if resp.usage:
            cost += (resp.usage.prompt_tokens * IN_PER_1M + resp.usage.completion_tokens * OUT_PER_1M) / 1_000_000
            tokens += resp.usage.total_tokens

        raw = resp.choices[0].message.content or "{}"
        try:
            pred = TicketPred.model_validate_json(raw)
        except ValidationError as e:
            messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Invalid JSON: {e}"}]
            continue

        if pred.ticket_id != ticket_id:
            messages += [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"ticket_id must be {ticket_id}"},
            ]
            continue

        res = {
            "priority": pred.priority,
            "cost": cost,
            "lat_ms": (time.perf_counter() - t0) * 1000,
            "error": 0,
            "total_tokens": tokens,
            "cache_hit": False,
        }
        cache[ckey] = {k: v for k, v in res.items() if k != "cache_hit"}
        return res

    return {
        "priority": None,
        "cost": cost,
        "lat_ms": (time.perf_counter() - t0) * 1000,
        "error": 1,
        "total_tokens": tokens,
        "cache_hit": False,
    }