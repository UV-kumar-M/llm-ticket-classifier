from types import SimpleNamespace
import classifier as c
import evaluate as ev


def _resp(text: str, pt: int = 10, ct: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct),
    )


def test_retry_and_cost_accounting(monkeypatch):
    resps = iter([_resp("bad json"), _resp('{"ticket_id":"T1","priority":"High"}')])
    monkeypatch.setattr(c, "_client", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: next(resps)))))
    cache = {}
    out = c.classify_ticket("zero:T1", "sys", "usr", "T1", cache, use_cache=False)
    assert out["priority"] == "High" and out["error"] == 0 and out["total_tokens"] == 30
    assert len(cache) == 1


def test_exhausted_failure_not_cached(monkeypatch):
    resps = iter([_resp("bad") for _ in range(c.MAX_ATTEMPTS)])
    monkeypatch.setattr(c, "_client", SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: next(resps)))))
    cache = {}
    out = c.classify_ticket("zero:T2", "sys", "usr", "T2", cache, use_cache=False)
    assert out["priority"] is None and out["error"] == 1 and cache == {}


def test_recommendation_uses_macro_f1():
    ml = {"variant": "ML", "accuracy": 0.94, "macro_f1": 0.93, "cost_per_1k": 0.0, "p95_ms": 1.2}
    zs = {"variant": "ZS", "accuracy": 0.73, "macro_f1": 0.75, "cost_per_1k": 0.08, "p95_ms": 2900.0}
    fs = {"variant": "FS", "accuracy": 0.71, "macro_f1": 0.71, "cost_per_1k": 0.13, "p95_ms": 4800.0}
    assert "ML Baseline" in ev.build_recommendation(ml, zs, fs)