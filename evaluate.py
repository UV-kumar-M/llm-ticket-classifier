import os
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from classifier import MODEL, classify_ticket

load_dotenv()

ROOT = Path(__file__).resolve().parent
CLASSES = ["Low", "Medium", "High", "Critical"]
CACHE_PATH = ROOT / "lab_cache.json"
RESULTS_PATH = ROOT / "lab_results.json"

def save_cache(cache: dict) -> None:
    tmp = CACHE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    os.replace(tmp, CACHE_PATH)


def select_few_shot(query: str, train_df: pd.DataFrame, k: int = 3) -> list[dict]:
    q_words = set(query.lower().split())
    scored = []
    for _, r in train_df.iterrows():
        t_words = set(f"{r['title']} {r['description']}".lower().split())
        scored.append((len(q_words & t_words) / max(len(q_words | t_words), 1), r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r.to_dict() for _, r in scored[:k]]


def build_prompt(row: pd.Series, examples: list[dict] | None = None) -> tuple[str, str]:
    sys_msg = (
        "You are a support ticket priority classifier. "
        "Classify into exactly one priority: Low, Medium, High, or Critical. "
        'Return ONLY valid JSON: {"ticket_id": "...", "priority": "..."}'
    )
    ex_text = ""
    if examples:
        blocks = [
            f"<example><title>{e['title']}</title><description>{e['description']}</description><priority>{e['priority']}</priority></example>"
            for e in examples
        ]
        ex_text = "Examples:\n" + "\n".join(blocks) + "\n\n"
    usr_msg = f"{ex_text}<ticket><id>{row['ticket_id']}</id><channel>{row['channel']}</channel><title>{row['title']}</title><description>{row['description']}</description></ticket>"
    return sys_msg, usr_msg


def eval_ml_baseline(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words=None)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ])
    tr_text = (train_df["title"].fillna("") + " " + train_df["description"].fillna("")).str.strip()
    te_text = (test_df["title"].fillna("") + " " + test_df["description"].fillna("")).str.strip()
    pipe.fit(tr_text, train_df["priority"])

    preds, lats = [], []
    for txt in te_text:
        t0 = time.perf_counter()
        preds.append(pipe.predict([txt])[0])
        lats.append((time.perf_counter() - t0) * 1000)

    return {
        "variant": "Day 10 ML Baseline (TF-IDF + LogReg)",
        "accuracy": round(float(accuracy_score(test_df["priority"], preds)), 4),
        "macro_f1": round(float(f1_score(test_df["priority"], preds, labels=CLASSES, average="macro", zero_division=0)), 4),
        "cost_per_1k": 0.0,
        "p95_ms": round(float(np.percentile(lats, 95)), 3),
        "errors": 0,
        "failure_rate": 0.0,
    }

def eval_llm(name: str, mode: str, train_df: pd.DataFrame, test_df: pd.DataFrame, cache: dict, use_cache: bool, fresh_ids: set[str]) -> tuple[dict, list]:
    preds, costs, lats, errors = [], [], [], 0
    for i, (_, row) in enumerate(test_df.iterrows(), 1):
        tid = row["ticket_id"]
        ex = select_few_shot(f"{row['title']} {row['description']}", train_df) if mode == "few" else None
        sys_msg, usr_msg = build_prompt(row, ex)
        out = classify_ticket(f"{mode}:{tid}", sys_msg, usr_msg, tid, cache, use_cache=use_cache and tid not in fresh_ids)
        preds.append(out["priority"])
        costs.append(out["cost"])
        lats.append(out["lat_ms"])
        errors += out["error"]
        if i % 10 == 0:
            save_cache(cache)
            print(f"  [{mode}] {i}/{len(test_df)} done...", flush=True)

    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    valid = [(t, p) for t, p in zip(test_df["priority"], preds) if p is not None]
    yt, yp = zip(*valid) if valid else ([], [])
    summary = {
        "variant": name,
        "accuracy": round(float(accuracy_score(yt, yp)), 4) if valid else 0.0,
        "macro_f1": round(float(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0)), 4) if valid else 0.0,
        "cost_per_1k": round(float(sum(costs) / len(test_df) * 1000), 4),
        "p95_ms": round(float(np.percentile(lats, 95)), 1),
        "errors": errors,
        "failure_rate": round(errors / len(test_df), 4),
    }
    return summary, preds


def build_recommendation(ml: dict, zs: dict, fs: dict) -> str:
    best = max([zs, fs], key=lambda r: r["macro_f1"])
    if ml["macro_f1"] >= best["macro_f1"]:
        return (
            f"Recommendation: Use Day 10 ML Baseline on this test set "
            f"({ml['accuracy']:.4f} Acc, {ml['macro_f1']:.4f} Macro-F1, ${ml['cost_per_1k']:.4f}/1k, {ml['p95_ms']:.2f} ms p95) "
            f"over {best['variant']} ({best['accuracy']:.4f} Acc, {best['macro_f1']:.4f} Macro-F1, "
            f"${best['cost_per_1k']:.4f}/1k, {best['p95_ms']:.1f} ms p95). "
            f"Trade-off: supervised TF-IDF + LogReg wins on recurring templates at zero API cost and sub-2ms latency."
        )
    return (
        f"Recommendation: Consider {best['variant']} ({best['macro_f1']:.4f} Macro-F1 vs {ml['macro_f1']:.4f} baseline) "
        f"if the +${best['cost_per_1k']:.4f}/1k cost and {best['p95_ms']:.1f} ms latency trade-off is acceptable."
    )



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true", help="Bypass cache for all calls.")
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / "tickets_labelled.csv")
    test_id_list = json.loads((ROOT / "data" / "grouped_test_ticket_ids.json").read_text(encoding="utf-8"))
    if len(test_id_list) != len(set(test_id_list)) or not test_id_list:
        raise ValueError("Invalid grouped_test_ticket_ids.json")
    test_ids = set(test_id_list)
    train_df = df[~df["ticket_id"].isin(test_ids)].copy()
    test_df = df[df["ticket_id"].isin(test_ids)].copy()
    if train_df.empty or len(test_df) != len(test_id_list):
        raise ValueError("Train/test split mismatch")

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    fresh_ids = set(test_df["ticket_id"].head(20))

    ml_res = eval_ml_baseline(train_df, test_df)
    zs_res, _ = eval_llm(f"LLM Zero-Shot ({MODEL})", "zero", train_df, test_df, cache, not args.fresh, set())
    fs_res, fs_preds = eval_llm(f"LLM Few-Shot ({MODEL})", "few", train_df, test_df, cache, not args.fresh, fresh_ids)

    matches, pairs = 0, 0
    for idx, (_, row) in enumerate(test_df.head(20).iterrows()):
        sys_msg, usr_msg = build_prompt(row, select_few_shot(f"{row['title']} {row['description']}", train_df))
        rep = classify_ticket(f"repeat:{row['ticket_id']}", sys_msg, usr_msg, row["ticket_id"], cache, use_cache=False)
        if fs_preds[idx] is not None and rep["priority"] is not None:
            pairs += 1
            matches += int(rep["priority"] == fs_preds[idx])

    consistency = round(matches / pairs * 100, 1) if pairs else 0.0
    rec = build_recommendation(ml_res, zs_res, fs_res)
    print("\n=== Day 11 Lab Comparison (n=200 grouped test tickets) ===")
    print(pd.DataFrame([ml_res, zs_res, fs_res]).to_string(index=False))
    print(f"\nFresh repeat consistency (n={pairs}): {consistency}%\n\n{rec}")

    RESULTS_PATH.write_text(
        json.dumps({"table": [ml_res, zs_res, fs_res], "repeat_consistency_pct": consistency, "recommendation": rec}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()