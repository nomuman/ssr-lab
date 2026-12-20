"""benchmark.py — run the SSR method comparison across every concept in data/.

Methods (all: paraphrase-multilingual-mpnet-base-v2 + anchors_v2, T=10):
  whole     : score the full free-text response
  extract   : score the LLM-extracted one-sentence intent
  ensemble  : mean of whole + extract + sentence-weighted

Also tests calibration transfer: fit the linear stretch on one group of
concepts, apply it to the other group, and see whether MAE still improves.

  uv run --locked python benchmark.py
  uv run --locked python benchmark.py --round6

Writes benchmark.local.json so the published six-concept snapshot stays intact.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ssr_data import read_concept
from ssr_lab import expected, load_anchors, pmf, split_sentences
from ssr_metrics import spearman

ROUND6 = {
    "frozen-bento-subscription",
    "language-app-premium",
    "protein-subscription",
    "smart-humidifier",
    "techo-ai-letter",
    "techo-handwriting",
}


def score_ensemble(text, anchors, whole, extracted):
    sentences = split_sentences(text) or [text]
    distributions = [pmf(sentence, anchors) for sentence in sentences]
    weighted = np.average([expected(p) for p in distributions], weights=[p.max() for p in distributions])
    return float(np.mean([whole, extracted, weighted]))


def metrics(items, scores):
    golds = np.array([it["gold"] for it in items], float)
    s = np.array(scores, float)
    mae = float(np.mean(np.abs(s - golds)))
    sp = spearman(s, golds)
    by = {(it["concept"], it["pid"], it["price"]): v for it, v in zip(items, scores)}
    inv = pairs = 0
    for c in {it["concept"] for it in items}:
        citems = [it for it in items if it["concept"] == c]
        lo, hi = citems[0]["lo"], citems[0]["hi"]
        for pid in {it["pid"] for it in citems}:
            pairs += 1
            if by[(c, pid, hi)] > by[(c, pid, lo)]:
                inv += 1
    return {
        "mae": round(mae, 3),
        "spearman": round(sp, 3) if sp is not None else None,
        "inversions": inv,
        "pairs": pairs,
    }


def loo_cal_mae(items, scores):
    golds = np.array([it["gold"] for it in items], float)
    s = np.array(scores, float)
    preds = np.zeros_like(s)
    for i in range(len(s)):
        m = np.ones(len(s), bool)
        m[i] = False
        if np.ptp(s[m]) == 0:
            preds[i] = golds[m].mean()
            continue
        a, b = np.polyfit(s[m], golds[m], 1)
        preds[i] = np.clip(a * s[i] + b, 1, 5)
    return round(float(np.mean(np.abs(preds - golds))), 3)


def transfer_cal_mae(fit_items, fit_scores, test_items, test_scores):
    fg = np.array([it["gold"] for it in fit_items], float)
    fs = np.array(fit_scores, float)
    a, b = np.polyfit(fs, fg, 1) if np.ptp(fs) > 0 else (0.0, fg.mean())
    tg = np.array([it["gold"] for it in test_items], float)
    ts = np.clip(a * np.array(test_scores, float) + b, 1, 5)
    return round(float(np.mean(np.abs(ts - tg))), 3)


def load_items(round6):
    items = []
    for path in sorted(Path("data").glob("*.json")):
        if path.name.endswith((".gold.json", ".extracts.json")):
            continue
        if round6 and path.stem not in ROUND6:
            continue
        data, extracts, gold = read_concept(path, path.with_suffix(".extracts.json"), path.with_suffix(".gold.json"))

        lo, hi = data["prices"]
        for row in data["responses"]:
            key = f"{row['persona_id']}@{row['price']}"
            items.append(
                {
                    "concept": path.stem,
                    "pid": row["persona_id"],
                    "price": row["price"],
                    "lo": lo,
                    "hi": hi,
                    "text": row["text"],
                    "gold": gold[key],
                    "extract": extracts[key],
                }
            )
    if not items or round6 and {it["concept"] for it in items} != ROUND6:
        raise ValueError("Missing concept files. Run this command from the repository root.")
    return items


def main():
    parser = argparse.ArgumentParser(description="Compare SSR scores with reference labels")
    parser.add_argument("--round6", action="store_true", help="use the original six concepts only")
    args = parser.parse_args()
    items = load_items(args.round6)
    anchors = load_anchors()
    print(f"{len(items)} items across {len({it['concept'] for it in items})} concepts")

    whole = [expected(pmf(it["text"], anchors)) for it in items]
    extracted = [expected(pmf(it["extract"], anchors)) for it in items]
    scores = {
        "mpnet_v2_whole": whole,
        "mpnet_v2_extract": extracted,
        "mpnet_ensemble": [score_ensemble(item["text"], anchors, a, b) for item, a, b in zip(items, whole, extracted)],
    }

    out = {"n_items": len(items), "methods": {}, "per_concept": {}, "calibration": {}}
    for name, sc in scores.items():
        out["methods"][name] = metrics(items, sc)
        out["methods"][name]["loo_cal_mae"] = loo_cal_mae(items, sc)
        print(f"{name}: {out['methods'][name]}")
    for c in sorted({it["concept"] for it in items}):
        idx = [i for i, it in enumerate(items) if it["concept"] == c]
        sub = [items[i] for i in idx]
        out["per_concept"][c] = {name: metrics(sub, [sc[i] for i in idx]) for name, sc in scores.items()}
        print(f"  {c}: whole MAE {out['per_concept'][c]['mpnet_v2_whole']['mae']}")

    techo = [i for i, it in enumerate(items) if it["concept"].startswith("techo-")]
    other = [i for i, it in enumerate(items) if not it["concept"].startswith("techo-")]
    if techo and other:
        for name, sc in scores.items():
            t2o = transfer_cal_mae(
                [items[i] for i in techo], [sc[i] for i in techo], [items[i] for i in other], [sc[i] for i in other]
            )
            o2t = transfer_cal_mae(
                [items[i] for i in other], [sc[i] for i in other], [items[i] for i in techo], [sc[i] for i in techo]
            )
            out["calibration"][name] = {"fit_techo_test_others": t2o, "fit_others_test_techo": o2t}
        print("calibration transfer:", json.dumps(out["calibration"], ensure_ascii=False))

    columns = ("concept", "pid", "price", "gold")
    report = {"items": [{k: it[k] for k in columns} for it in items], "scores": scores, **out}
    path = Path("benchmark.local.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
