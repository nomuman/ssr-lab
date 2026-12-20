"""Compare full answers and intent extracts with the multilingual MPNet model.

From the repository root:
  uv run --locked python ssr_lab.py score data/techo-ai-letter.json
  uv run --locked python ssr_lab.py score data/techo-ai-letter.json --extracts data/techo-ai-letter.extracts.json
  uv run --locked python ssr_lab.py evaluate
"""

import argparse
import re
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from ssr_data import load_responses, read_concept

MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
TEMPERATURE = 10


CALIBRATION = {"whole": (1.51, -1.92), "ensemble": (1.62, -2.36)}
USE_CALIBRATION = False


def calibrate(score, mode):
    if not USE_CALIBRATION:
        return score
    a, b = CALIBRATION[mode]
    return float(np.clip(a * score + b, 1, 5))


_model = None
_cache = {}


def embed(texts):
    global _model
    if _model is None:
        _model = TextEmbedding(model_name=MODEL)
    todo = [t for t in texts if t not in _cache]
    if todo:
        for t, v in zip(todo, _model.embed(todo), strict=True):
            e = np.array(v, dtype=np.float64)
            length = np.linalg.norm(e)
            if not np.isfinite(length) or length == 0:
                raise ValueError("Cannot use a nonfinite or zero embedding")
            _cache[t] = e / length
    return np.array([_cache[t] for t in texts])


def load_anchors(path="anchors_v2.json"):
    raw = load_responses(path)
    return {int(k): v for k, v in raw.items()}


def pmf(text, anchors):
    a_texts, a_levels = [], []
    for lvl in range(1, 6):
        for t in anchors[lvl]:
            a_texts.append(t)
            a_levels.append(lvl)
    A = embed(a_texts)
    x = embed([text])[0]
    sims = A @ x
    ls = [float(np.mean(sims[[j for j, l in enumerate(a_levels) if l == lvl]])) for lvl in range(1, 6)]
    w = np.power(np.clip(np.array(ls), 0.01, None), TEMPERATURE)
    return w / w.sum()


def expected(p):
    return float(np.dot(p, np.arange(1, 6)))


def split_sentences(text):
    return [s.strip() for s in re.split(r"[。！？]", text) if len(s.strip()) >= 4]


def score_response(text, anchors, extract_text=None):
    whole = expected(pmf(text, anchors))
    if extract_text is None:
        return calibrate(whole, "whole")
    ext = expected(pmf(extract_text, anchors))
    sents = split_sentences(text) or [text]
    exps, confs = [], []
    for s in sents:
        p = pmf(s, anchors)
        exps.append(expected(p))
        confs.append(float(np.max(p)))
    wmean = float(np.average(exps, weights=confs))
    return calibrate(float(np.mean([whole, ext, wmean])), "ensemble")


def cmd_score(args):
    data, extracts, _ = read_concept(args.file, args.extracts)
    anchors = load_anchors()

    personas = {p["id"]: p for p in data["personas"]}
    rows = []
    for r in data["responses"]:
        ext = extracts[f"{r['persona_id']}@{r['price']}"] if extracts else None

        s = score_response(r["text"], anchors, ext)
        rows.append((r, personas[r["persona_id"]]["segment"], s))
    print(f"Concept: {data['concept']}")
    for price in data["prices"]:
        vals = [s for r, _, s in rows if r["price"] == price]
        print(f"  @{price}: mean {np.mean(vals):.2f}  (n={len(vals)})")
    for seg in sorted({sg for _, sg, _ in rows}):
        line = []
        for price in data["prices"]:
            vals = [s for r, sg, s in rows if r["price"] == price and sg == seg]
            if vals:
                line.append(f"@{price} {np.mean(vals):.2f}")
        print(f"    {seg}: {' / '.join(line)}")


def concept_files():
    import glob

    return sorted(f for f in glob.glob("data/*.json") if ".gold." not in f and ".extracts." not in f)


def cmd_evaluate(args):
    anchors = load_anchors()
    datasets = [
        read_concept(path, path.with_suffix(".extracts.json"), path.with_suffix(".gold.json"))
        for path in map(Path, concept_files())
    ]
    if not datasets:
        raise ValueError("No concepts found under data/. Run from the repository root.")
    for mode in ["whole", "ensemble"]:
        errs, inv, pairs = [], 0, 0
        for data, extracts, gold in datasets:
            got = {}
            for r in data["responses"]:
                key = f"{r['persona_id']}@{r['price']}"
                ext = extracts[key] if mode == "ensemble" else None
                s = score_response(r["text"], anchors, ext)
                got[r["persona_id"], r["price"]] = s
                errs.append(abs(s - gold[key]))
            lo, hi = data["prices"]
            for pid in {p["id"] for p in data["personas"]}:
                pairs += 1
                if got[pid, hi] > got[pid, lo]:
                    inv += 1
        print(f"{mode}: MAE {np.mean(errs):.3f}  inversions {inv}/{pairs}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("score")
    sp.add_argument("file")
    sp.add_argument("--extracts", default=None)
    sp.set_defaults(fn=cmd_score)
    ep = sub.add_parser("evaluate")
    ep.set_defaults(fn=cmd_evaluate)
    ap.add_argument("--calibrate", action="store_true", help="apply the round-5 linear calibration fitted on gold.json")
    args = ap.parse_args()
    globals()["USE_CALIBRATION"] = args.calibrate
    try:
        args.fn(args)
    except (OSError, ValueError) as error:
        ap.error(str(error))


if __name__ == "__main__":
    main()
