"""ssr_score.py — standalone Semantic Similarity Rating (SSR) scorer.

Scores free-text responses on a 5-point Likert scale by embedding similarity
to anchor statements. No API key needed: embeddings run locally via fastembed.

Run with uv and Python 3.11 or later:
  uv run --no-project --python '>=3.11' --with fastembed==0.10.0 --with numpy python ssr_score.py responses.local.json
  uv run --no-project --python '>=3.11' --with fastembed==0.10.0 --with numpy python ssr_score.py responses.local.json \
      --anchors satisfaction_en --mode ensemble --out scores.local.json

Input formats:
  A) lab format: {"concept": str, "prices": [lo, hi],
                  "personas": [{"id": 1, "segment": str, "profile": str}],
                  "responses": [{"persona_id": 1, "price": 300,
                                 "text": str, "extract": optional str}]}
  B) simple list: [{"id": "r1", "text": str,
                    "extract": optional str, "group": optional str}]

Modes:
  whole    : score the full response text (no preparation needed)
  extract  : score the one-sentence intent extract (write extracts first;
             items without an extract fall back to whole-text)
  ensemble : mean of whole + extract + sentence-weighted (best balance of
             accuracy and price-inversion resistance in the ssr-lab benchmark)
"""

import argparse
import json
import math
import re
import sys
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from statistics import fmean

PRESETS = {
    "purchase_ja": "anchors_purchase_intent_ja.json",
    "purchase_en": "anchors_purchase_intent_en.json",
    "satisfaction_ja": "anchors_satisfaction_ja.json",
    "satisfaction_en": "anchors_satisfaction_en.json",
}
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"


def anchor_file(spec):
    if spec in PRESETS:
        return Path(__file__).resolve().parents[1] / "assets" / PRESETS[spec]
    return Path(spec)


def load_anchors(spec):
    raw = json.loads(anchor_file(spec).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != set("12345"):
        raise ValueError("Provide anchor levels 1 through 5")
    for level, lines in raw.items():
        if not isinstance(lines, list) or not lines or not all(isinstance(x, str) and x.strip() for x in lines):
            raise ValueError(f"Expected a nonempty list of statements at level {level}")
    return {int(k): v for k, v in raw.items()}


def make_pmf_fn(anchors, temperature, model_name):
    import numpy as np
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)

    def unit(vector):
        values = np.asarray(vector, dtype=np.float64)
        length = np.linalg.norm(values)
        if not np.isfinite(length) or length == 0:
            raise ValueError("Cannot use a nonfinite or zero embedding")
        return values / length

    lines = [sentence for level in range(1, 6) for sentence in anchors[level]]
    reference = np.asarray([unit(v) for v in model.embed(lines, batch_size=32)])
    offsets = np.cumsum([0] + [len(anchors[i]) for i in range(1, 6)])

    @lru_cache(maxsize=256)
    def pmf(text):
        vector = unit(next(iter(model.embed([text]))))
        sims = reference @ vector
        means = np.array([sims[a:b].mean() for a, b in pairwise(offsets)])
        base = np.clip(means, 0.01, 1)
        weights = np.power(base / base.max(), temperature)
        return weights / weights.sum()

    return pmf


def expected(p):
    return float(sum(i * weight for i, weight in enumerate(p, 1)))


def split_sentences(text):
    return [s.strip() for s in re.split(r"[。！？.!?]", text) if len(s.strip()) >= 4]


def score_item(item, pmf, mode):
    whole_p = pmf(item["text"])
    whole = expected(whole_p)
    if mode == "whole":
        return whole, whole_p, "whole"
    ext_text = item.get("extract")
    if not ext_text:
        return whole, whole_p, "whole (no extract)"
    extracted = pmf(ext_text)
    if mode == "extract":
        return expected(extracted), extracted, "extract"
    sentences = split_sentences(item["text"]) or [item["text"]]
    distributions = [pmf(sentence) for sentence in sentences]
    confidence = [max(p) for p in distributions]
    weighted = [sum(p * w for p, w in zip(column, confidence)) / sum(confidence) for column in zip(*distributions)]
    combined = [fmean(column) for column in zip(whole_p, extracted, weighted)]
    return expected(combined), combined, "ensemble"


def identifier(value, field):
    if isinstance(value, str) and value.strip():
        return value
    if type(value) is int or type(value) is float and math.isfinite(value):
        return str(value)
    raise ValueError(f"Invalid {field}")


def normalize(data):
    simple = isinstance(data, list)
    if not (simple or isinstance(data, dict)):
        raise ValueError("Expected a list or a lab dataset")
    rows = data if simple else data.get("responses")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Provide at least one response")

    segments = {}
    if not simple:
        people = data.get("personas", [])
        if not isinstance(people, list):
            raise ValueError("Expected a list of personas")
        for person in people:
            if not isinstance(person, dict) or not isinstance(person.get("segment", ""), str):
                raise TypeError("Invalid persona")
            pid = identifier(person.get("id"), "persona id")
            if pid in segments:
                raise ValueError("Duplicate persona id")
            segments[pid] = person.get("segment", "")

    items = []
    keys = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"Missing text in response {index + 1}")
        extract = row.get("extract")
        if extract is not None and not isinstance(extract, str):
            raise ValueError(f"Invalid extract in response {index + 1}")
        item = {"text": row["text"], "extract": extract.strip() if extract else None}
        if simple:
            key = identifier(row.get("id", index), "response id")
            item["group"] = identifier(row.get("group", "all"), "group")
        else:
            pid = identifier(row.get("persona_id"), "persona id")
            if segments and pid not in segments:
                raise ValueError(f"Unknown persona in response {index + 1}")
            price = identifier(row.get("price"), "price")
            key = f"{pid}@{price}"
            item["group"] = f"price:{price}"
            item["segment"] = segments.get(pid, "")
        if key in keys:
            raise ValueError(f"Duplicate response key in row {index + 1}")
        keys.add(key)
        items.append({"key": key, **item})
    return items


def main():
    ap = argparse.ArgumentParser(description="SSR scorer (see module docstring)")
    ap.add_argument("input")
    ap.add_argument(
        "--anchors",
        default="purchase_ja",
        help="preset (purchase_ja, purchase_en, satisfaction_ja, satisfaction_en) or path to anchors JSON",
    )
    ap.add_argument("--mode", choices=["whole", "extract", "ensemble"], default="whole")
    ap.add_argument("--temperature", type=float, default=10)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if not math.isfinite(args.temperature) or args.temperature <= 0:
        ap.error("--temperature must be a positive finite number")
    try:
        source = Path(args.input)
        if args.out:
            target = Path(args.out)
            if (
                target.is_symlink()
                or target.exists()
                and (not target.is_file() or target.samefile(source) or target.samefile(anchor_file(args.anchors)))
            ):
                ap.error("Choose an output file separate from the input and anchors")
            if not target.parent.is_dir():
                ap.error("Output directory does not exist")
        items = normalize(json.loads(source.read_text(encoding="utf-8")))
        anchors = load_anchors(args.anchors)
    except (TypeError, ValueError, OSError) as error:
        ap.error(str(error))
    pmf = make_pmf_fn(anchors, args.temperature, args.model)

    results = []
    for it in items:
        s, p, used = score_item(it, pmf, args.mode)
        results.append(
            {
                "key": it["key"],
                "group": it["group"],
                "score": round(s, 3),
                "pmf": [round(float(x), 6) for x in p],
                "mode_used": used,
                **({"segment": it["segment"]} if "segment" in it else {}),
            }
        )

    groups = {}
    for r in results:
        groups.setdefault(r["group"], []).append(r["score"])
    summary = {g: {"mean": round(fmean(v), 3), "n": len(v)} for g, v in sorted(groups.items())}
    out = {"summary": summary, "items": results}
    text = json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False)
    if args.out:
        try:
            target.write_text(text + "\n", encoding="utf-8")
        except OSError as error:
            ap.error(str(error))
    print(json.dumps(summary, ensure_ascii=False))
    print(f"scored {len(results)} items (mode={args.mode})", file=sys.stderr)


if __name__ == "__main__":
    main()
