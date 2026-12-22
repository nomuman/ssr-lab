---
name: semantic-similarity-rating
description: Compare the wording of free-text survey responses with written anchors for five levels of purchase intent or satisfaction. Use for concept and price comparisons or for checking how review text relates to star ratings.
---

# Semantic Similarity Rating

Use this when the input is text and you want to inspect which scale points it resembles. A polite refusal can score above 4 out of 5. Keep the original answers available during interpretation.

## Choose a scale

For a proposed purchase, specify the product, price and currency. Use `purchase_ja` or `purchase_en`. For post-purchase reviews, use `satisfaction_ja` or `satisfaction_en`. Each scale has five ordered levels.

For a synthetic price comparison, give each persona the same offer at both prices. Ask for a free-text reaction in each case. Label generated answers and keep them separate from observed responses. For real answers, remove identifying details before sharing text with an agent. Use anonymous IDs and groups in exports.

## Prepare the input

Use a JSON list of responses, or the lab format shown in [the example](assets/example_responses.json).

```json
[
  {"id": "p1-low", "group": "300", "text": "月300円なら試してみます。", "extract": "試すつもりです。"},
  {"id": "p1-high", "group": "980", "text": "月980円なら契約は見送ります。", "extract": "契約しません。"}
]
```

Give each response a unique ID. For a lab dataset, the combination of persona and price identifies a response. An optional `extract` states the decision in a sentence. Keep conditions such as a free trial or a lower price.

## Run the scorer

Run the included example from this skill directory with uv and Python 3.11 or later. Install a C compiler and Python, JPEG and zlib headers to build Pillow. The first run retrieves the Python dependencies and the multilingual MPNet model. The scorer computes embeddings locally. The agent you use to prepare the input may have its own data handling settings.

```sh
uv run --no-project --python '>=3.11' --with-requirements requirements.txt \
  --config-settings-package pillow:jpeg2000=disable \
  python scripts/ssr_score.py assets/example_responses.json \
  --anchors purchase_ja --mode ensemble --out scores.local.json
```

Keep real responses and results outside a public checkout. In this repository, Git ignores files ending in `.local.json`. Use a separate path for `--out`. The command prints the group summaries. The output file also contains the IDs, groups, segment labels if present, scores, distribution weights (`pmf`) and actual mode for each response.

- `whole` scores each full answer. Start here for review text.
- `extract` scores the short intent statement.
- `ensemble` averages three distributions. It uses the full answer, the extract, and a sentence average weighted by each sentence’s largest weight. The exported score is the mean of that combined distribution.
- For a missing or empty extract, the scorer uses the full answer and marks the row `whole (no extract)`.

A custom `--anchors` file needs five keys, `"1"` through `"5"`, each containing a nonempty list of sentences. For each level, average the cosine similarities, apply a floor of 0.01 and raise the result to a positive exponent (`--temperature`, default 10). Divide each weight by their sum.

## Explain the result

Report the number of answers, mode, scale, average and distribution per group. Identify missing extracts, price reversals and examples where the score conflicts with the wording. A high weight measures similarity to a set of sentences. It does not estimate how many people will buy.

In the [six-concept benchmark](https://github.com/nomuman/ssr-lab/blob/master/benchmark_results.json), extracts had the smallest mean absolute error against model-assigned labels (0.593), while the ensemble produced the fewest price inversions (9 of 64). In a [separate 152-item comparison](https://github.com/nomuman/ssr-lab/blob/master/validation/direct_vs_ssr_results.json), direct ratings were closer to those synthetic reference labels. Neither exercise measured actual purchases.

For method choices and limitations, see the [experiment log](https://github.com/nomuman/ssr-lab/blob/master/REPORT.md) and the [original paper](https://arxiv.org/abs/2510.08338).
