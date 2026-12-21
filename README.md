# ssr-lab

[![CI](https://github.com/nomuman/ssr-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/nomuman/ssr-lab/actions/workflows/ci.yml) · [日本語](README.ja.md)

“¥980 a month is too expensive, so I’ll pass.” In the [browser experiment](https://nomuman.github.io/ssr-lab/demo.html#price), the Japanese sentence scores **4.23 out of 5** on a purchase-intent scale. You can inspect the 30 reference sentences to see where the score comes from.

This repository tests one way to turn free text into five weighted ratings. It includes Japanese responses, scoring code, and experiments with the wording, model and price. The scores measure how closely an answer resembles a set of statements. We did not observe purchases.

[Example and calculation](docs/introduction-article.md) · [Experiment log](REPORT.md) · [Review data and commands](validation/README.md)

## Try it

Open [docs/demo.html](docs/demo.html) in a browser from a local checkout. Six pairs of example answers work offline. Choose **自由入力** to start with blank fields. You can enter one or two answers of up to 120 characters each. If you paste a longer answer, the editor keeps the full text and shows how many characters to cut. Loading the model for custom text is optional and fetches about 163 MB from jsDelivr and Hugging Face. The page computes embeddings in a browser worker. Only the numeric results go to the clipboard when you copy.

After switching to an example, choose **入力に戻る** to recover your answers, scores, exponent and selected reference group. Editing an answer, clearing both fields or leaving the page discards the temporary copy.

The demo uses quantized multilingual MiniLM. The Python experiments below use multilingual MPNet. Their scores can differ even for identical text.

## Run the Python experiments

Use Python 3.11 or later and uv. The first scoring run downloads about 1.1 GB of model files.

If your checkout uses Python 3.10, run `uv sync --locked --python 3.11` from the repository root. This replaces the project's virtual environment. Your data and the browser demo are unchanged.

```sh
uv run --locked python ssr_lab.py score data/protein-subscription.json
uv run --locked python ssr_lab.py evaluate
uv run --locked python benchmark.py --round6
```

The last command writes `benchmark.local.json` for the original six concepts. Omit `--round6` to include all seven. Each run replaces the local report and leaves [the published 128-item results](benchmark_results.json) intact.

The following checks run without downloading a model. The browser tests use Node.js 20 or newer.

```sh
python -m unittest discover -s tests
node --test tests/demo.test.cjs
```

To check the editor in Chromium and WebKit, run

```sh
npm install --prefix .local --no-save playwright@1.65.2
.local/node_modules/.bin/playwright install --only-shell chromium webkit
NODE_PATH="$PWD/.local/node_modules" node tests/check_demo.cjs
```

For agent use, see the [standalone scorer and input format](skills/semantic-similarity-rating/SKILL.md). Install it with `npx skills add nomuman/ssr-lab` or copy the [skill directory](skills/semantic-similarity-rating/) into a compatible agent. The scorer runs locally. Check how your agent handles text before sharing responses with it.

## Scoring

The experiments adapt [Semantic Similarity Rating by Maier et al.](https://arxiv.org/abs/2510.08338). We used a language model to generate an answer in character for each offer and price. A language model also assigned the reference labels using the [rubric](CONTRIBUTING.md).

1. Embed the answer and the [six statements per level](anchors_v2.json).
2. At each level, take the mean cosine similarity, floor it at 0.01 and raise it to a power T (default 10).
3. Normalize the five weights to sum to 1. Multiply each weight by its level and add the products.

A higher T puts more weight on the closest levels. For the opening example, the strongest match is level 4 even though the answer declines the offer.

## Data and results

The [seven concepts](data/) contain 152 synthetic responses. Each of the 10–12 personas per concept answers at two prices. Each answer has a reference label from 1 to 5 and a one-sentence summary of the decision.

| Concept | Domain | Prices (JPY) | Items |
|---|---|---|---|
| `techo-ai-letter` | Diary app feature: AI monthly recap letter | 300 / 800 per month | 24 |
| `techo-handwriting` | Diary app feature: handwriting input | 300 / 800 per month | 24 |
| `protein-subscription` | Protein delivery subscription | 3,500 / 5,800 per month | 20 |
| `smart-humidifier` | Smart humidifier (one-time) | 12,800 / 19,800 | 20 |
| `language-app-premium` | Language-learning app premium plan | 980 / 1,980 per month | 20 |
| `frozen-bento-subscription` | Frozen bento delivery | 6,980 / 9,980 per month | 20 |
| `kids-phone-ai-qa` | Kids phone option: child asks AI questions by voice | 500 / 980 per month | 24 |

### Round 6 · 128 responses

The first six concepts include 64 pairs of prices. An inversion means the more expensive offer scored higher for the same persona. MAE is the mean absolute difference from the reference label. Spearman correlation uses average ranks for ties.

| Input | MAE | Spearman | Inversions |
| --- | ---: | ---: | ---: |
| Intent summary | 0.593 | 0.732 | 13/64 |
| Average of three methods | 0.646 | 0.730 | 9/64 |
| Full answer | 0.717 | 0.604 | 13/64 |

The summary had the smallest error. Averaging the full answer, summary and sentence-weighted score gave fewer price inversions. Fitting a linear correction to the two diary concepts increased the full-answer error on the other four from 0.724 to 0.774.

### Round 9 · 152 responses

For [the direct-rating comparison](validation/direct_vs_ssr_results.json), a language model saw the persona and the offer at a given price, with no access to the written answers or labels. The direct rating had an MAE of 0.454, compared with 0.672 for the three-method average and 0.741 for full answers. All reference labels in this comparison came from a model.

### Post-purchase reviews

We also compared the scores with actual star ratings. Each sample contains 200 reviews per star, selected from the test split. This evaluates satisfaction after a purchase.

| Test split | MAE | Spearman | KS similarity |
| --- | ---: | ---: | ---: |
| MARC-ja | 0.797 | 0.708 | 0.856 |
| MARC-en | 0.760 | 0.736 | 0.874 |
| Yelp | 0.793 | 0.729 | 0.847 |

In [the Japanese experiment](validation/marc_ja_results.json), replacing sentences with single-word anchors raised MAE from 0.797 to 1.024. Separate sentence scoring also increased MAE on all three samples. See [round 8](validation/round8_results.json) for the other variants. Download the reviews from the [original test splits](validation/README.md) to rerun the experiment.

## Contributing

[How to add a concept](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [MIT license](LICENSE)
