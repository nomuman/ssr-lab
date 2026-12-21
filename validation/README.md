# Reproducing the review comparison

Round 7 compared Japanese Amazon reviews with their star ratings. Round 8 added English Amazon and Yelp reviews. These experiments measure post-purchase satisfaction. Purchase intent is a separate experiment using the [synthetic responses](../data/).

## Inputs

The table links to pinned versions of the test splits. Check the terms at each source before downloading. Save the files locally under `validation/` with the names below. No external reviews are required for the unit tests.

| Source | Test split | Local file |
| --- | --- | --- |
| [MARC Japanese](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_ja) | [JSONL](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_ja/resolve/77676678b2e9e03265aae02823ba2f77b531d11a/test.jsonl) | `marc_ja_test.jsonl` |
| [MARC English](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en) | [JSONL](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_en/resolve/ec73b665e4be0f567b69d39425355401cfe0d29b/test.jsonl) | `marc_en_test.jsonl` |
| [Yelp Review Full](https://huggingface.co/datasets/Yelp/yelp_review_full) | [Parquet](https://huggingface.co/datasets/Yelp/yelp_review_full/resolve/c1f9ee939b7d05667af864ee1cb066393154bf85/yelp_review_full/test-00000-of-00001.parquet) | `yelp_test.parquet` |

The Yelp file has 50,000 rows with `label` and `text` columns. From the repository root, verify the file used for round 8.

```sh
printf '%s  %s\n' bf06d5969bff93ecd4a6d4b330643761ce108b42e9b8a894cf82c9df02a08540 validation/yelp_test.parquet | shasum -a 256 -c -
```

## Run the experiments

Use Python 3.10 or newer and uv. The first run downloads the embedding models. Run from the repository root. The scripts write `validation/marc_ja_results.local.json` and `validation/round8_results.local.json`. Each run replaces the corresponding local output after computation finishes. The tracked snapshots stay unchanged.

```sh
uv run --locked --extra validation python -m validation.validate_marc_ja
uv run --locked --extra validation python -m validation.round8
```

Rounds 7 and 8 use Python’s `random.Random(42)`, sampling 200 rows without replacement per class in label order from 0 to 4. The pinned Japanese split reproduces the same 1,000 rows in the same order in both runs. [The summary](marc_ja_results.json) only stores aggregates and sampling parameters. Compare [round8_results.json](round8_results.json) with your results. Keep the review files local when sharing metrics.
