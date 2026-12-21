# Contributing a price comparison

Each concept has three files. Use the same slug for each one. The [protein subscription](data/protein-subscription.json) is a complete example.

| File | Contents |
| --- | --- |
| `data/<slug>.json` | A concept, two prices in ascending order, personas, and one answer per persona and price |
| `data/<slug>.gold.json` | A reference rating for each answer, keyed by `<persona_id>@<price>` |
| `data/<slug>.extracts.json` | A one-sentence statement of intent under the same key |

Use synthetic personas with distinct IDs. The original concepts each have 10–12 personas. Keep the offer the same at both prices. Preserve conditions such as “only if the trial is free” in the answer and in its summary. Omit personal details and external review text.

## Assign a reference rating

Read the actual wording in each answer. A persona's profile is insufficient to assign a rating. Describe the labelling process in the pull request. The existing reference ratings were assigned by a language model.

| Rating | Meaning |
| --- | --- |
| 1 | Rules out the offer |
| 2 | Probably declines |
| 3 | Unsure, wants to try first, or depends on conditions |
| 4 | Probably accepts |
| 5 | Will buy or subscribe immediately |

## Verify the change

Run from the repository root with Python 3.11+ and Node.js 20+.

```sh
python -m unittest discover -s tests
node --test tests/demo.test.cjs
```

For the scoring comparison, run `uv run --locked python benchmark.py`. The output in `benchmark.local.json` includes per-concept scores, price inversions and a calibration transfer check. Keep the six-concept snapshot for round 6. The `--round6` flag limits the run to those concepts.

Include the cohort, model, anchors and metric definitions when reporting results. If a high score conflicts with a refusal, include the wording of the synthetic example. Any run with external reviews must keep those files local. See the [validation steps](validation/README.md).
