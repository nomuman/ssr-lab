# Changelog

## Unreleased

- Use Python 3.11 or later for scoring and validation. The lockfile now uses FastEmbed 0.10.0 on all supported Python versions.
- Compare two responses with six offline pairs. Custom input loads a pinned MiniLM model on request.
- Use average ranks for tied ratings and publish the corrected coefficients. Record the sampling procedure in place of individual review IDs.
- Separate local benchmark output from the recorded six-concept run.
- Export the distribution used to calculate each ensemble score. Validate inputs and protect the source file before loading a model.

## 0.4.0 — 2026-11-22

- Repository is now public.
- Round 9: direct-Likert control experiment (152 ratings elicited blind);
  skill documentation now carries the all-synthetic-loop caveat.
- Browser demo in docs/demo.html (GitHub Pages), introduction article draft.
- CI workflow enabled; README refreshed to 7 concepts / 152 items.

## 0.3.0 — 2026-11-22
- Installable agent skill: `skills/semantic-similarity-rating/` — SKILL.md
  workflow + standalone scorer + purchase-intent/satisfaction anchors
  (JA/EN) + worked example. Install: `npx skills add nomuman/ssr-lab`
- Round 7 validation on real human text (MARC-ja, 1,000 reviews)

## 0.2.0 — 2026-11-22
- Dataset expanded from 2 to 6 concepts across domains (diary-app features,
  protein subscription, smart humidifier, language-app premium, frozen
  bento delivery): 128 labelled responses total
- New generalized `benchmark.py` with per-concept metrics and a
  calibration-transfer test
- Repository restructured: concepts under `data/`, round 1-5 harnesses
  under `legacy/`, dataset validation tests + CI, CONTRIBUTING guide

## 0.1.0 — 2026-11-22
- Rounds 1-5: SSR replication on two diary-app feature concepts
  (48 responses), 14-method comparison, packaged `ssr_lab.py` scorer,
  linear calibration (LOO-validated), e5-large evaluation
