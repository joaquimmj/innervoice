# Handoff — state on 2026-12-09 and instructions for the next session

Read first: `CLAUDE.md` (rules), then this file, then the latest entries of `reports/journal.md` and `reports/phase3.md` §8–§8g.

## 1. Where we are (all numbers: balanced top-10 accuracy, 50 words, chance 20 %, 3 seeds, paired bootstrap 95 % CI over subjects)
- Decoder: timing-free CNN trained on sub-0 only (`phase3_emb_v1` checkpoints, Kaggle dataset `joaquimmanjijung/innervoice-xsub-emb`).
- New subjects, label-free alignment through the shared Sherlock1 audio (no word labels, decoder untouched):
  - zero-shot ≈ 24.5–24.9; instantaneous ridge map: 29.4 (5 min) / 31.1 (10 min).
  - **Time-lagged ridge map (±100 ms, λ 1), chosen on validation, two preregistered confirmations:**
    - 10 min, 10 fresh subjects: lag5 − ridge **+1.63 [+0.76, +2.47]** 8/10 (33.0 %) — `results/phase3_maps_v3`
    - 5 min, 28 subjects: **+1.34 [+0.63, +2.08]** 23/28 (30.7 %) — `results/phase3_maps_v4`
    - random-pairing control below zero-shot (22–23 %) → gain is stimulus-locked.
  - Group target (4 reference subjects denoise the sub-0 target): +0.61 [+0.03, +1.23] 11/18 — marginal (`phase3_maps_v5`, §8e).
  - Lagged map then supervised fine-tune (map trainable): **negative**, lag5ft − ridgeft −0.44 [−1.63, +0.78]; lag5 alone
    (32.7, no labels) ≥ ridge→fine-tune (32.0) (`phase3_maps_v6`, §8f).
  - **Lagged map frozen, then supervised fine-tune (10 min labels): 33.8 %**, +1.16 [+0.28, +2.08] 12/18 over lag5 alone,
    +1.78 over ridge→fine-tune; best pipeline so far (`phase3_maps_v7`, §8g, preregistered).
- MEG-XL: timing shortcut independently replicated (already published, arXiv:2611.37568, not our claim); timing-free
  MEG-XL on 8 new subjects: zero 24.6 → ridge alignment 28.5 (+3.95 [+2.09, +5.30], 2 seeds, §5).
- Paper draft: `drafts/paper/main.tex` includes the lagged-map section (`s:lag`). PDF not rebuilt since (no LaTeX in the
  container) — rebuild locally. §8e–8f not in the paper yet (minor / negative; add to "Negative results").
- Novelty: `reports/novelty_log.md`; still no published label-free lagged new-subject MEG alignment found. Items marked
  "to verify" there were read as snippets only (arXiv unreachable from the container).

## 2. Next steps, in order
1. **§8h (MEG-XL + lagged map):** seed 44 launched 2026-12-08 22:05 UTC from e623780, slowed by a np.einsum bug in the
   lagged-map fit (fixed in e533a76); check whether it finished before Kaggle's 12 h limit. Seeds 42/43 (and 44 if
   killed) must run from 287ac04 or later (≈ 4 h GPU each). Analyse: `cd scripts && python analyze_megxl_xsub.py <json...>`.
2. **§8i (MEG-XL with 35 % of sub-0 data, rule in phase3.md):** ≈ 8 h GPU per seed (estimate). Friends may run rows of
   `reports/collab_runbook.md` from their own accounts; first run alone to check the time estimate.
3. Paper: §8h/§8i when available; PDF builds in the `innervoice` environment (TeX Live in its setup script).
4. Before announcing any result: fresh novelty check (rule 1), logged in `reports/novelty_log.md`.

## 3. Practical notes
- Work on `dev`; merge to `main` per validated step. Author "Joaquim Manji-Jung" <228074480+joaquimmj@users.noreply.github.com>,
  no co-author lines. Fetch + rebase before pushing (Joaquim also pushes paper edits). Run git and Kaggle commands separately.
- Kaggle credentials: cloud environment `innervoice` (allows api.kaggle.com, www.kaggleusercontent.com for outputs);
  use the dummy key above (32 hex chars); the environment proxy injects the real one. Never print or commit secrets;
  `scripts/check_secrets.sh` before every commit.
- Kaggle API rate-limits: poll at most every 15 min, sleep between calls; a background poller stops after 2 h — use a
  scheduled check instead of restarting it.
- `tests/test_xsub.py` covers every map variant; it now takes > 15 min (run in background).
- Nothing external is ever sent; drafts go in `drafts/`. Nothing paid without Joaquim's explicit OK.
