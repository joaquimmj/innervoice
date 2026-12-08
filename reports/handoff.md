# Handoff — state on 2026-12-08 and instructions for the next session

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
- MEG-XL: timing shortcut independently replicated (already published, arXiv:2611.37568, not our claim); timing-free
  MEG-XL on 8 new subjects: zero 24.6 → ridge alignment 28.5 (+3.95 [+2.09, +5.30], 2 seeds, §5).
- Paper draft: `drafts/paper/main.tex` includes the lagged-map section (`s:lag`). PDF not rebuilt since (no LaTeX in the
  container) — rebuild locally. §8e–8f not in the paper yet (minor / negative; add to "Negative results").
- Novelty: `reports/novelty_log.md`; still no published label-free lagged new-subject MEG alignment found. Items marked
  "to verify" there were read as snippets only (arXiv unreachable from the container).

## 2. Next steps, in order
1. **§8g (coded, committed, not run):** fine-tune with the lagged map frozen (`MAP_SET = 6`, variants `lag5ftfrz`,
   `ridgeftfrz`). Rule already written in `reports/phase3.md` §8g. Run the smoke test first (≈ 15–20 min, run it in the
   background), then launch on Kaggle CPU:
   ```bash
   export KAGGLE_USERNAME=joaquimmanjijung KAGGLE_KEY=$(printf '0123456789abcdef%.0s' 1 2)  # dummy; the proxy injects the real key
   for s in 0 1 2; do python3 scripts/kaggle_run.py kaggle/xsub --slug innervoice-frz-s$s --cpu --add-source joaquimmanjijung/innervoice-xsub-emb --set "FROM_MODELS = '/kaggle/input/innervoice-xsub-emb'" --set 'STUDY = "maps"' --set "MAP_SET = 6" --set "TEST_SUBJECTS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]" --set "RUNS = [($s, 'multi0')]" --no-wait 2>&1 | tail -1; sleep 20; done
   ```
   Runs take ≈ 5–8 h each on CPU. Fetch with `kaggle kernels output joaquimmanjijung/innervoice-frz-s$s -p results/raw/frz-s$s`,
   merge the 3 `xsub_result.json` (concatenate `runs`) into `results/phase3_maps_v7/metrics.json` + `git_commit.txt`,
   analyse with `summarise` from `scripts/analyze_calibration.py` (per-subject mean over the 3 seeds, then paired
   differences). Primary: `lag5ftfrz_l1 − lag5_l1` @50.
2. **GPU (weekly quota reset on Mondays; keep 5 h reserve, ≤ 6 h in a row):** lagged map inside MEG-XL
   (`kaggle/megxl_shortcut/megxl_shortcut.py`, the ridge map at line ~243 is instantaneous, `CAL_MIN, LAM = 10, 0.1`):
   port `lagged`/`rich_map` from `kaggle/xsub/xsub.py` (L = 5, λ 1), add the random-pairing control, write the rule in
   `phase3.md` before launching, then seed 44 for all MEG-XL runs. Previous launch (≈ 4.2 h GPU per run):
   ```bash
   python3 scripts/kaggle_run.py kaggle/megxl_shortcut --slug innervoice-megxl-xsub-s44 --set SIGNAL='"real"' --set ORDER='"shuffled"' --set SEED=44 --set TRAIN_PCT=0.15 --set EPOCHS=2 --set 'TASKS=["Sherlock2","Sherlock3","Sherlock4","Sherlock5","Sherlock6","Sherlock7"]' --set 'XSUB_SUBJECTS=[5,6,7,8,9,10,11,12]' --no-wait
   ```
3. Paper: add §8e (marginal) and §8f/§8g (negative or not) to "Negative results"; rebuild the PDF.
4. Before announcing any result: fresh novelty check (rule 1), logged in `reports/novelty_log.md`.

## 3. Practical notes
- Work on `dev`; merge to `main` per validated step. Author "Joaquim Manji-Jung" <228074480+joaquimmj@users.noreply.github.com>,
  no co-author lines. Fetch + rebase before pushing (Joaquim also pushes paper edits). Run git and Kaggle commands separately.
- Kaggle credentials: the dummy key above (32 hex chars); the environment proxy injects the real one. Never print or commit secrets;
  `scripts/check_secrets.sh` before every commit.
- Kaggle API rate-limits: poll at most every 15 min, sleep between calls; a background poller stops after 2 h — use a
  scheduled check instead of restarting it.
- `tests/test_xsub.py` covers every map variant; it now takes > 15 min (run in background).
- Nothing external is ever sent; drafts go in `drafts/`. Nothing paid without Joaquim's explicit OK.
