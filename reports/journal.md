# Journal

## 2026-11-18
- Done: repo scaffold; secret scanner + pre-commit hook; `kaggle_run.py` + hello-GPU job (untested on Kaggle);
  novelty check (abstract level); measured MEG-XL encoder activation memory on CPU.
- Results: 80 GB = activations of 191k tokens/sample (57 GiB fp32 at 150 s); est. 7 GiB with 16-bit + checkpointing.
- Problems: no Kaggle/HF secrets; huggingface.co, kaggle.com, zenodo.org, openneuro.org blocked; GitHub repo not yet
  created/attached, so this was committed locally only.
- Kaggle GPU hours used: 0.
- Next: run hello-GPU, LibriBrain inventory, check Zenodo 23895809, then Phase 1 memory probe on T4.

## 2026-11-18 (later) — repo `joaquimmj/innervoice`, session moved to env `nervegear`
- Kaggle works (account joaquimmanjijung; 2×T4 14.6 GiB). Credentials injected by the session proxy; Kaggle Secrets
  unavailable to API-pushed kernels and not needed (all inputs public).
- LibriBrain2 inventory: 32 new subjects all on Sherlock1, 16.2 GiB h5 total; sub-13…32 partly embargoed until after the competition.
- Maryland listened/imagined MEG is public (Zenodo 23895809, CC-BY-4.0, 18 subj) → Voie B unblocked (small vocab).
- MEG-XL fine-tuning head (`CrissCrossWordEmbeddingExtractor`): 323 M params (306×512 → 2048 linear), vs 21 M encoder.
- Phase 1 memory probe launched on Kaggle T4 (`kaggle/memory_probe`).
- Phase 1 memory: 150 s full fine-tune fits on 2×T4 (8.8 + 6.0 GiB, 5.7 s/step); single T4 up to 120 s. See `reports/phase1.md`.
- First probe run failed (v2 ckpt has extra hparam `debug_nan_checks`); fixed with our own loader. Kaggle GPU used: ~0.3 h (3 short jobs).
- Next: accuracy reproduction on LibriBrain (needs a data subset: sub-0 h5 is 55 GiB, /kaggle/working has 19.5 GiB).

## 2026-11-18 (night) — pivot of the base model, data prepared
- Decision (delegated by Joaquim): do not spend >= 40 GPU-h reproducing MEG-XL's single-subject number. Evidence:
  on unseen subjects MEG-XL scores 0.43 (PNPL Broad reference) while a 5 M-param CNN + sentence transformer trained
  on sub-0 only scores 0.66 zero-shot (rohit-ravi2/libribrain-2026, MIT). Base model for Voie A = that family;
  MEG-XL stays a baseline. Phase 1 memory result stands on its own.
- Data prep on Kaggle CPU (no GPU quota): sub-0 91/91 recordings, 53.8 h, 11.05 GiB cache; sub-1…12 24/24 recordings,
  9.7 h (~48 min each), 2.0 GiB. Sub-13…32 live in `serialised_competition` (first halves): not prepared yet.
- `kaggle/xsub/xsub.py`: train sub-0 (Sherlock2–7), zero-shot test on sub-5…12 (val sub-1…4), retrieval over
  50/250/1000 words + unseen word types, permuted-label control. Launched.

## 2026-11-19 — cross-subject results and a timing confound
- Zero-shot on 8 unseen subjects: MEG sentence-context model 61 % (50 words), but the 7 s-shift control keeps 55 %.
- Timing-only model (no MEG) reaches 75.8 % / 43.6 % (50 / 250 words): transcript rhythm alone beats the MEG models.
- Honest brain-only (one word at a time): 26.8 % / 6.2 % (chance 20 / 4), controls at chance. See `reports/phase2.md`.
- Kaggle GPU used so far: ~3 h (probes 0.3, xsub runs 0.3 + 1.1 + 1.1). Container restarted 3 times; Kaggle jobs unaffected.
- Next: novelty check of the timing finding; gap-only timing ablation; test the confound on MEG-XL's own pipeline.
- Novelty check: the timing confound was published by Oxford on 2026-09-30 (arXiv 2609.40359, SimpleB2T). STOP on that
  claim (rule 1). What is left open, to our knowledge: timing-free decoding on never-seen subjects with <= 10 min of
  calibration (our single-word baseline: 26.8 % @50 zero-shot vs 38-44 % in-subject), and imagined speech (Maryland data).

## 2026-11-19 06:45 UTC — autonomous night plan (Joaquim asleep, asked to keep running)
Running on Kaggle: `innervoice-xsub` v4 (calibration study: bn / input / full at 1, 5, 10 min; + multi-subject
training; 3 seeds; ~2.5 h GPU) and `innervoice-xsub-agg` v1 (zero-shot + repeated-observation aggregation, 3 seeds; ~45 min).
Queue, in order, each step only after the previous results are read and saved under `results/`:
1. Save both results, write `reports/phase3.md` (calibration gains with SD over subjects, aggregation curves).
2. If any calibration method gives a positive gain on test subjects: rerun it with aggregation metrics.
   If none does: test output-side calibration (per-subject centring / ridge map on embeddings) from saved embeddings.
3. Prepare sub-13…32 (`serialised_competition`) with the prep job (CPU) and re-evaluate zero-shot on 28 test subjects.
4. Novelty check before any claim (include searches for critiques/controls). Never announce, only report.
Limits: <= 6 h GPU in a row without a report entry; keep 5 h weekly reserve; nothing paid; nothing sent outside.
Kaggle credentials come from the session proxy: export KAGGLE_USERNAME=joaquimmanjijung and any dummy KAGGLE_KEY.

## 2026-11-19 07:15 UTC — repeated observations on unseen subjects: negative so far
`results/phase3_agg_v1` (3 seeds, timing-free single-word model, retrieval over 250 words, balanced top-1, chance 0.4 %):
- unseen subjects, 1 observation: 0.7–0.8 % (noise control 0.3–0.5 %); 10 observations: 1.5 / 0.0 / 0.5 % by seed → no reliable gain.
- in-subject (held-out sub-0 recordings): 1.5–2.5 % with 1 observation, 1.2–4.7 % with 10 → also unstable.
- BatchNorm recalibration on 10 min: −0.06 / +0.71 / +0.69 points at 50 words (top-10). Negligible.
Reading: with one training subject and a 3.6 M model, the timing-free signal on a new subject is too weak for
aggregation to help. Next lever tested: number of training subjects (v4 `single_multi`, then a scaling run once
sub-13…32 are prepared).

## 2026-11-19 09:30 UTC — calibration works modestly, scaling and aggregation do not
- 10 min supervised calibration (fine-tune all weights, 100 steps): +4.4 points at 50 words [CI +2.6, +5.9], 7/8 subjects;
  +1.5 at 250 words, 8/8. 1 min hurts. BatchNorm-only: nothing. See `reports/phase3.md`.
- More training subjects: no reliable gain on disjoint text; the A+B improvement was stimulus sharing (caught before reporting).
- Launched v6: calibration curve 5/10/20 min, steps 30/100/300, shuffled-label control, aggregation on calibrated models.
- Kaggle GPU used so far: ~9.5 h (v4 2.5 h, scale 1.9 h, agg 0.5 h, earlier ~4.6 h).

## 2026-11-19 11:05 UTC — functional alignment launched
- Novelty check of the calibration result logged (PARTIALLY published; see novelty_log).
- v6 (calibration curve 5/10/20 min + shuffled-label control) still running on `innervoice-xsub` since 09:08.
- New idea, launched as `innervoice-xsub-align` (commit 89b72fe): label-free functional alignment. Every subject heard
  the same book as sub-0 (Sherlock1), so a 306x306 ridge map new-subject MEG → sub-0 MEG is fitted on the first K
  minutes of the shared audio and the sub-0 decoder is applied to the mapped signal. Compared in the same run with
  supervised fine-tuning, align + fine-tune, and the shuffled-label control. Sub-0's Sherlock1 MEG is never trained on.
- To do when both finish: save under results/phase3_calibration_v2 and results/phase3_alignment_v1, paired gains
  with bootstrap CIs, update phase3.md; novelty check of functional alignment for MEG word decoding before any claim.

## 2026-11-19 11:20 UTC — calibration curve
- 5 / 10 / 20 min: +2.0 / +4.45 / +5.4 points at 50 words (8/8 subjects at 10 and 20 min); diminishing returns.
- Shuffled-label control falls to chance (20.5 %): the gain needs the true pairing. v1 result replicated.
- Kaggle GPU used so far: ~11.6 h. Alignment run still in progress.

## 2026-11-19 12:40 UTC — alignment matches supervised calibration
- Label-free alignment to sub-0 on shared audio: +3.6 / +4.3 / +5.9 points (5/10/20 min); align+fine-tune 20 min +7.0 → 33.3 %.
- Launched v8 controls (`innervoice-xsub-align`, version 2): random pairing (alignshuf) and covariance-only (coral).
- Kaggle GPU used so far: ~13.3 h.

## 2026-11-19 13:00 UTC — alignment follow-ups
- Novelty: ridge alignment to a reference subject is published for fMRI (Ferrante 2023/24) and was a public null on
  LibriBrain (rohit-ravi2 P1b, weaker decoder). See novelty_log.
- Running: `innervoice-xsub-align` v2 (controls: random pairing, covariance-only) and `innervoice-xsub-weak`
  (600-step decoder, 10 min: ridge vs random pairing vs Procrustes vs supervised) to test whether decoder strength
  explains the public null. Commit 04897c5 + override fix.

## 2026-11-19 13:40 UTC — alignment controls pass
- Random pairing: −4.2 / −3.7 / −2.1 vs zero-shot; covariance-only: ~0. Alignment beats both, 8/8 subjects at every K.
- The gain needs stimulus-locked correspondence between brains. Still running: weak-decoder replication of the public null + Procrustes.
- Kaggle GPU used so far: ~14.3 h.

## 2026-11-19 14:00 UTC — weak decoder: alignment still works; Procrustes does not
- Weak decoder: ridge alignment +4.5 at 50 words (8/8), so decoder strength does not explain the public null.
- Procrustes +0.1 (n.s.). Next to test for the null: identity-shrinkage penalty as in rohit-ravi2 P1b.

## 2026-11-19 14:45 UTC — identity shrinkage
- ‖W − I‖² penalty: works when weak (+3.6), vanishes when strong (λ ≥ 1). Plausible but unverified cause of the public null.
- Kaggle GPU used so far: ~16 h. 28-subject run still in progress.

## 2026-11-19 15:20 UTC — alignment replicates on 28 subjects
- 5 min: alignment +4.4 (24/28) vs supervised +2.7; alignment − supervised +1.7 [+0.5, +2.9]. 10 min: +6.5 vs +6.3.
- Running: more-data run (sub-0 ~78 h) with seed ensemble. Kaggle GPU used so far: ~18 h.

## 2026-11-19 16:05 UTC — two improvement runs in flight
- `innervoice-xsub-data` (commit 40b5dfc): sub-0 decoder trained on ~78 h (adds LibriBrain2 Sherlock8/9, TIMIT,
  MOCHA-TIMIT, TheMoth, 32.8 h prepared on CPU) + 3-seed ensemble, 8 test subjects, K = 5/10/20.
- `innervoice-xsub-emb` (commit 2360161): label-free embedding-level alignment (input map initialised by ridge, then
  trained so the decoder's embeddings of the new subject match the frozen decoder's embeddings of sub-0 at the same
  moments of the shared audio). If positive, add a random-pairing control before reporting.
- Paper draft started in drafts/paper/main.tex.

## 2026-11-19 16:30 UTC — more data: small gain; ensemble bug fixed
- ~78 h sub-0: zero-shot 28.5 % (+2), align 20 min 33.2 % (+0.9); retrieval set not identical to earlier runs.
- Ensemble: no zero-shot gain; aligned ensemble numbers invalid (missing BatchNorm re-estimation) — fixed in code.
- Kaggle GPU used so far: ~19.5 h (estimate). Embedding-alignment run still in progress.

## 2026-11-19 17:45 UTC — embedding-level map refinement: negative
- Refining the ridge map toward sub-0's decoder embeddings does not help (+0.45 n.s. at best, −1.7 at 20 min with
  larger steps). Ridge on raw sensors stays the method. Saved in results/phase3_emb_v1.

## 2026-11-19 23:00 UTC — MEG-XL uses the timing shortcut (pilot)
- In MEG-XL's own code, a no-brain synthetic signal read at the true word windows: 55.7 % top-10 @50; real MEG 54.9 %.
- Next (after quota reset): shuffled non-overlapping control, 3 seeds, more data; then timing-free MEG-XL on new
  subjects vs our alignment. Runs cost ~4.2 h each (GPU-bound: the logged step time excluded backward). GPU this week: ~30.5 h (estimate).

## 2026-11-30 — controls launched after the weekly quota reset
- Correction: the 4 h runs are GPU-bound, not data-bound (logged step time excluded the backward pass).
- Running: synth-shuffled and real-shuffled (seed 42, same setting as the pilot). Next: seed 43 for synth/real adjacent.

## 2026-11-30 05:05 UTC — shuffled controls confirm the MEG-XL shortcut
- Synthetic, shuffled: 20.0 % (chance). Real MEG, shuffled (timing-free MEG-XL, sub-0): 30.4 % vs 54.9 % adjacent.
- Next: cross-subject timing-free MEG-XL ± alignment (smoke, then full), seed 43 synthetic adjacent.

## 2026-11-30 10:10 UTC — seed 43 replicates the synthetic shortcut: 58.7 % @50 (seed 42: 55.7 %)

## 2026-11-30 10:55 UTC — timing-free MEG-XL on new subjects
- Zero-shot 24.0 %, + our label-free alignment 28.5 % (+4.46, 7/8), random pairing 23.3 %. Our CNN: 26.4 / 30.7.
- Next: seeds 43/44, MEG-XL with more sub-0 data, then MEG-XL + alignment + 10-min fine-tune.

## 2026-11-30 18:50 UTC — seed 43 replicates both MEG-XL results
- Shortcut: real MEG adjacent 55.3 % @50 vs synthetic 58.7 % (seed 42: 54.9 vs 55.7).
- New subjects (2 seeds): zero 24.6, align 28.5 (+3.95 [+2.09, +5.30] 7/8), random pairing 23.4; our CNN 26.4 / 30.7.
- GPU this week ~24.5 h: no more launches until the weekly reset. Next: seed 44 for all MEG-XL runs, fresh novelty check.

## 2026-11-30 19:10 UTC — novelty refresh: MEG-XL shortcut already published
- arXiv:2611.37568 (27 Nov) shows MEG-XL on Gaussian noise ≈ brain. Our §4 is now an independent replication, not a claim.
- Our remaining contribution: label-free 10-min alignment for new subjects, timing-free, transfers to MEG-XL. Still unpublished as far as found.

## 2026-11-30 23:10 UTC — round-trip study (CPU, 3 seeds): negative
- Training through round-trip map noise does not help (−0.57 vs plain fine-tune). Diagnostic: round trip costs sub-0
  5.5 of 44.3 points, so the linear ridge map is the bottleneck. Next: time-lagged / group-space maps (CPU).

## 2026-12-01 — richer maps (CPU, 3 seeds): time-lagged ridge helps
- Chosen on validation: ±100 ms lagged ridge. Test: 32.3 vs 30.7 at 50 words (+1.56 [+0.37, +2.65] 6/8), +1.12 at 250.
- Pending control (random pairing with the same lagged map) and wider lags: v2 on CPU.
- 3-seed control: lagged map with random pairing 23.0 (< zero-shot 26.4) → gain is stimulus-locked. Selected lag5 λ 1
  stays (validation); ±200 ms better on test (33.6) but not selected.

## 2026-12-01 13:20 UTC — preregistered confirmation on 10 fresh subjects: confirmed
- lag5 − ridge +1.63 [+0.76, +2.47] 8/10 at 50 words, +0.99 [+0.70, +1.24] 10/10 at 250; random pairing 23.3 (zero 23.1).

## 2026-12-01 19:30 UTC — preregistered 5-min test on 28 subjects: confirmed
- lag5 − ridge +1.34 [+0.63, +2.08] 23/28 at 50 words, +0.61 [+0.31, +0.90] 21/28 at 250; zero 24.9 → lag5 30.7; random pairing 22.2.

## 2026-12-02 03:30 UTC — group target (§8e): marginal
- Selected on validation (lag5grp, +0.60, 4/4). Test 18 subjects, 10 min: +0.61 [+0.03, +1.23] 11/18 at 50 words,
  +0.10 [−0.12, +0.34] at 250. Rule met but effect small; lagged map stays the main result.

## 2026-12-02 21:30 UTC — lagged map then fine-tune (§8f): negative
- lag5ft − ridgeft −0.44 [−1.63, +0.78] 7/18; lag5ft − lag5 −1.06. Best remains lag5 alone (32.7, no labels).

## 2026-12-08 — handoff
- State and next steps written to `reports/handoff.md`. §8g (frozen-map fine-tune) coded and committed, not run.

## 2026-12-08 22:30 UTC — paper updated; MEG-XL lagged map launched
- Paper: §8e (group target, marginal) and §8f (lagged map then fine-tune, negative) added to "Negative results"; PDF rebuilt.
- §8h rule written (lagged map inside timing-free MEG-XL). Launched `innervoice-megxl-xsub-s44` (GPU, ≈ 4.2 h, commit e623780);
  seeds 42 and 43 to re-run one at a time after it.
- Kaggle now reached through the `innervoice` cloud environment (key injected by the proxy, never in the repo).
- §8g smoke test passed (7 tests, 20 min). Launched `innervoice-frz-s0/s1/s2` (Kaggle CPU, ≈ 5–8 h each, commit 0646d83).

## 2026-12-09 09:45 UTC — §8g supported; MEG-XL run slowed by my lagged-map code
- §8g (frozen lagged map, then 100-step fine-tune, 18 subjects, 10 min, 3 seeds): 33.8 % @50, +1.16 [+0.28, +2.08] 12/18
  over the lagged map alone; +1.78 over ridge→fine-tune (32.0). Best pipeline so far. Saved results/phase3_maps_v7.
- `innervoice-megxl-xsub-s44` still RUNNING at 11.5 h (vs 3.7 h for §5): the lagged-map covariances used np.einsum
  (no BLAS), ~42 s per 64-window batch at 3 366 features → hours per run. Fixed with matrix products (≈ 26 s per subject,
  identical maps; commit e533a76). The run exceeded the 6 h-in-a-row rule because of this bug; it will be cut at 12 h
  if it does not finish. Seeds 42/43 and the §8i runs must use the fixed code.
- Outputs now fetched through www.kaggleusercontent.com (added to the environment).

## 2026-12-09 10:30 UTC — MEG-XL seed 44 cut at Kaggle's 12 h limit
- Training finished normally (epochs at 0.1 h and 2.1 h, cross-subject eval started ≈ 4 h); each subject then took
  ≈ 1.4 h in the slow lagged-map fit (np.einsum bug, fixed in e533a76). Cut after 5 of 8 subjects (11.8 h GPU).
- Partial per-subject results kept in results/raw (not committed, not used for §8h: the preregistered test needs all
  8 subjects and 3 seeds). Seed 44 has to be re-run from 287ac04 or later (≈ 4.2 h GPU), after Joaquim's OK.
- Relaunched seed 44 (kernel version 2) from d3a8429 with the fixed code, Joaquim OK 2026-12-09.

## 2026-12-09 23:30 UTC — MEG-XL seed 44 (§8h) done: lagged map no better than ridge inside MEG-XL (1 seed)
- Kernel waited ≈ 3.6 h in Kaggle's queue, then ran 6.9 h GPU (training 3.55 h; 8 subjects × 5 arms ≈ 3.4 h: each arm
  decodes ses-12 with MEG-XL, ≈ 4.7 min per arm and subject; map fits ≈ 45 s). Not a bug: the estimate omitted the new arms.
  Exceeded the 6 h rule, with Joaquim's OK to let it finish.
- @50: zero 24.3, align 27.8 (+3.53 [+2.47, +4.61] 8/8, replicates §5), lag5 27.8 (lag5 − align +0.01 [−1.96, +1.80]),
  lag5shuf 22.9. @250 lag5 − align −0.44. One seed: no conclusion until 42/43.
- Added `XSUB_ARMS` (commit 089b325). Amendments logged in phase3 §8h/§8i before the runs: seeds 42/43 decode
  align, lag5, lag5shuf (≈ 5.5 h each); §8i decodes zero, align, lag5 (≈ 9.3 h each, needs Joaquim's OK). Runbook updated.
- GPU used this week ≈ 18.7 h (11.8 + 6.9) of ≈ 30 h: one more 5.5 h run fits before the 5 h reserve.
- 23:25 UTC: launched `innervoice-megxl-xsub-s42` (GPU, ≈ 5.5 h, commit 3682002 = 089b325 code, arms align/lag5/lag5shuf),
  Joaquim OK 2026-12-09. Seed 43 waits for next week's quota. §8i not approved yet.

## 2026-12-10 05:40 UTC — MEG-XL seed 42 (§8h): lagged map still no gain inside MEG-XL
- 6.06 h GPU, no queue wait (training 3.49 h; 3 arms × 8 subjects 2.6 h, ≈ 6.4 min per arm and subject). Slightly over
  the 6 h mark; seed 43 should be budgeted at ≈ 6 h.
- Seeds 42 + 44 @50: align 28.1, lag5 28.1 (−0.04 [−1.02, +0.83] 5/8), lag5shuf 22.6; @250 lag5 − align −0.41
  [−0.66, −0.10] 1/8. The lags that helped our CNN (+1.6) do not help MEG-XL. Seed 43 completes the preregistered test.
- GPU this week ≈ 24.8 h of ≈ 30 h: at the 5 h reserve. Nothing more until the quota resets.
- Joaquim OK (2026-12-10) to launch seed 43 after the weekly quota reset; scheduled for Sat 12 Dec 01:00 UTC.

## 2026-12-12 01:01 UTC — MEG-XL seed 43 (§8h) launched
- `innervoice-megxl-xsub-s43` kernel version 2 (GPU, ≈ 6 h, commit 27569b6, same eval code as 089b325, arms
  align/lag5/lag5shuf), after the weekly quota reset; Joaquim OK 2026-12-10.

## 2026-12-12 08:40 UTC — §8h final: lagged map does not help MEG-XL (negative)
- Seed 43: 6.53 h GPU (training 3.93 h, eval 2.6 h), no queue wait. 3 seeds @50: align 28.4, lag5 28.4,
  lag5 − align −0.02 [−0.85, +0.84] 3/8 → primary not supported. lag5 − lag5shuf +5.72 [+4.11, +7.00] 8/8;
  @250 −0.20 [−0.40, +0.02]. Instantaneous map replicates on MEG-XL (seed 44 +3.53, 8/8).
- Paper: §8h added to Negative results; MEG-XL section notes the seed-44 replication; abstract says the lags help our
  decoder but not MEG-XL. PDF rebuilt (10 pages).
- GPU this week ≈ 6.5 h of ≈ 30 h. Next: §8i needs Joaquim's OK (≈ 9.3 h per seed, over the 6 h rule).

## 2026-12-12 15:18 UTC — §8i first run launched (35 % of sub-0 data, seed 42)
- `innervoice-megxl-p35-s42` (GPU, commit 0102357, TRAIN_PCT 0.35, arms zero/align/lag5); Joaquim OK 2026-12-12 for this
  run although it exceeds the 6 h rule. Estimate from the three §8h logs: training 1.36–1.53 h per epoch at 15 % → ≈ 3.2–3.6 h
  at 35 %, + ≈ 0.4 h validation per epoch, + eval 2.3–2.6 h → ≈ 9.6–10.7 h (12 h cap). Status QUEUED at launch.
- Per the §8i rule: if it exceeds 11 h, seeds 43/44 use 0.3. The 15 % reference for zero-shot at seeds 42/43 comes from §5
  (results/phase3_megxl_xsub_v1, same training config); align at 15 % from §8h (all 3 seeds).

## 2026-12-13 08:45 UTC — §8i seed 42 (35 % of sub-0 data): more data helps MEG-XL (1 seed)
- Queued ≈ 5.7 h, then 9.92 h GPU (training 7.88 h, eval 2.0 h), under the 11 h switch threshold: seeds 43/44 keep 0.35.
- @50: align 31.3 vs 28.4 at 15 % (+2.91 [+1.45, +4.44] 7/8); zero 26.2 vs 24.0 (+2.17); align − zero +5.15; lag5 − align
  −0.70. sub-0 test 29.7 → 33.9. Single seed: no claim until seeds 43/44.
- GPU since the Sat 12 Dec reset ≈ 16.4 h (6.5 + 9.9): ≈ 8.6 h usable before the reserve, not enough for a 10 h seed.

## 2026-12-19 12:35 UTC — §8i seed 43 launched (35 %)
- `innervoice-megxl-p35-s43` (GPU, ≈ 10 h, commit 3d0ce30, arms zero/align/lag5) after the weekly quota reset; Joaquim
  OK ("reprends continue"). Seed 44 next week.
