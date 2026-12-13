# Phase 3 — Timing-free decoding on never-seen subjects: calibration, repeated observations, more training subjects (2026-11-19)

All models decode **one word window at a time** (no cross-word context, so no timing shortcut; shift / random-time /
noise controls at chance, see `phase2.md`). 3.6 M parameters, trained on sub-0 (Sherlock2–7), 3 seeds.
Test: 8 never-seen subjects (sub-5…12). Metric: balanced top-10 accuracy over the 50 / 250 most frequent words
(chance 20 % / 4 %). Unless stated, evaluation is on each subject's second recording (B), whose text is disjoint from
the calibration recording (A): 5-gram overlap 0.6 %.

## 1. Calibration with the new subject's first minutes (`results/phase3_calibration_v1`, commit 29c5c1e)
Zero-shot on recording B: 26.6 % (50 words), 6.5 % (250 words). Gains are paired per subject, averaged over seeds;
95 % CI by bootstrap over the 8 subjects.

| Method | Minutes (labelled words) | 50 words: gain [95 % CI] | subjects improved | 250 words: gain [95 % CI] | subjects improved |
|---|---|---|---|---|---|
| BatchNorm statistics only (no labels) | 10 | +0.45 [−0.06, +0.99] | 4/8 | −0.01 [−0.17, +0.15] | 3/8 |
| Input mixing matrix 306×306 | 1 (61) | −3.85 [−5.92, −1.98] | 0/8 | −1.44 [−2.11, −0.85] | 0/8 |
| Input mixing matrix | 5 (699) | +1.76 [−0.39, +3.81] | 5/8 | +0.06 [−0.59, +0.80] | 4/8 |
| Input mixing matrix | 10 (1 483) | +3.49 [+1.24, +5.77] | 6/8 | +1.19 [+0.78, +1.61] | 8/8 |
| Fine-tune all weights, 100 steps | 1 | −1.91 [−3.64, +0.06] | 2/8 | −0.83 [−1.19, −0.48] | 0/8 |
| Fine-tune all weights | 5 | +1.87 [+0.66, +3.16] | 6/8 | +0.66 [+0.37, +0.98] | 8/8 |
| **Fine-tune all weights** | **10** | **+4.42 [+2.64, +5.92] → 31.0 %** | 7/8 | **+1.47 [+1.08, +1.92] → 8.1 %** | 8/8 |

Hyper-parameters: 100 steps was chosen over 300 on validation subjects in every case. Caveats: CI over 8 subjects who
all heard the same text; the shuffled-label control for calibration is in the next run, not this one.

### 1b. Calibration curve and shuffled-label control (`results/phase3_calibration_v2`, commit 82c714e)
Independent rerun (3 new trainings), fine-tuning all weights for 100 steps, zero-shot 26.4 % / 6.5 %:

| Minutes (labelled words) | 50 words: gain [95 % CI] | improved | 250 words: gain [95 % CI] | improved |
|---|---|---|---|---|
| 5 (677) | +2.04 [+0.61, +3.56] | 7/8 | +0.65 [+0.14, +1.24] | 7/8 |
| 10 (1 462) | +4.45 [+2.90, +6.00] → 30.8 % | 8/8 | +1.51 [+1.02, +1.99] | 8/8 |
| 20 (3 085) | +5.41 [+3.47, +7.26] → 31.8 % | 8/8 | +1.75 [+1.34, +2.14] | 8/8 |
| 10, **labels shuffled** (control) | −5.87 [−7.60, −4.14] → 20.5 % (chance) | 0/8 | −1.74 [−2.32, −1.09] | 1/8 |

The 10-min gain replicates (+4.42 in v1, +4.45 here). Returns diminish: +2.4 points from 5 to 10 min, +1.0 from 10
to 20. With shuffled labels the model falls to chance, so the gain needs the true brain–word pairing. 300 steps give
the same result as 100; 30 steps give less at 10–20 min.
With 10 min of calibration, averaging 10 observations of a word reaches 2.4 % balanced top-1 over 250 words
(zero-shot 0.25 %, chance 0.4 %): statistically above zero-shot (8/8 subjects) but far too low to be useful.

### 1c. Label-free functional alignment to the training subject (`results/phase3_alignment_v1`, commit 89b72fe)
Every LibriBrain100 subject heard the same book (Sherlock1) as sub-0. A 306×306 ridge map from the new subject's MEG
to sub-0's MEG on the same audio (word-locked windows paired through the shared stimulus timeline; onset intervals
match exactly, 0.0 s) is fitted on the first K minutes of recording A; the unchanged sub-0 decoder is applied to
the mapped recording B. Sub-0's Sherlock1 MEG is never used for training. Zero-shot 26.4 % / 6.5 %. 3 seeds, 8 subjects.

| Method | 5 min (50 w) | 10 min (50 w) | 20 min (50 w) | 20 min (250 w) |
|---|---|---|---|---|
| supervised fine-tune (labels) | +2.01 [+0.57, +3.52] | +4.41 [+2.86, +5.94] | +5.37 [+3.48, +7.16] | +1.71 [+1.31, +2.10] |
| **alignment, ridge 0.1 (no decoder training)** | **+3.59 [+1.67, +5.60]** | +4.32 [+2.19, +6.76] | +5.94 [+3.83, +8.13] | +1.47 [+0.80, +2.14] |
| alignment, then fine-tune | +1.69 [−0.65, +3.92] | +4.95 [+2.26, +7.63] | **+6.96 [+4.89, +8.82] → 33.3 %** | **+2.31 [+1.96, +2.66]** |
| shuffled-label fine-tune (control) | −6.71 | −5.83 | −5.14 | −1.77 |

Paired difference alignment − supervised at 50 words: +1.58 [+0.41, +2.87] at 5 min, −0.08 at 10 min, +0.58 at
20 min (n.s.). Alignment + fine-tune − supervised at 20 min: +1.60 [+0.72, +2.57] (50 w), +0.60 [+0.22, +1.06] (250 w).
**Controls (`results/phase3_alignment_v2`, commit f6d9558; same 3 decoders, same subjects):**

| 50 words, gain vs zero-shot | 5 min | 10 min | 20 min |
|---|---|---|---|
| alignment (stimulus-paired windows) | +3.59 [+1.67, +5.60] 7/8 | +4.32 [+2.19, +6.76] 7/8 | +5.94 [+3.83, +8.13] 8/8 |
| same map, **random pairing** within the shared book | −4.15 [−5.59, −2.80] 0/8 | −3.73 [−5.61, −1.97] 1/8 | −2.07 [−3.40, −0.92] 1/8 |
| **covariance matching only** (CORAL, no pairing) | −0.47 [−1.54, +0.70] 3/8 | −0.13 [−1.11, +0.79] 3/8 | +0.18 [−0.78, +1.17] 4/8 |
| alignment − random pairing (paired) | +7.74 [+6.04, +9.53] 8/8 | +8.06 [+6.01, +10.82] 8/8 | +8.02 [+6.73, +9.85] 8/8 |
| alignment − covariance only (paired) | +4.06 [+2.45, +5.90] 8/8 | +4.46 [+2.14, +7.06] 8/8 | +5.76 [+3.65, +8.21] 8/8 |

At 250 words: alignment − random pairing +1.75 / +2.36 / +2.54 (8/8 each); alignment − covariance only
+0.56 [−0.05, +1.21] / +0.94 [+0.32, +1.56] / +1.51 [+0.79, +2.22].
**The gain requires stimulus-locked correspondence between the two brains**: destroying the pairing makes the map
harmful, and matching second-order sensor statistics alone gives nothing. Alignment needs the new subject to listen
to the same audio as the training subject; it removes the need to train the decoder, not the need for a known
stimulus. Novelty: the method is published for fMRI (Ferrante et al. 2023/24) and was a public null on LibriBrain
with a weaker decoder (rohit-ravi2, P1b); a weak-decoder replication and Procrustes comparison are running.

### 1d. Weaker decoder and orthogonal Procrustes (`results/phase3_weak_v1`, commit d83a868)
Decoder trained 10× shorter (600 steps; held-out sub-0 36–37 % vs 41–48 % for the full decoder), 10 min, 8 subjects, 3 seeds.

| 10 min, gain vs zero-shot (27.0 % / 6.7 %) | 50 words | 250 words |
|---|---|---|
| ridge alignment | +4.46 [+2.69, +6.41] 8/8 | +0.88 [+0.51, +1.19] 7/8 |
| random pairing (control) | −3.50 [−4.90, −1.87] 1/8 | −1.80 [−2.24, −1.30] 0/8 |
| orthogonal Procrustes (same pairs) | +0.10 [−1.64, +1.94] 4/8 | −0.09 [−0.58, +0.44] 2/8 |
| supervised fine-tune | +1.76 [+0.17, +3.47] 6/8 | +1.14 [+0.55, +1.70] 7/8 |

- **Hypothesis rejected:** a weaker decoder does not make alignment fail, so decoder strength does not explain the
  public LibriBrain null (rohit-ravi2 P1b). Remaining differences with their recipe (to test): their penalty
  shrinks the map towards the identity (‖A − I‖²) instead of towards zero, other normalisation, other decoder.
- With a weak decoder, alignment beats supervised fine-tuning at 50 words (+2.69 [+0.66, +4.80]), not at 250 words.
- An orthogonal map gives nothing: the useful map is not a rotation of the sensor space but a regression that also
  re-weights and denoises.

### 1e. Shrinking the map towards the identity (`results/phase3_identity_v1`, commit 0266b10)
Full decoder, 10 min, 8 subjects, 3 seeds. Penalty λ·‖W − I‖² (as in the public null, rohit-ravi2 P1b), λ relative
to the mean input variance:

| λ | 0.01 | 0.1 | 1 | 10 | (shrink to 0, λ = 0.1) |
|---|---|---|---|---|---|
| gain @50 words | +3.59 [+1.58, +6.12] | +2.56 [+1.26, +4.22] | +0.02 [−0.75, +0.93] | −0.12 | +4.32 [+2.19, +6.76] |

Shrinking towards the identity works when weak and vanishes when strong (the map stays ≈ identity). A strong
effective penalty is a plausible explanation of the public null, but their λ is not on our scale (unverified):
**the null is not explained yet**.

### 1f. Replication on 28 never-seen subjects (`results/phase3_wide_v1`, commit d83a868)
Test = sub-1…18 and sub-23…32 (validation sub-19…22 unchanged). 5 min: all 28 subjects; 10 min: the 18 subjects
whose first recording lasts ≥ 10 min. Zero-shot 24.9 % / 5.7 %. 3 seeds. `python scripts/analyze_calibration.py`.

| Gain vs zero-shot, 50 words | 5 min (28 subjects) | 10 min (18 subjects) |
|---|---|---|
| ridge alignment (no labels, decoder frozen) | **+4.41 [+2.74, +6.03]** 24/28 | **+6.52 [+4.77, +8.30]** 17/18 |
| random pairing (control) | −2.88 [−4.10, −1.73] 5/28 | −1.58 [−3.27, +0.03] 6/18 |
| supervised fine-tune | +2.70 [+1.80, +3.58] 25/28 | +6.30 [+4.90, +7.73] 18/18 |
| alignment + fine-tune | +2.26 [+0.61, +3.85] | **+7.48 [+5.51, +9.33] → 32.0 %** 17/18 |
| alignment − random pairing | +7.29 [+5.80, +8.67] 26/28 | +8.10 [+6.92, +9.48] 18/18 |
| alignment − supervised | **+1.71 [+0.51, +2.86]** 21/28 | +0.22 [−0.94, +1.30] 9/18 |

At 250 words: alignment +1.04 (5 min) / +1.27 (10 min); supervised +1.22 / +2.09; alignment + fine-tune +1.32 / +2.19.
**The alignment result replicates on 3.5× more subjects**: stimulus-paired alignment without labels is significantly
better than supervised fine-tuning with 5 minutes at 50 words, equal at 10 minutes; supervised is better at 250
words with 10 minutes (−0.82 [−1.39, −0.27]).

### 1g. More sub-0 training data (`results/phase3_data_v1`, commit 40b5dfc)
Decoder trained on ~78 h of sub-0 (adds LibriBrain2 Sherlock8/9, TIMIT, MOCHA-TIMIT, TheMoth: 737 k words, 22 295
types). Same 8 test subjects, 3 seeds.

| 50 words | zero-shot | align 5 min | align 10 min | align 20 min | supervised 20 min |
|---|---|---|---|---|---|
| ~45 h (phase3_alignment_v2) | 26.4 | 30.0 | 30.7 | 32.3 | 31.8 |
| **~78 h** | **28.5** | 30.6 | 31.4 | **33.2** | 31.5 |

- Zero-shot improves by ~2 points and the final aligned score by ~1 point; the gain from alignment shrinks
  (+4.7 at 20 min instead of +5.9). At 250 words zero-shot is slightly lower (5.9 vs 6.5).
- **Caveat:** the retrieval set ("50 most frequent training words") changes when training text changes (TIMIT and
  podcasts shift word frequencies), so the two rows are not on exactly the same word set.
- Controls hold: alignment − random pairing +8.0 [+6.4, +9.7] at 10 min (8/8); alignment − supervised at 5 min
  +1.95 [+0.46, +3.57] (7/8), as on 28 subjects.
- **Seed ensemble: no zero-shot gain** (+0.27 [−0.80, +1.21]). Its aligned numbers in this run are invalid: the
  ensemble skipped the BatchNorm re-estimation that the single-model alignment does (bug, fixed after this run).

### 1h. Embedding-level refinement of the map (`results/phase3_emb_v1`, commit 2360161) — negative
Input map initialised by ridge, then trained (decoder frozen, no labels) so the new subject's embeddings match the
frozen decoder's embeddings of sub-0 at the same moments. 8 test subjects, 3 seeds, 50 words, paired vs ridge:

| setting | 5 min | 10 min | 20 min |
|---|---|---|---|
| ridge (abs) | 30.0 | 30.7 | 32.3 |
| refine 100 steps, lr 1e-4 − ridge | −0.3 | +0.45 [−0.62, +1.69] | +0.0 |
| refine 100 steps, lr 1e-3 − ridge | −0.62 [−1.67, +0.40] | −0.37 [−1.44, +0.73] | −1.72 [−2.74, −0.80] |
| refine 300 steps, lr 1e-3 − ridge | −0.8 | −1.35 [−2.64, −0.17] | −1.3 |

- The smallest step size stays near ridge; larger steps make it worse. Ridge on raw sensors remains the best map.
- Ensemble lines in this run predate the BatchNorm fix and are not used.

## 2. Repeated observations of the same word (`results/phase3_agg_v1`, commit cc6fad8) — negative
Averaging the embeddings of n occurrences, retrieval over 250 words, balanced top-1 (chance 0.4 %), zero-shot:
n=1: 0.7–0.8 %; n=10: 1.5 / 0.0 / 0.5 % by seed (noise control 0.0–0.5 %). No reliable gain on unseen subjects.
In-subject (held-out sub-0 recordings): 1.5–2.5 % → 1.2–4.7 %, unstable too.

## 3. More training subjects (`results/phase3_scaling_v1`, commit c632f9a) — no reliable gain on new text
Training = sub-0 + recording A of N other subjects (half of each batch). Test subjects never trained on.

| Extra training subjects | 50 words, recording B (text never trained on) | 250 words, recording B | 50 words, A+B (A = text heard by training subjects) |
|---|---|---|---|
| 0 | 26.4 | 6.5 | 26.3 |
| 4 | 26.2 | 6.7 | 27.2 |
| 10 | 28.3 | 7.3 | 30.6 |
| 20 | 25.8 | 6.2 | 29.3 |

The apparent improvement on A+B is stimulus sharing (same audio heard by training subjects), not transfer to new
material. On disjoint text there is no monotonic effect (+1.9 at N=10, −0.6 at N=20). Extra subjects contribute
only 6–24 min each (≈5 h in total against 45 h of sub-0).

## Reading
- Honest zero-shot decoding on a new person is weak (6.6 points above chance at 50 words).
- **Ten minutes of the person's own labelled data add 4.4 points; one minute hurts.** The gain grows with minutes
  (5 → 10), so the curve beyond 10 min is the next measurement.
- Neither repeated observations nor up to 20 extra short-recording subjects help at this signal level.
- Not a breakthrough: absolute accuracy stays far from the timing-inflated literature numbers and from in-subject
  performance (38–48 % at 50 words on held-out sub-0 recordings).
- Novelty of the calibration result: not yet checked (rule 1).

## 4. MEG-XL's own word decoder and the timing shortcut (`results/phase3_megxl_shortcut_v1`, commit 5d8cffc) — independent replication
**Not novel:** Zhang et al., arXiv:2611.37568 (27 Nov 2026) already showed that MEG-XL reaches brain-level accuracy on
Gaussian noise read at the true onsets (see novelty_log 2026-11-30 19:10). The rows below are an independent replication
with a different noise model (AR(1) per recording) and a different control (shuffled non-overlapping words).

MEG-XL's 150 s inputs are 50 concatenated 3 s windows of consecutive words (overlapping in real time); its encoder
attends across all of them. We ran MEG-XL's own fine-tuning code (pinned commit, fp16 encoder / fp32 head on 2×T4)
on sub-0, session split (train ses-1..8, val ses-9, test ses-10 of Sherlock 1–7), 15 % of the training segments,
2 epochs, 150 val/test segments (7 500 words, identical for both rows), seed 42.

| input | balanced top-10 @50 (chance 20) | @250 (chance 4) |
|---|---|---|
| synthetic AR(1) noise read at the true word windows (no brain data) | **55.7** (seed 43: 58.7) | **18.7** (seed 43: 18.0) |
| real MEG | 54.9 (seed 43: 55.3) | 17.9 (seed 43: 16.6) |
| synthetic, shuffled non-overlapping words | 20.0 | 4.1 |
| real MEG, shuffled non-overlapping words (timing-free) | **30.4** | **7.8** |

- With this amount of fine-tuning data, MEG-XL's accuracy is fully reproduced by a signal that contains no brain
  activity: the overlap of adjacent windows (true inter-word intervals) is enough.
- Shuffling the words (no overlapping windows) puts the synthetic signal exactly at chance and takes real MEG
  from 54.9 to 30.4: ~24.5 of the 34.9 points above chance come from word timing, not brain activity.
- MEG-XL's built-in noise baseline (independent noise per input) cannot reveal this (consistent with Zhang et al. 2026).
- Seed 43 replicates both adjacent rows: synthetic 58.7 vs real 55.3 @50 (18.0 vs 16.6 @250).
- **Limits:** 2 seeds for adjacent rows, 1 for shuffled; 15 % of the data and 2 epochs (with all data, MEG may add more than timing); within-subject only;
  shuffled controls: seed 42 only. Runs took 4.1–4.25 h each: 6.8 s per iteration, consistent with Phase 1 (5.7 s per
  full step); the 1.8 s "step time" logged by the script covers the forward pass only (backward is outside the timer).

## 5. Timing-free MEG-XL on new subjects, with and without label-free alignment (`results/phase3_megxl_xsub_v1`, script commit 839704d; seed 42 results 26f5f18) — 2 seeds
MEG-XL (own code, shuffled non-overlapping words) fine-tuned on sub-0 Sherlock 2–7 (15 % of segments, 2 epochs), then
evaluated on Sherlock1 ses-12 of subjects 5–12 (never seen). Alignment: ridge map to sub-0 from the first 10 min of the
subject's ses-11 (≈1 450 windows paired through the shared audio, no labels). Balanced top-10, 50 / 250 most frequent words
of the sub-0 vocabulary. `cd scripts && python analyze_megxl_xsub.py ../results/phase3_megxl_xsub_v1/metrics.json ../results/phase3_megxl_xsub_v1/metrics_s43.json` (seeds 42, 43 averaged per subject)

| 8 new subjects | zero-shot | align 10 min | random pairing | align − zero | align − random pairing |
|---|---|---|---|---|---|
| MEG-XL timing-free, @50 | 24.6 | **28.5** | 23.4 | +3.95 [+2.09, +5.30] 7/8 | +5.10 [+3.50, +6.65] 8/8 |
| MEG-XL timing-free, @250 | 5.3 | 6.2 | 5.4 | +0.90 [+0.18, +1.66] 6/8 | +0.87 [+0.16, +1.58] 7/8 |
| our CNN (phase3_alignment_v2, 3 seeds), @50 | 26.4 | 30.7 | see 1c | +4.32 | see 1c |

- Seed 43 alone: zero 25.1, align 28.6 (+3.44 [+1.60, +4.98] 7/8), random pairing 23.6; sub-0 test 31.4 %.
- The label-free alignment transfers to a different, pre-trained architecture: +4.0 points (2 seeds), random pairing does not help.
- Timing-free MEG-XL with this amount of data is below our 3.6 M-parameter CNN on new subjects (24.6 vs 26.4 zero-shot,
  28.5 vs 30.7 aligned). Not yet a fair head-to-head: 2 seeds, MEG-XL on 15 % of the data, retrieval sets built from
  slightly different vocabularies.

## 6. Label-free output calibration (`results/phase3_outcal_v1`, script commit 3debe54 + path fix) — negative
After SATTC (arXiv:2603.20738) and CSLS. Statistics from the subject's 10-min calibration recording A only; decoders of
phase3_emb_v1 (3 seeds), 8 test subjects, 50 words. "center" = subtract the subject's mean output embedding;
"csls" = penalise candidate words close to many calibration embeddings (hubness).

| 50 words | zero-shot | + center | + csls | + center + csls |
|---|---|---|---|---|
| no alignment | 26.4 | 27.1 (+0.73 [+0.09, +1.39] 6/8) | 22.7 | 24.1 (−2.27) |
| ridge alignment 10 min | **30.7** | 30.9 (+0.14 [−0.79, +1.14] 4/8) | 24.4 (−6.29 [−7.83, −4.96] 0/8) | 26.9 (−3.78) |

- At 250 words every variant is worse (align + center −0.92 [−1.55, −0.25]).
- The align column reproduces phase3_alignment_v2 (30.7), so the pipeline is consistent. The hubness correction
  conflicts with the decoder's word-frequency prior; centring is redundant once the input is aligned.

## 7. Round-trip map noise (`results/phase3_roundtrip_v1`, script commit 4b70693, CPU) — negative
R = W·V maps sub-0 → subject k → sub-0 (two label-free ridge maps, 10-min calibration). Diagnostic: score sub-0's
held-out windows through R. "augft": fine-tune the phase3_emb_v1 decoder (200 steps, lr 1e-4) on sub-0 training windows
passed through R, then apply W. Controls: "plainft" (same fine-tune without R), "augother" (R of another test subject).
3 seeds, 8 test subjects, per-subject means over seeds, paired bootstrap 95 % CI.

| 50 words | zero | align | plainft | augft | augother |
|---|---|---|---|---|---|
| 8 new subjects | 26.4 | 30.7 | 31.1 | 30.5 | 31.0 |

- augft − plainft −0.57 [−1.14, +0.05] 2/8; augft − augother −0.53 [−1.16, +0.07] 2/8; at 250 words all ±0.01.
- Plain fine-tuning gives a small gain at 250 words (+0.26 [+0.06, +0.50] 7/8), not at 50 (+0.37 [−0.18, +1.10]).
- Diagnostic: sub-0 held-out 44.3 % raw → 38.8 % through R (mean of 3 seeds × 8 subjects; 250 words 13.9 → 10.4).
  The linear map loses ~13 % of the decodable signal even for the training subject: the map, not the decoder's
  robustness to map noise, limits transfer. Next lever is a richer map (time-lagged / reduced-rank / group space).

## 8. Richer label-free maps (`results/phase3_maps_v1`, script commit 6270bd2, CPU) — time lags help
Same 10-min paired windows as §1c; the 306×306 ridge map is replaced by variants: ridge strength λ, time-lagged ridge
(±L samples at 50 Hz, a 306×306×(2L+1) convolution, λ relative to the mean input variance), reduced-rank ridge.
Decoders of phase3_emb_v1 (3 seeds), means over seeds per subject, paired bootstrap 95 % CI vs the §1c map (ridge λ 0.1).
**Variant chosen on the 4 validation subjects only** (best at both 50 and 250 words): lag5 λ 1 (±100 ms).

| | val @50 (4) | test @50 (8) | test @250 (8) |
|---|---|---|---|
| zero-shot | 29.1 | 26.4 | 6.5 |
| ridge λ 0.1 (§1c) | 31.8 | 30.7 | 7.4 |
| lag2 λ 1 (±40 ms) | 33.1 | 31.0 (+0.31 [−0.29, +1.02] 5/8) | 7.8 (+0.31) |
| **lag5 λ 1 (±100 ms)** | **35.9** | **32.3 (+1.56 [+0.37, +2.65] 6/8)** | **8.6 (+1.12 [+0.47, +1.69] 7/8)** |
| rank 64 | 31.9 | 30.6 (−0.10) | 7.4 |

- Other λ for the spatial map (0.01, 1) are worse (−0.65 at 50 words); rank 128 is identical to full rank.
- Gain of alignment over zero-shot: +4.3 → +5.9 points at 50 words. Control and wider lags: §8b.

### 8b. Control and wider lags (`results/phase3_maps_v2`, script commit 434ea51, CPU, 3 seeds)
"shuf" = the same lagged map fitted on the same windows with random pairing (as alignshuf in §1c).

| | val @50 (4) | test @50 (8) vs zero-shot | test @50 vs ridge | test @250 vs ridge |
|---|---|---|---|---|
| ridge λ 0.1 (§1c) | 31.8 | 30.7 (+4.32 [+2.13, +6.65]) | — | — |
| **lag5 λ 1 (selected)** | **35.9** | **32.3 (+5.88 [+4.21, +7.47])** | +1.56 [+0.37, +2.65] 6/8 | +1.12 [+0.47, +1.69] 7/8 |
| lag5 λ 1, random pairing | 23.8 | 23.0 (−3.44 [−5.17, −1.76]) | −7.76 | −2.59 |
| lag5 λ 10 | 35.0 | 31.3 | +0.59 [−0.51, +1.68] | +0.75 |
| lag10 λ 1 (±200 ms) | 35.6 | 33.6 (+7.20 [+5.16, +9.23]) | +2.88 [+1.79, +4.04] 8/8 | +1.12 [+0.30, +1.82] |
| lag10 λ 10 | 35.0 | 31.8 | +1.07 [−0.06, +2.20] | +0.97 |

- The control fails as it should: with random pairing the lagged map destroys decoding (below zero-shot), so the gain
  comes from stimulus-locked pairing, not from extra parameters or smoothing.
- lag5 λ 1 reproduces v1 exactly (deterministic). Validation still selects it (35.9 vs 35.6 for lag10); lag10 is better
  on test (33.6) but is not selected — reported for transparency only, no test-set selection.

### 8c. Confirmatory test on 20 further never-seen subjects — preregistered (written before the run)
Subjects sub-1…4, 13…18, 23…32 (never used for any lagged-map result; only §1f's spatial ridge was scored on them);
decoders phase3_emb_v1, 3 seeds; 10-min calibration, so only subjects whose first recording lasts ≥ 10 min.
- Primary: lag5 λ 1 − ridge λ 0.1, balanced top-10 over 50 words, per-subject mean over seeds, paired bootstrap 95 % CI.
  Confirmed if the CI lower bound > 0.
- Secondary: same at 250 words; lag5 − lag5 with random pairing; lag10 λ 1 − ridge (exploratory, not selected).
- Results will be reported whatever their sign.

**Result (`results/phase3_maps_v3`, script commit 07cdc6e, CPU, 3 seeds) — confirmed.** 10 of the 20 subjects have a
first recording ≥ 10 min (sub-1…4, 13…18); none of sub-23…32 does.

| 10 new subjects | 50 words | 250 words |
|---|---|---|
| zero-shot | 23.1 | 5.5 |
| ridge λ 0.1 (§1c) | 31.3 (+8.27 [+6.23, +10.22] 10/10 vs zero) | 7.1 |
| **lag5 λ 1** | **33.0 (+9.90 [+7.88, +11.94] 10/10 vs zero)** | **8.1** |
| **primary: lag5 − ridge** | **+1.63 [+0.76, +2.47] 8/10** | +0.99 [+0.70, +1.24] 10/10 |
| lag5 − lag5 random pairing (23.3) | +9.63 [+6.97, +12.15] 10/10 | +2.74 [+1.97, +3.55] 10/10 |
| lag10 − ridge (exploratory) | +1.56 [+0.47, +2.59] 9/10 | +1.16 [+0.55, +1.70] |

- The preregistered criterion is met: the ±100 ms lagged map improves over the spatial ridge map on subjects never used
  to design or select it, by a similar margin as on the original 8 test subjects (+1.56).
- Over all 18 never-seen subjects with 10-min calibration, the label-free lagged alignment lifts 50-word accuracy
  from ≈ 24.6 % zero-shot to ≈ 32.7 %, with no word label from the new subject.

### 8d. 5-minute calibration on all 28 never-seen subjects — preregistered (written before the run)
Same fixed map (lag5 λ 1, chosen at 10 min, not re-tuned), first 5 min of recording A, sub-1…18 and 23…32 (as §1f),
decoders phase3_emb_v1, 3 seeds. Primary: lag5 − ridge λ 0.1 at 50 words, paired bootstrap 95 % CI over subjects;
supported if the lower bound > 0. Secondary: 250 words; lag5 − random pairing; lag10 (exploratory). Reported whatever the sign.

**Results (3 seeds, 28 subjects, seed-averaged, paired bootstrap 95 % CI over subjects): primary confirmed.**

| @50 words | zero | ridge | lag5 | lag5 random pairing | lag10 |
|---|---|---|---|---|---|
| top-10 % | 24.9 | 29.4 | 30.7 | 22.2 | 31.0 |

- Primary, lag5 − ridge @50: **+1.34 [+0.63, +2.08], 23/28** → supported (lower bound > 0).
- 250 words: +0.61 [+0.31, +0.90] 21/28 (abs 6.7 → 7.3; zero 5.7).
- lag5 − random pairing: +8.55 [+6.77, +10.30] 26/28 (random pairing is below zero-shot again, so the gain is stimulus-locked).
- lag10 − ridge (exploratory): +1.62 [+0.76, +2.46] 23/28.
- vs zero-shot: lag5 +5.77 [+4.07, +7.41] 26/28 with 5 min of unlabeled audio-locked data.
- Halving the calibration from 10 to 5 min, same 10 fresh subjects as §8c: lag5 33.0 → 30.3 (descriptive, −2.7 points).
- Caveat: sub-5…12 were the §8 test set at 10 min. The map was chosen on validation, so they were not used for selection,
  but they are not fresh for the map choice.
- Files: `results/phase3_maps_v4/` (launched from commit 70a9002).

### 8e. Group target: denoising the sub-0 target with reference subjects — rule written before the run
Motivation: the map target is one noisy single-trial sub-0 window. Each target window is averaged with the windows of
the validation subjects (19–22) at the same moment of the audio, each mapped into sub-0 space by its own lag5 map fitted
on its whole recording A (no labels). Variants: `lag5grp` (sub-0 and references weighted equally), `lag5ref`
(references only); baseline `lag5` (§8c). Selection: mean top-10 @50 over the 4 validation subjects, references
leave-one-out (3 per validation subject, 4 for test subjects). Test: 10 min, the 18 subjects with ≥ 10 min (1–18),
3 seeds. Primary: selected variant − lag5 @50, paired bootstrap 95 % CI; supported if lower bound > 0. If neither
variant beats lag5 on validation, the result is reported as negative and test numbers as descriptive only.
Caveat: all 18 test subjects appeared in §8 or §8c–d; the variant is chosen on validation only.

**Results (3 seeds, seed-averaged, paired bootstrap 95 % CI over subjects).**
- Selection (validation, 4 subjects, leave-one-out references): lag5 35.9, `lag5grp` 36.5 (+0.60, 4/4), `lag5ref` 34.5
  (−1.34) → `lag5grp` selected.
- Primary (18 test subjects, 10 min, @50): lag5 32.7 → lag5grp 33.3, **+0.61 [+0.03, +1.23], 11/18** → supported by
  the rule (lower bound > 0), but small and fragile: barely above 0, only 11 of 18 subjects improve.
- 250 words: +0.10 [−0.12, +0.34] 9/18 (no gain). `lag5ref` − lag5 @50: +0.24 [−0.52, +0.89] (not selected).
- Zero-shot 24.5. Reading: denoising the target with 4 reference subjects adds at most about half a point; the lagged
  map (§8c–d) remains the main gain. Not confirmed on subjects outside §8–§8d; not worth a separate claim.
- Files: `results/phase3_maps_v5/` (launched from commit 12d41db).

### 8f. Lagged map, then supervised fine-tune — rule written before the run
Question: does the lagged map also improve the best pipeline (§5: ridge map then fine-tune, 32.0 % at 10 min)?
Fixed settings, no selection: fine-tune = 100 steps, lr 1e-4, all weights and the map trainable (as `alignfull`).
Arms: `ft` (plain fine-tune), `ridge`, `ridgeft`, `lag5`, `lag5ft`. 10 min, the 18 subjects with ≥ 10 min (1–18), 3 seeds.
Primary: lag5ft − ridgeft @50, paired bootstrap 95 % CI; supported if lower bound > 0. Secondary: lag5ft − lag5,
lag5ft − ft, 250 words. Reported whatever the sign. Caveat: the 18 subjects were used in §8–§8e.

**Results (3 seeds, 18 subjects, 10 min, seed-averaged, paired bootstrap 95 % CI): primary not supported (negative).**

| @50 words | zero | ft | ridge | ridge→ft | lag5 | lag5→ft |
|---|---|---|---|---|---|---|
| top-10 % | 24.5 | 30.9 | 31.1 | 32.0 | **32.7** | 31.6 |

- Primary, lag5ft − ridgeft @50: −0.44 [−1.63, +0.78], 7/18 → not supported.
- Fine-tuning after the lagged map hurts: lag5ft − lag5 −1.06 [−2.08, +0.05], 4/18. At 250 words: −0.03 [−0.61, +0.57].
- ridgeft reproduces §5 (32.0) and beats plain ft (+1.17 [+0.15, +2.25]). The label-free lagged map alone (32.7) is
  as good as ridge then supervised fine-tune (32.0), and uses no labels.
- Likely cause, not tested: the trainable lagged map has 11× more weights (306×306×11) and is fine-tuned with the
  same steps and lr as the 306×306 map; freezing it during fine-tuning would be the next test.
- Files: `results/phase3_maps_v6/` (launched from commit b9c8e13).

### 8g. Fine-tune with the map frozen — rule written before the run
After §8f (fine-tuning the trainable lagged map hurt), same setting (18 subjects, 10 min, 3 seeds, 100 steps, lr 1e-4)
with the map frozen during fine-tuning: `lag5ftfrz`, `ridgeftfrz`; `lag5`, `lag5ft`, `ft` repeated.
Primary: lag5ftfrz − lag5 @50, paired bootstrap 95 % CI; supported if lower bound > 0. Secondary: lag5ftfrz − ridgeft
(§8f, 32.0), 250 words. Reported whatever the sign. Same caveat on subjects as §8e–f.

### 8h. Lagged map inside timing-free MEG-XL — rule written before the run
Question: does the lagged map (§8c–d, chosen on our CNN) also help the other architecture (§5)?
Same setting as §5 (MEG-XL own code, shuffled words, sub-0 Sherlock 2–7, 15 %, 2 epochs; subjects 5–12, ses-12; map
fitted label-free on the first 10 min of ses-11). New arms in `kaggle/megxl_shortcut/megxl_shortcut.py`: `lag5` (±5
samples = ±100 ms at 50 Hz, λ 1, the setting fixed in §8, no re-tuning) and `lag5shuf` (same map, random pairing).
The instantaneous `align` is computed by the same code with L = 0 (checked identical to §5's to 1e-16).
Seeds 44, then 42 and 43 re-run (the §5 checkpoints were not kept), ≈ 4.2 h GPU each, one at a time.
Primary: lag5 − align @50, per-subject mean over the 3 seeds, paired bootstrap 95 % CI over the 8 subjects; supported if
the lower bound > 0. Secondary: lag5 − lag5shuf, 250 words, seed-44 replication of §5 (align − zero). Reported whatever
the sign. Caveat: subjects 5–12 were the test set of §8's selection study (map chosen on validation subjects 19–22).
Analysis: `cd scripts && python analyze_megxl_xsub.py <shortcut_result.json of each seed>`.

**Seed 44 (`results/phase3_megxl_xsub_v2`, commit d3a8429, 6.9 h GPU; 1 of 3 seeds, no conclusion yet).** @50:
zero 24.3, align 27.8, alignshuf 23.9, lag5 27.8, lag5shuf 22.9. align − zero +3.53 [+2.47, +4.61] 8/8 (replicates §5);
lag5 − align +0.01 [−1.96, +1.80] 5/8; lag5 − lag5shuf +4.96 [+2.15, +7.33] 7/8. @250: lag5 − align −0.44 [−0.87, −0.01] 2/8.
Cost: training 3.55 h; then each arm decodes all of ses-12 with MEG-XL, ≈ 4.7 min per arm and subject (map fits ≈ 45 s),
so 5 arms × 8 subjects ≈ 3.4 h. The 4.2 h estimate had left out the two new arms; no bug.

*Amendment before seeds 42 and 43 (written 2026-12-09, before either run):* they decode only the arms the primary and
secondary tests need, `XSUB_ARMS=["align","lag5","lag5shuf"]` (≈ 3.55 + 1.9 ≈ 5.5 h, under the 6 h rule). zero and
alignshuf were already replicated (§5 seeds 42–44 and seed 44 here). Analysis unchanged (the script keeps the arms present
in every seed).

**Seed 42 (`shortcut_result_s42.json`, commit 3682002, 6.06 h GPU: training 3.49 h, 3 arms × 8 subjects 2.6 h, ≈ 6.4 min
per arm and subject).** @50: align 28.4, lag5 28.4 (−0.09 [−0.99, +0.91] 4/8), lag5shuf 22.3. Seeds 42 + 44 (seed-averaged,
8 subjects): lag5 − align −0.04 [−1.02, +0.83] 5/8; @250 −0.41 [−0.66, −0.10] 1/8; lag5 − lag5shuf +5.49 [+3.68, +6.95]
8/8. Two seeds agree: no gain from the lags inside MEG-XL. Seed 43 pending (2 of 3 seeds).

**Seed 43 and final §8h result (`shortcut_result_s43.json`, commit 27569b6, 6.53 h GPU: training 3.93 h, eval 2.6 h).
Primary not supported.** 3 seeds (42, 43, 44), seed-averaged, 8 subjects, @50: align 28.4, lag5 28.4, lag5shuf 22.7.
lag5 − align −0.02 [−0.85, +0.84] 3/8 (lower bound ≤ 0). Secondary: lag5 − lag5shuf +5.72 [+4.11, +7.00] 8/8; @250
lag5 − align −0.20 [−0.40, +0.02] 2/8; seed-44 align − zero +3.53 [+2.47, +4.61] 8/8 (replicates §5). Conclusion: the
instantaneous label-free map transfers to MEG-XL, the ±100 ms lags do not add to it. Reported as a negative result.

### 8i. More training data for timing-free MEG-XL — rule written before the run
Question: does timing-free MEG-XL improve with more sub-0 data, on new subjects, with and without the label-free maps?
Same script and setting as §8h, except TRAIN_PCT = 0.35 (≈ 2.3× §5's 15 %; largest share that fits one 12 h Kaggle
session: 15 % took 3.6–3.8 h, so ≈ 8 h expected). Seeds 42, 43, 44; 8 new subjects (5–12). Arms: zero, align, alignshuf,
lag5, lag5shuf (all from the same run). Primary: zero-shot and align at 35 % vs 15 % (§8h seeds), @50, per-subject mean
over seeds, paired bootstrap 95 % CI; "more data helps" if the lower bound of align(35 %) − align(15 %) > 0. Secondary:
lag5 − align at 35 %, 250 words. Reported whatever the sign. If the first run exceeds 11 h, the other seeds use 0.3 and
the change is logged here before they start.

*Amendment (2026-12-09, before any §8i run):* the seed-44 §8h run measured the cost: training ≈ 1.4 h per epoch at 15 %
plus ≈ 0.4 h of fixed validation per epoch, and ≈ 4.7 min per decoded arm and subject. At 35 % that is ≈ 7.4 h of
training; the runs decode `XSUB_ARMS=["zero","align","lag5"]` (the primary and the secondary tests), ≈ 1.9 h, total
≈ 9.3 h (under the 11 h switch-to-0.3 threshold). These runs exceed the 6 h-in-a-row rule and need Joaquim's explicit OK.

**Seed 42 at 35 % (`results/phase3_megxl_p35/shortcut_result_s42.json`, commit 0102357; 1 of 3 seeds, no conclusion).**
9.92 h GPU (training 7.88 h, eval 2.0 h; started after ≈ 5.7 h in Kaggle's queue): under 11 h, so seeds 43/44 keep 0.35.
@50, 8 subjects: zero 26.2 (15 %: 24.0, §5 seed 42), align 31.3 (15 %: 28.4, §8h seed 42), lag5 30.6.
align(35 %) − align(15 %) +2.91 [+1.45, +4.44] 7/8; zero +2.17 [+0.34, +4.15] 6/8; align − zero at 35 % +5.15
[+3.11, +7.06] 7/8; lag5 − align −0.70 [−1.71, +0.54]. @250: align +1.07 [+0.27, +1.90] vs 15 %. sub-0's own test @50:
29.7 → 33.9.

**Results (`results/phase3_maps_v7`, launched from commit 0646d83, Kaggle CPU, 3 seeds, 18 subjects, 10 min,
seed-averaged, paired bootstrap 95 % CI): primary supported.**

| @50 words | zero | ft | lag5 | lag5→ft (map trained) | ridge→ft, map frozen | **lag5→ft, map frozen** |
|---|---|---|---|---|---|---|
| top-10 % | 24.5 | 30.9 | 32.6 | 31.5 | 32.7 | **33.8** |

- Primary, lag5ftfrz − lag5 @50: **+1.16 [+0.28, +2.08], 12/18** → supported. At 250 words: +0.77 [+0.29, +1.34] 17/18 (8.3 → 9.0).
- Freezing the map is what matters: lag5ftfrz − lag5ft +2.31 [+1.70, +2.89] 17/18; fine-tuning the trainable lagged map
  hurts again (lag5ft − lag5 −1.15 [−2.24, −0.02]), replicating §8f.
- Secondary: lag5ftfrz − ridgeft (§8f, 32.0, same subjects/seeds/decoders) +1.78 [+0.54, +3.03] 13/18; lag5ftfrz − plain
  ft +2.95 [+2.09, +3.83] 17/18. The frozen instantaneous map also beats ft (+1.82 [+1.05, +2.66]); lag5ftfrz − ridgeftfrz
  +1.12 [+0.23, +2.06] 13/18.
- Sanity: lag5 here equals §8f's lag5 exactly (deterministic), so the arms are comparable across v6 and v7.
- Caveat: the 18 subjects were all used in §8–§8f (configuration chosen on validation only); a fresh-subject
  confirmation is not possible at 10 min (all subjects with ≥ 10 min are used). Uses 10 min of labelled data, unlike lag5 alone.
