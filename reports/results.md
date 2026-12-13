# Results (master table)

| Run | Phase | What | Key number | Reproduce |
|---|---|---|---|---|
| phase0_memory_estimate | 0 | MEG-XL encoder saved activations, CPU, random weights | 57.0 GiB fp32 @150 s; 7.1 GiB 16-bit+ckpt (computed) | `python scripts/estimate_activation_memory.py <MEG-XL>` |
| phase1_memory_probe | 1 | MEG-XL full fine-tune step, 150 s context, 2×T4, fp16 + grad ckpt, head on GPU1 | 8.8 + 6.0 GiB peak, 5.7 s/step (vs README ≥80 GB) | `python scripts/kaggle_run.py kaggle/memory_probe` |
| phase2_xsub_v1/v2 | 2 | Zero-shot on 8 unseen subjects, balanced top-10 @50 / @250 words | timing-only (no MEG) 75.8 / 43.6; MEG sentence-context 61 / 26; MEG single-word 26.8 / 6.2; chance 20 / 4 | `python scripts/kaggle_run.py kaggle/xsub` |
| phase3_calibration_v1 | 3 | Timing-free model, 10 min supervised calibration on unseen subjects (rec B, 8 subjects, 3 seeds) | +4.42 pts @50 [95% CI +2.64, +5.92] → 31.0 %; +1.47 @250 [+1.08, +1.92]; 1 min: −1.9 | `python scripts/kaggle_run.py kaggle/xsub` at commit 29c5c1e |
| phase3_agg_v1 | 3 | Repeated observations, zero-shot, 250 words, balanced top-1 | n=1 0.7–0.8 %, n=10 0.0–1.5 % (chance 0.4) — negative | commit cc6fad8 |
| phase3_scaling_v1 | 3 | +0/4/10/20 extra training subjects, rec B @50 | 26.4 / 26.2 / 28.3 / 25.8 — no reliable gain | commit c632f9a |
| phase3_calibration_v2 | 3 | Calibration curve, fine-tune 100 steps, rec B, 8 unseen subjects, 3 seeds | 5 / 10 / 20 min: +2.04 / +4.45 / +5.41 pts @50; shuffled labels: −5.87 (chance) | commit 82c714e |
| phase3_alignment_v1 | 3 | Label-free ridge alignment to sub-0 on shared audio, rec B, 8 unseen subjects, 3 seeds | 5 / 10 / 20 min: +3.59 / +4.32 / +5.94 @50; align+fine-tune 20 min +6.96 (33.3 %) — controls pending | commit 89b72fe |
| phase3_alignment_v2 | 3 | Alignment controls, 8 unseen subjects, 3 seeds, @50 | align − random pairing: +7.7 / +8.1 / +8.0 (5/10/20 min, 8/8); align − covariance-only: +4.1 / +4.5 / +5.8 (8/8) | commit f6d9558 |
| phase3_weak_v1 | 3 | Weak (600-step) decoder, 10 min, @50 | ridge align +4.46 (8/8); random pairing −3.50; Procrustes +0.10; supervised +1.76 | commit d83a868 |
| phase3_identity_v1 | 3 | Identity-shrinkage alignment, 10 min, @50 | λ 0.01 / 0.1 / 1 / 10: +3.59 / +2.56 / +0.02 / −0.12 (shrink-to-zero +4.32) | commit 0266b10 |
| phase3_wide_v1 | 3 | 28 unseen subjects, @50 | align 5 min +4.41 (24/28), 10 min +6.52 (17/18); random pairing −2.88 / −1.58; supervised +2.70 / +6.30; align+ft 10 min +7.48 → 32.0 % | commit d83a868 |
| phase3_data_v1 | 3 | sub-0 ~78 h, 8 unseen subjects, @50 | zero-shot 28.5 (vs 26.4); align 20 min 33.2 %; ensemble zero-shot +0.3 (n.s.); retrieval set differs from earlier runs | commit 40b5dfc |
| phase3_emb_v1 | 3 | ridge map refined toward sub-0 decoder embeddings, 8 unseen subjects, @50 | negative: best variant +0.45 [−0.62, +1.69] vs ridge at 10 min; larger steps −1.3 to −1.7 | commit 2360161 |
| phase3_megxl_shortcut_v1 | 1 (pilot) | MEG-XL own pipeline, sub-0, 15 % train, 2 epochs, @50 | synthetic 55.7 vs real 54.9 (adjacent); shuffled: synthetic 20.0, real 30.4 (chance 20): ~70 % of MEG-XL's above-chance accuracy is timing | commit 5d8cffc |
| phase3_megxl_xsub_v1 | 2 | timing-free MEG-XL, sub-0 → 8 new subjects, @50 | zero 24.6, align 10 min 28.5 (+3.95 [+2.09, +5.30] 7/8), random pairing 23.4 | script 839704d, results 26f5f18 + this commit |
| phase3_outcal_v1 | 3 | label-free output centring / CSLS, 8 new subjects, @50 | align 30.7, + center 30.9 (+0.14 [−0.79, +1.14]), + csls 24.4 (−6.29) — negative | script 4b70693 |
| phase3_roundtrip_v1 | 3 | round-trip map noise (sub-0 → k → sub-0), 8 new subjects, @50 | sub-0 44.3 → 38.8 through round trip; augft 30.5 vs plain fine-tune 31.1 (−0.57 [−1.14, +0.05]) — negative | script 4b70693 |
| phase3_maps_v1 | 3 | lagged / reduced-rank label-free maps, 8 new subjects, @50 | ridge 30.7 → ±100 ms lagged 32.3 (+1.56 [+0.37, +2.65] 6/8; chosen on validation) | script 6270bd2 |
| phase3_maps_v2 | 3 | control: lagged map with random pairing; ±200 ms lags | lag5 32.3 vs random pairing 23.0 (zero-shot 26.4); lag10 33.6 (not selected on validation) | script 434ea51 |
| phase3_maps_v3 | 3 | preregistered confirmation, 10 fresh subjects, @50 | ridge 31.3 → lag5 33.0 (+1.63 [+0.76, +2.47] 8/10); zero 23.1; random pairing 23.3 | script 07cdc6e |
| phase3_maps_v4 | 3 | preregistered 5-min calibration, 28 subjects, @50 | ridge 29.4 → lag5 30.7 (+1.34 [+0.63, +2.08] 23/28); zero 24.9; random pairing 22.2 | script 70a9002 |
| phase3_maps_v5 | 3 | group target (4 reference subjects), 18 subjects, 10 min, @50 | lag5 32.7 → lag5grp 33.3 (+0.61 [+0.03, +1.23] 11/18); @250 +0.10 [−0.12, +0.34]; zero 24.5 | script 12d41db |
| phase3_maps_v6 | 3 | map then fine-tune, 18 subjects, 10 min, @50 | ft 30.9, ridge→ft 32.0, lag5 32.7, lag5→ft 31.6; lag5ft − ridgeft −0.44 [−1.63, +0.78] (negative) | script b9c8e13 |
| phase3_maps_v7 | 3 | fine-tune with the map frozen, 18 subjects, 10 min, @50 | lag5 32.6 → lag5→ft frozen 33.8 (+1.16 [+0.28, +2.08] 12/18); vs ridge→ft 32.0: +1.78; map trained 31.5 | script 0646d83 |
| phase3_megxl_xsub_v2 | 3 | timing-free MEG-XL + lagged map (§8h, preregistered), 3 seeds, 8 new subjects, @50 | align 28.4, lag5 28.4 (lag5 − align −0.02 [−0.85, +0.84] 3/8 — negative), lag5shuf 22.7; seed 44 align − zero +3.53 [+2.47, +4.61] 8/8 | scripts d3a8429, 3682002, 27569b6 |
| phase3_megxl_p35 | 3 | timing-free MEG-XL with 35 % of sub-0 data (§8i), seed 42 of 3, 8 new subjects, @50 | zero 26.2 (15 %: 24.0), align 31.3 (15 %: 28.4; +2.91 [+1.45, +4.44] 7/8), lag5 30.6 — 1 seed, pending | script 0102357 |
