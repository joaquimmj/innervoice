# innervoice

Cross-subject MEG word decoding with minimal calibration.

Goal: decode words from MEG for a never-seen person, with ≤ 10 minutes of calibration and an open vocabulary,
built on the open MEG-XL foundation model. Author: Joaquim Manji-Jung, Paris.

Status (Phase 3): on LibriBrain100, with a decoder free of the timing shortcut and 28
never-seen subjects, a label-free ridge map fitted on 5 minutes of shared listening gives +4.4 points balanced
top-10 accuracy over 50 words (24/28 subjects improved; chance 20%), more than supervised fine-tuning on the same
5 minutes (+2.7); the same map on randomly paired windows lowers accuracy (-2.9). With 10 minutes, alignment plus
fine-tuning reaches 32.0%. Absolute accuracy remains low. Negative results are reported too. Every number and the
command that reproduces it: `reports/results.md`.

**Paper (preprint, not peer reviewed):** [drafts/paper/main.pdf](drafts/paper/main.pdf)

- `reports/phase0.md` — novelty, data, memory analysis, GO/STOP
- `reports/results.md` — every reported number and the command that reproduces it
- `scripts/kaggle_run.py kaggle/<job>` — run a GPU job on Kaggle and fetch its outputs

Setup: `pip install -r requirements.txt && git config core.hooksPath .githooks && pytest -q tests`
