# Running an innervoice job from your own Kaggle account

For friends who take part in the project by running experiments themselves. Each person uses **only their own Kaggle
account**, on their own machine; nobody shares a key or a password, and nobody else's key is ever needed.
Contributors are thanked in the paper's acknowledgements if they agree to be named.

## Once
1. Joaquim adds you as a collaborator (viewer) on his private data kernels:
   `joaquimmanjijung/innervoice-libribrain-prep` and `joaquimmanjijung/innervoice-libribrain2-prep`
   (LibriBrain, CC-BY-NC-4.0: non-commercial use only).
2. On your machine: `git clone https://github.com/joaquimmj/innervoice && cd innervoice && pip install kaggle`
3. Your own Kaggle API key: kaggle.com → Settings → API → Create New Token. Keep it in your own environment
   (`export KAGGLE_USERNAME=<you> KAGGLE_KEY=<your key>`); never send it to anyone, never commit it.
4. Your Kaggle account needs phone verification to use GPUs.

## Running your assigned job
- `git checkout 089b325` (the commit that adds XSUB_ARMS) — the result must come from that exact code; earlier
  commits have a slow lagged-map step that can push a run past Kaggle's 12 h limit.
- Copy the command from the table below and run it. It pushes a private kernel to **your** account and returns.
- On the kernel's page (kaggle.com/code/<you>/<slug>) → Share → add `joaquimmanjijung` as a collaborator (viewer),
  so the outputs can be fetched for analysis. Nothing else is needed from you.
- One GPU job at a time per account; a job uses your weekly GPU quota (≈ 30 h/week, shown on kaggle.com).

## Assignments (GPU, ≈ hours each, measured on the seed-44 run)
| Study | Slug | Seed | Settings | ≈ h | Who |
|---|---|---|---|---|---|
| §8h | innervoice-megxl-xsub-s44 | 44 | TRAIN_PCT=0.15, all arms | 6.9 | Joaquim (done) |
| §8h | innervoice-megxl-xsub-s42 | 42 | TRAIN_PCT=0.15, ARMS=["align","lag5","lag5shuf"] | 6.1 | Joaquim (done) |
| §8h | innervoice-megxl-xsub-s43 | 43 | TRAIN_PCT=0.15, ARMS=["align","lag5","lag5shuf"] | 6.5 | Joaquim (done) |
| §8i | innervoice-megxl-p35-s42 | 42 | TRAIN_PCT=0.35, ARMS=["zero","align","lag5"] | 9.9 | Joaquim (done) |
| §8i | innervoice-megxl-p35-s43 | 43 | TRAIN_PCT=0.35, ARMS=["zero","align","lag5"] | 10 | |
| §8i | innervoice-megxl-p35-s44 | 44 | TRAIN_PCT=0.35, ARMS=["zero","align","lag5"] | 10 | |

Command (replace SLUG, SEED, PCT, ARMS by the row's values; from the commit given above):
```bash
python3 scripts/kaggle_run.py kaggle/megxl_shortcut --slug SLUG --set SIGNAL='"real"' --set ORDER='"shuffled"' --set SEED=SEED --set TRAIN_PCT=PCT --set EPOCHS=2 --set 'TASKS=["Sherlock2","Sherlock3","Sherlock4","Sherlock5","Sherlock6","Sherlock7"]' --set 'XSUB_SUBJECTS=[5,6,7,8,9,10,11,12]' --set 'XSUB_ARMS=ARMS' --no-wait
```
Order: start the first §8i row alone and wait until it finishes, to check the 8 h estimate stays under Kaggle's 12 h
session limit; then the others can run in parallel on different accounts.
