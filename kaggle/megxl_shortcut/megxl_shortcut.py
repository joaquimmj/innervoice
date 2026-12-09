"""Does MEG-XL's word decoder use the overlapping-window timing shortcut?

MEG-XL builds each 150 s input by concatenating the 3 s windows (onset -0.5 s .. +2.5 s) of 50 consecutive words.
Consecutive words are ~0.3 s apart, so neighbouring windows share most of their samples, shifted by the true
inter-word interval, and the encoder attends across all windows. arXiv 2609.40359 showed that this structure alone
(a synthetic signal with no brain information) reproduces most of the gain of jointly decoding words with the
d'Ascoli et al. decoder; MEG-XL itself was not tested there, and MEG-XL's own noise baseline replaces each input with
independent noise (no shared samples), so it cannot detect this shortcut.

Two factors, everything else is MEG-XL's code at the pinned commit (same patches as kaggle/finetune):
  SIGNAL = "real"  : MEG
           "synth" : a continuous AR(1) noise stream per recording, read at the true word windows (no brain data;
                     neighbouring windows share samples exactly as MEG windows do)
  ORDER  = "adjacent" : MEG-XL's grouping (50 consecutive words)
           "shuffled" : 50 words drawn at random from the same recording, no two windows overlapping in time
Session split (train ses-1..8, val ses-9, test ses-10 of every Sherlock book): no stimulus or sample is shared
between splits, so the shuffled grouping cannot leak test samples into training.
"""
import glob, inspect, json, os, subprocess, sys, time, zlib

SIGNAL = "synth"
ORDER = "adjacent"
TRAIN_PCT = 0.05
EPOCHS = 2
EVAL_MAX = 150  # val/test segments (50 words each), fixed random subset; 0 = all
SEED = 42
TASKS = None  # training books of sub-0 (None = all); the cross-subject run excludes Sherlock1, the test book
XSUB_SUBJECTS = []  # new subjects evaluated after training on Sherlock1 ses-12 (needs SIGNAL="real")
CAL_MIN, LAM = 10, 0.1  # minutes of the new subject's ses-11 used for the label-free ridge map, ridge strength
LAG_L, LAG_LAM = 5, 1.0  # lagged map: +-100 ms at 50 Hz, ridge strength; the setting selected in kaggle/xsub (phase3 §8)
XSUB_ARMS = ["zero", "align", "alignshuf", "lag5", "lag5shuf"]  # decoded on ses-12; each ≈ 4.7 min per subject on 2×T4
MEGXL_COMMIT = "97da04171d22e8fe4822cfeb3047a57ecf86b318"
W = "/kaggle/working"
os.environ["WANDB_MODE"] = "disabled"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytorch-lightning", "einops", "hydra-core", "omegaconf",
                "wandb", "mne", "h5py", "sentencepiece"], check=True)
src = "/tmp/MEG-XL"
if not os.path.isdir(src):
    subprocess.run(["git", "clone", "-q", "https://github.com/neural-processing-lab/MEG-XL.git", src], check=True)
    subprocess.run(["git", "-C", src, "checkout", "-q", MEGXL_COMMIT], check=True)
sys.path.insert(0, src)
os.chdir(src)

import numpy as np
import torch
from scipy.signal import lfilter
from huggingface_hub import hf_hub_download
from hydra import compose, initialize_config_dir
import brainstorm.evaluate_criss_cross_word_classification as ev
from brainstorm.data.libribrain_word_aligned_dataset import LibriBrainWordAlignedDataset as DS

assert torch.cuda.device_count() >= 2, "needs 2 GPUs (T4 x2)"
roots = glob.glob("/kaggle/input/**/meg_sensors_information.json", recursive=True)
assert roots, "prep output not mounted (kernel_sources: innervoice-libribrain-prep)"
subjects_of = {os.path.dirname(r): {os.path.basename(p).split("_")[0] for p in
               glob.glob(f"{os.path.dirname(r)}/serialized/*/derivatives/serialised/*.h5")} for r in roots}
data_root = next(r for r, subs in subjects_of.items() if "sub-0" in subs)
cache_of = lambda root: os.path.join(os.path.dirname(root), "cache")
cache_dir = cache_of(data_root)
ckpt = hf_hub_download("pnpl/MEG-XL", "meg-xl-med-v2.ckpt", local_dir="/tmp/ckpt")


# --- hardware patches (identical to kaggle/finetune) ---
class TwoGpuExtractor(ev.CrissCrossWordEmbeddingExtractor):
    def to(self, *a, **k):
        return super().to("cuda:1")

    def forward(self, features, subject_idx=None):
        with torch.autocast("cuda", enabled=False):  # fp32 head: fp16 overflows (see fp16 note below)
            return super().forward(features.float().to("cuda:1"), subject_idx).to(features.device)


ev.CrissCrossWordEmbeddingExtractor = TwoGpuExtractor


class Fp32SigLip(ev.SigLipLoss):
    def forward(self, a, b, *args, **kw):
        with torch.autocast("cuda", enabled=False):
            return super().forward(a.float(), b.float(), *args, **kw)


ev.SigLipLoss = Fp32SigLip


def load_criss_cross_model(path, tok, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    known = set(inspect.signature(ev.CrissCrossTransformerModule.__init__).parameters)
    model = ev.CrissCrossTransformerModule(tokenizer=tok, **{k: v for k, v in ck["hyper_parameters"].items() if k in known})
    sd = {k: v for k, v in ck["state_dict"].items() if "rope_embedding_layer.rotate" not in k}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert not unexpected and all("rope" in k or k.startswith("tokenizer") for k in missing), (missing, unexpected)
    return model.to(device).eval()


ev.load_criss_cross_model = load_criss_cross_model
_DL = ev.DataLoader
if EVAL_MAX:
    def capped_loader(dataset, *a, shuffle=False, **k):
        if not shuffle and len(dataset) > EVAL_MAX:
            idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(SEED))[:EVAL_MAX]
            dataset = torch.utils.data.Subset(dataset, sorted(idx.tolist()))
        return _DL(dataset, *a, shuffle=shuffle, **k)
    ev.DataLoader = capped_loader
# fp16 instead of their bf16 autocast: bf16 attention crashes on T4 ("unspecified launch failure"), fp16 ran in
# Phase 1. Dynamic loss scaling on the gradient only (logged loss values are unchanged); overflow -> step skipped.
_autocast, _clip, scale = torch.autocast, torch.nn.utils.clip_grad_norm_, dict(s=2.0 ** 12, good=0, skipped=0)


class ScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * scale["s"]


def unscale_and_clip(params, max_norm, *a, **k):
    params = [p for p in params if p.grad is not None]
    for p in params:
        p.grad.div_(scale["s"])
    if not all(torch.isfinite(p.grad).all() for p in params):
        for p in params:
            p.grad = None  # AdamW skips parameters without gradient
        scale.update(s=scale["s"] / 2, good=0, skipped=scale["skipped"] + 1)
        return torch.tensor(float("inf"))
    scale["good"] += 1
    if scale["good"] % 200 == 0:
        scale["s"] = min(scale["s"] * 2, 2.0 ** 16)
    return _clip(params, max_norm, *a, **k)


torch.nn.utils.clip_grad_norm_ = unscale_and_clip
_step, step_times = ev.training_step, []
def timed_step(*a, **k):
    torch.cuda.synchronize(); t = time.time()
    torch.autocast = lambda device_type, dtype=None, **kw: _autocast(
        device_type, dtype=torch.float16 if dtype == torch.bfloat16 else dtype, **kw)
    try:
        loss, *rest = _step(*a, **k)
    finally:
        torch.autocast = _autocast
    if loss.requires_grad:
        loss = ScaleGrad.apply(loss)
        torch.cuda.synchronize(); step_times.append(time.time() - t)
    return (loss, *rest)
ev.training_step = timed_step


# --- factor 1: synthetic signal at the true word windows ---
class SynthData:
    """Deterministic AR(1) noise stream with the recording's shape; any [:, a:b] read returns the same samples."""
    B = 2500

    def __init__(self, shape, seed):
        self.shape, self.seed = shape, seed

    def _block(self, i):
        w = np.random.default_rng([self.seed, i]).standard_normal((self.shape[0], self.B + 200))
        return lfilter([1.0], [1.0, -0.9], w, axis=1)[:, 200:].astype(np.float32)  # 200-sample burn-in: stationary

    def __getitem__(self, key):
        rows, cols = key
        a, b = cols.start, cols.stop
        x = np.concatenate([self._block(i) for i in range(a // self.B, (b - 1) // self.B + 1)], axis=1)
        return x[rows, a - (a // self.B) * self.B: b - (a // self.B) * self.B]


class SynthH5:
    def __init__(self, h, seed):
        self.h, self.attrs, self.data = h, h.attrs, SynthData(h["data"].shape, seed)

    def __getitem__(self, k):
        return self.data if k == "data" else self.h[k]

    def close(self):
        self.h.close()


if SIGNAL == "synth":
    _open = DS._open_file_handles
    def synth_handles(self):
        _open(self)
        self.file_handles = [SynthH5(h, zlib.crc32(str(r.get("raw_path", i)).encode()))
                             for i, (h, r) in enumerate(zip(self.file_handles, self.recordings))]
    DS._open_file_handles = synth_handles
else:
    assert SIGNAL == "real"


# --- factor 2: shuffled, non-overlapping groups ---
def shuffled_groups(self, events_df, recording_duration):
    words = []
    for _, row in events_df.iterrows():  # same filters as MEG-XL's _build_word_groups
        value = str(row["value"]).strip().lower()
        start = row["onset"] + self.window_onset_offset
        if value == "silence" or start < 0 or start + self.subsegment_duration > recording_duration:
            continue
        words.append(dict(word=value, onset=row["onset"], window_start=start, window_end=start + self.subsegment_duration))
    groups, cur = [], []
    for i in np.random.default_rng([SEED, len(words)]).permutation(len(words)):
        w = words[i]
        # shortcut: a word whose window overlaps one already in the group is dropped (a few %), fine for a control
        if any(abs(w["onset"] - o["onset"]) < self.subsegment_duration for o in cur):
            continue
        cur.append({**w, "subsegment_idx": len(cur)})
        if len(cur) == self.words_per_segment:
            groups.append(cur); cur = []
    if self.allow_incomplete_segments and cur:
        groups.append(cur)
    return groups


if ORDER == "shuffled":
    DS._build_word_groups = shuffled_groups
else:
    assert ORDER == "adjacent"

ses = lambda r: "[" + ",".join(f"ses-{i}" for i in r) + "]"
with initialize_config_dir(config_dir=f"{src}/configs", version_base=None):
    cfg = compose("eval_criss_cross_word_classification_libribrain", overrides=[
        f"model.criss_cross_checkpoint={ckpt}", "model.use_gradient_checkpointing=true",
        f"data.root={data_root}", f"data.cache_dir={cache_dir}", "data.use_hashed_split=false",
        f"data.train_sessions={ses(range(1, 9))}", f"data.val_sessions={ses([9])}", f"data.test_sessions={ses([10])}",
        f"data.train_pct={TRAIN_PCT}", f"training.num_epochs={EPOCHS}", "training.num_workers=3",
        f"seed={SEED}", f"logging.save_dir={W}/run", "t5.cache_dir=/tmp/t5_cache"]
        + ([f"data.tasks=[{','.join(TASKS)}]"] if TASKS else []))
held = {}
_tae = ev.train_and_evaluate
def keep_models(model, mlp, *a, **k):  # keep handles on the trained modules for the cross-subject evaluation
    held.update(model=model, mlp=mlp)
    return _tae(model, mlp, *a, **k)
ev.train_and_evaluate = keep_models

t0 = time.time()
metrics = ev.main.__wrapped__(cfg)
out = dict(signal=SIGNAL, order=ORDER, train_pct=TRAIN_PCT, epochs=EPOCHS, eval_max=EVAL_MAX, seed=SEED,
           megxl_commit=MEGXL_COMMIT, hours=round((time.time() - t0) / 3600, 2),
           fwd_step_s_median=round(sorted(step_times)[len(step_times) // 2], 2) if step_times else None,
           train_steps=len(step_times), fp16_skipped_steps=scale["skipped"], final_loss_scale=scale["s"], peak_GiB=[round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(2)],
           test_metrics_at_best_val={k: float(v) for k, v in (metrics or {}).items()})


# --- cross-subject evaluation: zero-shot vs label-free ridge alignment to sub-0 (same recipe as kaggle/xsub) ---
def make_ds(root, subjects, sessions, wps):
    return DS(data_root=root, subjects=subjects, sessions=sessions, tasks=["Sherlock1"], segment_length=3.0 * wps,
              subsegment_duration=3.0, words_per_segment=wps, window_onset_offset=-0.5, cache_dir=cache_of(root),
              max_channel_dim=306, allow_incomplete_segments=True)


def zdata(h):
    assert h.attrs["sample_freq"] == 50, "cache expected at 50 Hz"
    x = h["data"][:].astype(np.float64)
    q75, q50, q25 = np.percentile(x, [75, 50, 25], axis=1, keepdims=True)
    return np.clip((x - q50) / np.maximum(q75 - q25, 1e-30), -10, 10)  # per-recording, label-free


def timeline(ds, i):  # (word, first window sample) in temporal order; single-word groups, so shuffling is harmless
    return sorted(((g[0]["word"], int(round(g[0]["window_start"] * 50))) for g in ds.word_groups[i]), key=lambda t: t[1])


class ArrayH5:
    def __init__(self, h, x):
        self.h, self.attrs, self.x = h, h.attrs, x

    def __getitem__(self, k):
        return self.x if k == "data" else self.h[k]

    def close(self):
        self.h.close()


@torch.no_grad()
def decode(ds, model, mlp):
    out = []
    for i in range(len(ds)):
        s = ds[i]
        xyz = s["sensor_xyzdir"][None].cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            f = model(s["meg"][None].cuda(), xyz[..., :3], xyz[..., 3:], s["sensor_types"][None].cuda(),
                      s["sensor_mask"][None].cuda(), apply_mask=False)["features"]
        for w, b in zip(s["words"], s["subsegment_boundaries"]):
            a, e = ev.map_raw_to_encoded_timesteps(b["start_sample"], b["end_sample"])
            out.append((w, mlp(f[0, :, a:e, :]).float().cpu()))
    return out


def balanced_topk(dec, words, cand, k):
    rows = [(words.index(w), z) for w, z in dec if w in words]
    y = torch.tensor([r for r, _ in rows])
    z = torch.nn.functional.normalize(torch.stack([z for _, z in rows]), dim=-1)
    hit = ((z @ cand.T).topk(k, dim=-1).indices == y[:, None]).any(-1).float()
    return float(torch.stack([hit[y == c].mean() for c in y.unique()]).mean()), len(rows)


def lag_feats(x, L):
    """(B,306,T) -> (B,306*(2L+1),T), feature c*(2L+1)+k = x[c, t+k-L], zero padded (same layout as kaggle/xsub)."""
    T = x.shape[-1]
    xp = np.pad(x, ((0, 0), (0, 0), (L, L)))
    return np.stack([xp[:, :, k:k + T] for k in range(2 * L + 1)], axis=2).reshape(x.shape[0], -1, T)


def fit_maps(Xn, targets, lam, L):
    """Label-free ridge maps new subject -> sub-0 on paired windows, one per target array (same source windows, so the
    source covariance is computed once); L > 0 adds +-L samples of lags. Returns {name: (306, 306, 2L+1)}.
    Covariances by matrix products (BLAS): np.einsum here is ~80x slower at 306*(2L+1) features."""
    d = 306 * (2 * L + 1)
    cxx, cyx = np.zeros((d, d)), {k: np.zeros((306, d)) for k in targets}
    for b in range(0, len(Xn), 64):
        xs = lag_feats(Xn[b:b + 64], L).transpose(1, 0, 2).reshape(d, -1)
        cxx += xs @ xs.T
        for k, X0 in targets.items():
            cyx[k] += X0[b:b + 64].transpose(1, 0, 2).reshape(306, -1) @ xs.T
    inv = np.linalg.inv(cxx + lam * np.trace(cxx) / d * np.eye(d))
    return {k: (c @ inv).reshape(306, 306, 2 * L + 1) for k, c in cyx.items()}


def apply_map(Wm, x):
    """y[:, t] = sum_k Wm[:, :, k] @ x[:, t+k-L] on a whole (306, T) recording."""
    L, T = Wm.shape[-1] // 2, x.shape[-1]
    xp = np.pad(x, ((0, 0), (L, L)))
    return sum(Wm[:, :, k] @ xp[:, k:k + T] for k in range(2 * L + 1))


_r = np.random.default_rng(0)  # self-check: applying the map to a recording = the map on its lagged features
_x, _w = _r.normal(size=(1, 306, 9)), _r.normal(size=(306, 306 * 3))
assert np.allclose(apply_map(_w.reshape(306, 306, 3), _x[0]), (_w @ lag_feats(_x, 1)[0]))


def xsub_eval():
    assert SIGNAL == "real"
    model, mlp = held["model"].eval(), held["mlp"].eval()
    ck = torch.load(f"{W}/run/checkpoint_best.pt", map_location="cpu", weights_only=False)
    ev._load_model_state_dict(model, ck["criss_cross_state_dict"]); mlp.load_state_dict(ck["word_mlp_state_dict"])
    npz = np.load(f"{W}/run/target_embeddings.npz")
    vocab, emb = [str(w) for w in npz["words"]], torch.tensor(npz["target_embeddings"])
    ref_ds = make_ds(data_root, ["sub-0"], None, 1)  # sub-0's recordings of the shared book: alignment target only
    index, ref_x = {}, [zdata(h) for h in ref_ds.file_handles]
    for i in range(len(ref_ds.recordings)):
        tl = timeline(ref_ds, i)
        for j in range(len(tl) - 5):
            key = tuple(w for w, _ in tl[j:j + 6])
            index[key] = None if key in index else (i, tl[j][1])
    res = dict(n_vocab=len(vocab), per_subject={})
    for k in XSUB_SUBJECTS:
        sub, root = f"sub-{k}", next(r for r, subs in subjects_of.items() if f"sub-{k}" in subs)
        cal = make_ds(root, [sub], ["ses-11"], 1)
        xc, tl = zdata(cal.file_handles[0]), timeline(cal, 0)
        pairs = [(s0, index[key]) for j, (_, s0) in enumerate(tl[:-5]) if s0 < CAL_MIN * 60 * 50
                 and (key := tuple(w for w, _ in tl[j:j + 6])) in index and index[key]]
        Xn = np.stack([xc[:, s:s + 150] for s, _ in pairs])
        X0 = np.stack([ref_x[i][:, s:s + 150] for _, (i, s) in pairs])
        X0s = X0[np.random.default_rng(7).permutation(len(X0))]  # control: same windows, random pairing
        m0, mL = fit_maps(Xn, {"": X0, "shuf": X0s}, LAM, 0), fit_maps(Xn, {"": X0, "shuf": X0s}, LAG_LAM, LAG_L)
        maps = {"align": m0[""], "alignshuf": m0["shuf"], "lag5": mL[""], "lag5shuf": mL["shuf"]}
        test = make_ds(root, [sub], ["ses-12"], 50)
        raw, xt = test.file_handles[0], zdata(test.file_handles[0])
        row = dict(n_pairs=len(pairs))
        for name, Wm in [("zero", None)] + list(maps.items()):
            if name not in XSUB_ARMS:
                continue
            test.file_handles[0] = raw if Wm is None else ArrayH5(raw, apply_map(Wm, xt).astype(np.float32))
            dec = decode(test, model, mlp)
            for n in (50, 250):
                cand = torch.nn.functional.normalize(emb[:n], dim=-1)
                row[f"{name}_top10_{n}"], row[f"{name}_n_{n}"] = balanced_topk(dec, vocab[:n], cand, 10)
        test.file_handles[0] = raw
        res["per_subject"][sub] = row
        print(sub, row, flush=True)
        json.dump(res, open(f"{W}/xsub_partial.json", "w"), indent=1)
    return res


if XSUB_SUBJECTS:
    out["xsub"] = xsub_eval()
json.dump(out, open(f"{W}/shortcut_result.json", "w"), indent=1)
print(json.dumps(out, indent=1))
for p in glob.glob(f"{W}/run/**/*", recursive=True):  # drop checkpoints (GBs), keep logs/metrics
    if os.path.isfile(p) and os.path.getsize(p) > 50 * 2**20:
        os.remove(p)
