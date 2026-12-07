"""End-to-end smoke test of kaggle/xsub/xsub.py on synthetic MEG where each word type has its own spatial pattern."""
import json, os, subprocess, sys
from pathlib import Path

import h5py, numpy as np

ROOT = Path(__file__).resolve().parent.parent


def make_recording(root, sub, task, run, words, patterns, rng):
    n = 50 * (len(words) + 6)
    x = rng.normal(0, 1, (306, n)).astype(np.float32)
    rows = ["idx\twavile\tkind\tsegment\tsentenceidx\twordidx\tphonemeidx\ttimemeg\ttimeds\ttimechapter\ttimesentence\tduration"]
    for i, w in enumerate(words):
        t = 2.0 + i
        x[:, int(t * 50):int(t * 50) + 25] += 3 * patterns[w][:, None]
        rows.append(f"{i}\tseg\tword\t{w}\t{i // 6}\t{i % 6}\t\t{t}\t{t}\t0\t0\t0.2")
    (root / "cache").mkdir(parents=True, exist_ok=True)
    with h5py.File(root / "cache" / f"sub-{sub}_ses-1_task-{task}_run-{run}_preproc-abc.h5", "w") as f:
        f["data"] = x * 1e-12
    ev = root / "LibriBrain" / "serialized" / task / "derivatives" / "events"
    ev.mkdir(parents=True, exist_ok=True)
    (ev / f"sub-{sub}_ses-1_task-{task}_run-{run}_events.tsv").write_text("\n".join(rows) + "\n")


def test_xsub_smoke(tmp_path):
    rng = np.random.default_rng(0)
    types = [f"w{i}" for i in range(12)]
    patterns = {w: rng.normal(0, 1, 306).astype(np.float32) for w in types + ["newword1", "newword2"]}
    for run in range(1, 5):
        make_recording(tmp_path / "a", 0, "Sherlock2", run, list(rng.choice(types, 120)), patterns, rng)
    shared = [list(rng.choice(types + ["newword1", "newword2"], 150)) for _ in (1, 2)]  # same "book" for everyone
    for sub in (0, 1, 5):
        for run in (1, 2):
            make_recording(tmp_path / "b", sub, "Sherlock1", run, shared[run - 1], patterns, rng)
    env = dict(os.environ, XSUB_INPUT=str(tmp_path), XSUB_OUT=str(tmp_path), XSUB_SMOKE="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, str(ROOT / "kaggle" / "xsub" / "xsub.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads((tmp_path / "xsub_result.json").read_text())
    assert res["test_subjects"] == ["sub5"] and res["data"]["unseen_types"] == 2
    assert [(r["seed"], r["mode"]) for r in res["runs"]] == [(0, "sentence"), (0, "single"), (0, "multi1"), (0, "timing"), (1, "single")]
    for r in res["runs"]:
        top = r["per_subject"]["sub5"]["top5"]
        assert 0 <= top["bal_top10"] <= 1 and top["chance_top10"] == 1.0
        assert set(r["controls_test_subjects"]) == {"shift", "jitter", "noise"}
        agg = r["per_subject"]["sub5"]
        assert agg["agg2"]["n_groups"] <= agg["agg1"]["n_groups"] // 2 + 12 and 0 <= agg["agg2"]["bal_top1"] <= 1
    cal = res["runs"][1]["calibration"]
    assert set(cal["summary_test_subjects"]) == {"zero", "bn_k1", "input_k1", "full_k1", "align_k1", "alignfull_k1", "alignshuf_k1", "coral_k1", "procrustes_k1", "alignid_k1", "alignemb_k1"}
    al = cal["per_subject"]["sub5"]["align_s0_lr0.1_k1"]
    assert al["n_aligned_words"] >= 50 and al["onset_interval_mismatch_s"] == 0
    assert "input_s3_lr0.001_k1" in cal["per_subject"]["sub5"] and cal["per_subject"]["sub5"]["text_overlap_5gram"] < 0.5
    assert set(res["runs"][2]["calibration"]["summary_test_subjects"]) == {"zero", "bn_k1"}
    ens = res["ensembles"]["single"]
    assert ens["tags"] == ["seed0_single", "seed1_single"] and "align_k1" in ens["per_subject"]["sub5"]
    assert (tmp_path / "model_seed0_single.pt").exists() and (tmp_path / "eval_embeddings_seed0_sentence.pt").exists()
    env["XSUB_FROM_MODELS"] = str(tmp_path)  # v11 round-trip study on the checkpoints just written
    r = subprocess.run([sys.executable, str(ROOT / "kaggle" / "xsub" / "xsub.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    rt = json.loads((tmp_path / "xsub_result.json").read_text())["runs"]
    assert [(x["seed"], x["mode"]) for x in rt] == [(0, "single"), (0, "multi1"), (1, "single")]
    row = rt[0]["per_subject"]["sub5"]
    assert set(row) == {"zero", "align", "plainft", "augft", "augother", "sub0_roundtrip", "n_cal_words"}
    assert 0 <= row["augft"]["top5"] <= 1 and "top5" in rt[0]["sub0_raw"]
    code = (ROOT / "kaggle" / "xsub" / "xsub.py").read_text().replace('STUDY = "roundtrip"', 'STUDY = "outcal"')
    (tmp_path / "xsub_outcal.py").write_text(code)
    r = subprocess.run([sys.executable, str(tmp_path / "xsub_outcal.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    oc = json.loads((tmp_path / "xsub_result.json").read_text())["runs"][0]["per_subject"]["sub5"]
    assert set(oc) == {f"{b}{v}" for b in ("zero", "align") for v in ("", "_center", "_csls", "_center_csls")}
    assert all(0 <= x["top5"] <= 1 for x in oc.values())
    (tmp_path / "xsub_maps.py").write_text(code.replace('STUDY = "outcal"', 'STUDY = "maps"'))
    r = subprocess.run([sys.executable, str(tmp_path / "xsub_maps.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    mp = json.loads((tmp_path / "xsub_result.json").read_text())["runs"][0]["per_subject"]["sub5"]
    assert {"zero", "ridge_l0.1", "lag2_l1", "lag5_l1", "rank64_l0.1"} <= set(mp) and 0 <= mp["lag2_l1"]["top5"] <= 1
    (tmp_path / "xsub_maps2.py").write_text(code.replace('STUDY = "outcal"', 'STUDY = "maps"').replace("MAP_SET = 1", "MAP_SET = 2"))
    r = subprocess.run([sys.executable, str(tmp_path / "xsub_maps2.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    mp = json.loads((tmp_path / "xsub_result.json").read_text())["runs"][0]["per_subject"]["sub5"]
    assert {"lag5shuf_l1", "lag5_l10", "lag10_l1", "lag10_l10"} <= set(mp)
    (tmp_path / "xsub_maps4.py").write_text(code.replace('STUDY = "outcal"', 'STUDY = "maps"').replace("MAP_SET = 1", "MAP_SET = 4"))
    r = subprocess.run([sys.executable, str(tmp_path / "xsub_maps4.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    mp = json.loads((tmp_path / "xsub_result.json").read_text())["runs"][0]["per_subject"]
    assert {"lag5_l1", "lag5grp_l1", "lag5ref_l1"} <= set(mp["sub5"]) and mp["sub5"]["n_refs"] == 1 and mp["sub1"]["n_refs"] == 0
    assert mp["sub1"]["lag5grp_l1"] == mp["sub1"]["lag5ref_l1"] == mp["sub1"]["lag5_l1"]  # no reference -> plain target
    (tmp_path / "xsub_maps5.py").write_text(code.replace('STUDY = "outcal"', 'STUDY = "maps"').replace("MAP_SET = 1", "MAP_SET = 5"))
    r = subprocess.run([sys.executable, str(tmp_path / "xsub_maps5.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    mp = json.loads((tmp_path / "xsub_result.json").read_text())["runs"][0]["per_subject"]["sub5"]
    assert {"ft", "ridge_l0.1", "ridgeft_l0.1", "lag5_l1", "lag5ft_l1"} <= set(mp) and 0 <= mp["lag5ft_l1"]["top5"] <= 1
    (tmp_path / "xsub_maps6.py").write_text(code.replace('STUDY = "outcal"', 'STUDY = "maps"').replace("MAP_SET = 1", "MAP_SET = 6"))
    r = subprocess.run([sys.executable, str(tmp_path / "xsub_maps6.py")], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    mp = json.loads((tmp_path / "xsub_result.json").read_text())["runs"][0]["per_subject"]["sub5"]
    assert {"ft", "lag5_l1", "lag5ft_l1", "lag5ftfrz_l1", "ridgeftfrz_l0.1"} <= set(mp)
