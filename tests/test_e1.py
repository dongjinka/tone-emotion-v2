"""추가 실험 E1 (docs/design.md 13.1): 평가 문장 선택, 단일 거름 지점과 누수 방지, v2 동작 불변, 모델 A만과 조각 실행,
원격 작업 e1, scripts/eval_e1.py의 관문과 공동 bootstrap과 덮어쓰기 거부.

전체 캐시가 필요한 검사는 LOGMEL_CACHE_DIR(없으면 outputs/cache/logmel/)에 캐시가 있을 때만 돈다.
"""
import ast
import copy
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

import src.train as T
import test_final_cv as TF
import test_remote_scripts as RS
from src.audio_features import LeakageError, LogMelCache, clip_list_sha256, compute_norm_stats, load_norm_stats
from src.batch_sampler import build_batch_plan, make_cells, plan_file_names
from src.config import REPO, load_config, repo_path, sha256_file
from src.dataset import CremaLogMelDataset, ManifestError, load_fold, load_folds, load_manifest
from src.eval_stats import POOLED_METRICS, bootstrap_indices, cm_metrics, resample_counts
from test_remote_scripts import remote  # noqa: F401  (fixture)
from test_train import fstring_311_problems

E1_CFG_PATH = REPO / "configs" / "e1_p1.yaml"
V2_CFG_PATH = REPO / "configs" / "v2_p1.yaml"
E1_SCRIPT = REPO / "scripts" / "e1" / "remote_e1.sh"
HELD_CODES = ["IOM", "IWW", "TSI"]
# v2 설정 파일은 고정이다 (E1 작업 전 값. docs/results.md의 v2 결과가 이 설정으로 나왔다)
V2_CONFIG_SHA256 = {"v2_p1.yaml": "bd4a7c2ef9621dc7619b058e702b49a50ede7e608215c405d169886c54e9df9d",
                    "v2_p2.yaml": "56183c2b84763f08268ae1445e91c49076860b718df6a764edf8367ee168dcca"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"e1_tools_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = load_script("eval_e1")
FC, RP = TF.FC, TF.RP


@pytest.fixture(scope="module")
def e1cfg():
    return load_config(E1_CFG_PATH)


@pytest.fixture(scope="module")
def e1m(e1cfg):
    return load_manifest(e1cfg)


@pytest.fixture(scope="module")
def e1folds(e1cfg, e1m):
    return {f.fold_id: f for f in load_folds(e1cfg, e1m)}


def sentence_codes():
    with open(repo_path("manifests/crema_voice_perceived_manifest.csv"), newline="", encoding="utf-8") as fp:
        return {r["clip_id"]: r["sentence_code"] for r in csv.DictReader(fp)}


def real_cache_dir():
    d = Path(os.environ.get("LOGMEL_CACHE_DIR") or REPO / "outputs" / "cache" / "logmel")
    return d if (d / "meta.json").is_file() else None


# ---------- 평가 문장 선택 ----------
def test_held_out_codes_positions_and_counts(e1cfg, e1m):
    codes = sentence_codes()
    srt = sorted(set(codes.values()))
    assert len(srt) == 12 and [srt[i] for i in (2, 6, 10)] == HELD_CODES
    assert e1m.clip_filter["held_out_codes"] == HELD_CODES and e1m.clip_filter["sentence_positions"] == [2, 6, 10]
    assert e1m.clip_filter["sentence_codes_sorted"] == srt
    assert e1m.held_out == frozenset(c for c, s in codes.items() if s in HELD_CODES)
    assert len(e1m.held_out) == 1492 and len(e1m.clip_ids) - len(e1m.held_out) == 5291
    v2 = load_manifest(load_config(V2_CFG_PATH))
    assert v2.held_out == frozenset() and v2.clip_filter is None
    assert v2.clip_ids == e1m.clip_ids and v2.sha256 == e1m.sha256 and v2.label == e1m.label


@pytest.mark.parametrize("change", [{"held_out_codes": ["IOM", "IWW", "WSI"]}, {"sentence_positions": [2, 6, 12]},
                                    {"n_held_out_clips": 1491}, {"n_kept_clips": 5292}, {"n_sentence_codes": 11},
                                    {"sentence_positions": [2, 2, 10]}])
def test_held_out_rule_mismatch_refuses(e1cfg, change):
    c = copy.deepcopy(e1cfg)
    c["e1"].update(change)
    with pytest.raises(ManifestError):
        load_manifest(c)


def test_e1_config_is_v2_p1_plus_e1_section():
    """E1 설정은 v2_p1과 e1 절, batch plan 위치, 정규화 통계 위치만 다르다 (그 밖의 학습 값은 같다)."""
    e1 = yaml.safe_load(E1_CFG_PATH.read_text(encoding="utf-8"))
    v2 = yaml.safe_load(V2_CFG_PATH.read_text(encoding="utf-8"))
    sec = e1.pop("e1")
    assert sec["models"] == ["A"] and sec["held_out_codes"] == HELD_CODES
    assert e1["sampler"].pop("batch_plans_dir") == "manifests/batch_plans_e1"
    assert v2["sampler"].pop("batch_plans_dir") == "manifests/batch_plans"
    assert e1["cache"].pop("stage1_dir") == "outputs/stage1/e1" and v2["cache"].pop("stage1_dir") == "outputs/stage1"
    assert e1 == v2
    T.check_train_config(load_config(E1_CFG_PATH))


def test_v2_config_files_unchanged():
    for name, want in V2_CONFIG_SHA256.items():
        assert sha256_file(REPO / "configs" / name) == want, name
    assert "e1" not in load_config(V2_CFG_PATH) and "e1" not in load_config(REPO / "configs" / "v2_p2.yaml")


# ---------- 단일 거름 지점과 누수 방지 (실제 manifest) ----------
def test_train_val_lists_exclude_held_out_and_eval_sets_partition(e1m, e1folds):
    unseen = []
    for f, fold in e1folds.items():
        for role in ("train", "val", "test"):
            kept = e1m.clips_of(fold.speakers(role))
            held = e1m.held_out_of(fold.speakers(role))
            assert not set(kept) & e1m.held_out and set(held) <= e1m.held_out
            every = [c for c in e1m.clip_ids if e1m.speaker_of(c) in fold.speakers(role)]
            assert sorted(kept + held) == sorted(every)
        seen_ids, unseen_ids = EV.eval_clips(e1m, fold, "seen"), EV.eval_clips(e1m, fold, "unseen")
        assert all(e1m.speaker_of(c) in fold.train for c in seen_ids)
        assert all(e1m.speaker_of(c) in fold.test for c in unseen_ids)
        EV.check_eval_rows(seen_ids, fold, e1m, "seen")
        EV.check_eval_rows(unseen_ids, fold, e1m, "unseen")
        with pytest.raises(LeakageError):
            EV.check_eval_rows(unseen_ids[:1], fold, e1m, "seen")
        with pytest.raises(LeakageError):
            EV.check_eval_rows(e1m.clips_of(fold.test)[:1], fold, e1m, "unseen")  # 평가 문장이 아니다
        unseen += unseen_ids
    assert sorted(unseen) == sorted(e1m.held_out)  # unseen에는 평가 문장 clip이 정확히 한 번씩


def test_real_e1_batch_plans_hold_only_e1_train_clips(e1cfg, e1m, e1folds):
    d = repo_path(e1cfg["sampler"]["batch_plans_dir"])
    names = sorted(p.name for p in d.iterdir() if not p.name.startswith("."))
    seeds = e1cfg["training"]["seeds"]
    assert names == sorted(n for f in e1folds for s in seeds for n in plan_file_names(f, s))
    for f, fold in e1folds.items():
        train = e1m.clips_of(fold.train)
        allowed = {i for i, c in enumerate(e1m.clip_ids) if c in set(train)}
        for s in seeds:
            npy, js = plan_file_names(f, s)
            arr = np.load(d / npy, allow_pickle=False)
            rows = set(np.unique(arr[arr >= 0]).tolist())
            assert rows <= allowed, (f, s)
            assert not {e1m.clip_ids[i] for i in rows} & e1m.held_out
            meta = json.loads((d / js).read_text(encoding="utf-8"))
            assert meta["clip_filter"] == e1m.clip_filter
            assert meta["train_clip_list_sha256"] == clip_list_sha256(train)
            assert meta["n_train_clips"] == len(train) and meta["epochs"] == e1cfg["sampler"]["plan_epochs"]


def test_real_e1_plan_recomputes_byte_identical(e1cfg, e1m, e1folds):
    d = repo_path(e1cfg["sampler"]["batch_plans_dir"])
    plan = build_batch_plan(e1cfg, e1m, e1folds[0], 2026)
    npy, js = plan_file_names(0, 2026)
    assert plan.data_bytes == (d / npy).read_bytes() and plan.meta_bytes == (d / js).read_bytes()


def test_real_e1_norm_stats_cover_e1_train_clips_only(e1cfg, e1m, e1folds):
    p = repo_path(e1cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["clip_filter"] == e1m.clip_filter and doc["partial_cache"] is False
    v2 = {e["fold_id"]: e for e in json.loads((REPO / "outputs" / "stage1" / T.NORM_STATS_FILE)
                                             .read_text(encoding="utf-8"))["folds"]}
    assert "clip_filter" not in json.loads((REPO / "outputs" / "stage1" / T.NORM_STATS_FILE).read_text(encoding="utf-8"))
    for f, fold in e1folds.items():
        st = load_norm_stats(p, f)
        train = e1m.clips_of(fold.train)
        assert st.complete and st.clip_list_sha256 == clip_list_sha256(train) and st.n_clips == len(train)
        assert st.clip_list_sha256 != v2[f]["clip_list_sha256"]


def test_v2_plan_meta_has_no_clip_filter(cfg, real_manifest):
    d = repo_path(cfg["sampler"]["batch_plans_dir"])
    assert d.name == "batch_plans"
    for p in sorted(d.glob("*.json")):
        assert "clip_filter" not in json.loads(p.read_text(encoding="utf-8")), p.name
    fold = load_fold(cfg, 0, real_manifest)
    plan = build_batch_plan(cfg, real_manifest, fold, 2026, epochs=2)
    assert "clip_filter" not in plan.meta  # e1 절이 없으면 meta 모양이 v2 그대로다


# ---------- 단일 거름 지점과 누수 방지 (합성) ----------
class E1World:
    """conftest의 합성 세계에 문장 코드 S0~S5(화자마다 clip 순서)를 붙인 manifest와 그 캐시. 평가 문장은 S1, S4."""

    def __init__(self, root, cfg, array_cache):
        from conftest import SynthWorld
        (root / "base").mkdir()
        base = SynthWorld(root / "base", cfg)
        rows = list(csv.reader(open(base.manifest_path, newline="", encoding="utf-8")))
        for r in rows[1:]:
            r[7] = f"S{int(r[0].rsplit('_', 1)[1])}"
        self.manifest_path = root / "manifest_e1.csv"
        with open(self.manifest_path, "w", newline="", encoding="utf-8") as fp:
            csv.writer(fp, lineterminator="\n").writerows(rows)
        self.cfg = copy.deepcopy(cfg)
        self.cfg["e1"] = {"sentence_positions": [1, 4], "held_out_codes": ["S1", "S4"], "n_sentence_codes": 6,
                          "n_held_out_clips": 12, "n_kept_clips": 24, "models": ["A"]}
        self.m = load_manifest(self.cfg, path=self.manifest_path, verify_meta=False)
        self.plain = load_manifest(cfg, path=self.manifest_path, verify_meta=False)
        self.folds = {f: load_fold(self.cfg, f, self.m, folds_dir=base.folds_dir, verify_meta=False)
                      for f in base.FOLDS}
        cdir = root / "cache_e1"
        array_cache(cdir, cfg, self.m.sha256, [(c, base.arrays[c]) for c in self.m.clip_ids])
        self.cache = LogMelCache(cdir, cfg, self.m.sha256, verify_data=True)


@pytest.fixture
def e1w(tmp_path, cfg, array_cache):
    return E1World(tmp_path, cfg, array_cache)


def test_synthetic_filter_dataset_cells_and_stats(e1w):
    w, fold = e1w, e1w.folds[0]
    assert len(w.m.held_out) == 12 and all(c.endswith(("_01", "_04")) for c in w.m.held_out)
    st = compute_norm_stats(w.cache, fold, w.m)
    assert st.n_clips == 12 and st.complete  # train 화자 3명 x 평가 문장이 아닌 clip 4개
    st_plain = compute_norm_stats(w.cache, fold, w.plain)
    assert st_plain.n_clips == 18 and st_plain.clip_list_sha256 != st.clip_list_sha256
    held_train = w.m.held_out_of(fold.train)
    with pytest.raises(LeakageError, match="E1 평가 문장"):
        compute_norm_stats(w.cache, fold, w.m, held_train[:1])
    with pytest.raises(LeakageError, match="E1 평가 문장"):
        make_cells(w.m, fold, held_train[:1])
    assert not {r for rows in make_cells(w.m, fold, w.m.clips_of(fold.train)).values() for r in rows} \
        & {i for i, c in enumerate(w.m.clip_ids) if c in w.m.held_out}
    for role in ("train", "val"):
        ds = CremaLogMelDataset(w.cfg, fold, role, w.m, w.cache, st)
        assert ds.clip_ids == w.m.clips_of(fold.speakers(role)) and not set(ds.clip_ids) & w.m.held_out
        with pytest.raises(LeakageError, match="E1 평가 문장"):
            CremaLogMelDataset(w.cfg, fold, role, w.m, w.cache, st, clip_ids=w.m.held_out_of(fold.speakers(role))[:1])


def test_synthetic_eval_datasets_hold_only_eval_sentences(e1w):
    w, fold = e1w, e1w.folds[0]
    st = compute_norm_stats(w.cache, fold, w.m)
    for which, role in (("seen", "train"), ("unseen", "test")):
        ds = EV.eval_dataset(w.cfg, fold, which, w.m, w.cache, st)
        assert ds.clip_ids == w.m.held_out_of(fold.speakers(role)) and set(ds.clip_ids) <= w.m.held_out
        assert ds.role == role and ds.soft is None and ds[0]["x"].shape[0] == 1
    assert not w.m.held_out_of(fold.val)[0] in EV.eval_clips(w.m, fold, "seen") + EV.eval_clips(w.m, fold, "unseen")


def test_train_rejects_model_outside_e1_models(e1cfg, cfg):
    args = SimpleNamespace(fold=0, seed=2026, run_group="g", stop_after_epoch=None, smoke_steps=2, resume=False,
                           allow_commit_change=False, num_workers=None, model="B")
    with pytest.raises(T.RunError, match="e1.models"):
        T.check_args(args, e1cfg)
    T.check_args(SimpleNamespace(**{**vars(args), "model": "A"}), e1cfg)
    T.check_args(args, cfg)  # v2 설정은 B를 받는다


def test_train_data_refuses_held_out_in_train_or_val():
    src = (REPO / "src" / "train.py").read_text(encoding="utf-8")
    assert "self.manifest.held_out & (set(self.train_ds.clip_ids) | set(self.val_ds.clip_ids))" in src


# ---------- run_pair.py와 run_final_cv.py: 모델 A만, 조각 ----------
@pytest.fixture
def fcw(tmp_path, cfg, monkeypatch):
    real = T.resolve_device
    monkeypatch.setattr(T, "resolve_device",
                        lambda name: torch.device("cpu") if name.startswith("cuda:") else real(name))
    c = copy.deepcopy(cfg)
    c["training"].update(epochs=TF.EPOCHS, seeds=list(TF.SEEDS))
    c["sampler"]["plan_epochs"] = TF.EPOCHS
    c["stage4"] = {"pair_timeout_seconds": TF.TIMEOUT}
    c["e1"] = {"models": ["A"]}  # run_final_cv와 run_pair는 e1.models만 읽는다
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    runs = tmp_path / "runs"
    return SimpleNamespace(cfg=c, cfg_path=cfg_path, cfg_bytes=cfg_path.read_bytes(), runs=runs, group=runs / TF.GROUP,
                           export=tmp_path / "export", tmp=tmp_path,
                           plan=[(f, s) for s in TF.SEEDS for f in range(c["data"]["n_folds"])])


class FakeA(TF.Fake):
    """run_pair.py --models A 대신: 모델 A 실행 폴더만 만든다."""

    def __call__(self, kind, argv):
        if kind != "run_pair":
            return super().__call__(kind, argv)
        self.calls.append((kind, list(argv)))
        args = RP.build_parser().parse_args(argv)
        assert args.models == "A" and len(args.devices) == 1
        key = (args.fold, args.seed)
        code = self.pair.get(key, 0)
        if code == 0:
            TF.write_run(self.w, *key, "A", verify=None)
        elif code in (1, 3):
            TF.write_run(self.w, *key, "A", done=1, status=None, verify=None)
        TF.write_result(self.w, *key, "resume" if args.resume else "train", code)
        return code


def run_a(w, *extra, fake, device="cuda:0"):
    return TF.run(w, "--models", "A", *extra, fake=fake, devices=(device,))


def test_shards_then_merge_complete_all_a_runs(fcw):
    w = fcw
    f1, f2, f3 = FakeA(w), FakeA(w), FakeA(w)
    assert run_a(w, "--shard", "1/2", fake=f1) == FC.EXIT_OK
    assert run_a(w, "--shard", "2/2", fake=f2, device="cuda:1") == FC.EXIT_OK
    ran = lambda f: [(int(a[a.index("--fold") + 1]), int(a[a.index("--seed") + 1])) for k, a in f.calls  # noqa: E731
                     if k == "run_pair"]
    assert ran(f1) == w.plan[0::2] and ran(f2) == w.plan[1::2]
    for k, a in f2.calls:
        if k == "run_pair":
            assert a[a.index("--devices") + 1:a.index("--devices") + 2] == ["cuda:1"] and "--models" in a
    for k in (1, 2):
        st = json.loads((w.group / FC.SHARD_STATUS_FILE.format(k, 2)).read_text(encoding="utf-8"))
        assert st["invocation"]["models"] == ["A"] and st["invocation"]["shard"] == {"k": k, "n": 2}
    assert not (w.group / FC.STATUS_FILE).exists()
    assert run_a(w, fake=f3) == FC.EXIT_OK
    assert ran(f3) == []  # 합치기는 아무것도 학습하지 않는다
    st = json.loads((w.group / FC.STATUS_FILE).read_text(encoding="utf-8"))
    assert st["all_complete"] is True and st["invocation"]["models"] == ["A"] and "shard" not in st["invocation"]
    assert st["counts"]["complete"] == len(w.plan)
    assert not list(w.group.glob("*_B")) and len(list(w.group.glob("*_A"))) == len(w.plan)
    zips = sorted(p.name for p in w.export.glob("*.zip"))
    assert len(zips) == len(w.plan)
    for (f, s) in w.plan:
        assert FC.judge_pair(w.group, f, s, TF.EPOCHS, w.cfg_bytes, ("A",))["state"] == FC.COMPLETE


def test_shard_stops_on_other_shard_failure(fcw):
    w = fcw
    bad = w.plan[1]
    assert run_a(w, "--shard", "2/2", fake=FakeA(w, pair={bad: 3}), device="cuda:1") == FC.EXIT_PAIR_FAILED
    f1 = FakeA(w)
    assert run_a(w, "--shard", "1/2", fake=f1) == FC.EXIT_PAIR_FAILED
    assert [k for k, _ in f1.calls] == []
    st = json.loads((w.group / FC.SHARD_STATUS_FILE.format(1, 2)).read_text(encoding="utf-8"))
    assert "다른 조각" in st["invocation"]["stop"]["reason"]


@pytest.mark.parametrize("extra,devices", [(("--models", "AB"), ("cuda:0", "cuda:1")),
                                           (("--models", "A"), ("cuda:0", "cuda:1")),
                                           (("--models", "A", "--shard", "3/2"), ("cuda:0",)),
                                           (("--models", "A", "--shard", "x"), ("cuda:0",)),
                                           (("--models", "A", "--shard", "1/2", "--import-from", "z"), ("cuda:0",))])
def test_run_final_cv_refuses_bad_model_device_shard(fcw, extra, devices):
    fake = FakeA(fcw)
    assert TF.run(fcw, *extra, fake=fake, devices=devices) == FC.EXIT_STOPPED
    assert fake.calls == [] and not fcw.group.exists()


def test_parsers_offer_only_a_or_ab():
    for mod in (FC, RP):
        with pytest.raises(SystemExit):
            mod.build_parser().parse_args(["--run-group", "g", "--fold", "0", "--seed", "1", "--models", "B"])
    assert FC.parse_shard(None) == (1, 1) and FC.parse_shard("2/3") == (2, 3)
    plan = list(range(15))
    assert sorted(FC.shard_plan(plan, (1, 2)) + FC.shard_plan(plan, (2, 2))) == plan
    argv = FC.pair_argv(SimpleNamespace(run_group="g", devices=["cuda:1"], config=Path("c.yaml"), models="A", record=[]),
                        Path("/r"), 0, 2026, False, 60)
    assert argv[argv.index("--models") + 1] == "A"
    argv = FC.pair_argv(SimpleNamespace(run_group="g", devices=["cuda:0", "cuda:1"], config=Path("c.yaml"),
                                        record=[]), Path("/r"), 0, 2026, False, 60)
    assert "--models" not in argv  # 기본(A와 B)은 인자 그대로


def test_run_pair_a_only_runs_one_process(fcw, monkeypatch, tmp_path):
    launched = []

    def launcher(train_args):
        launched.append(list(train_args))
        return [sys.executable, "-c", "print('ok')"]

    common = ["--fold", "0", "--seed", str(TF.SEEDS[0]), "--run-group", "g", "--config", str(fcw.cfg_path),
              "--runs-dir", str(tmp_path / "runs")]
    assert RP.main([*common, "--models", "A", "--devices", "cpu"], launcher=launcher) == RP.EXIT_OK
    assert len(launched) == 1 and launched[0][launched[0].index("--model") + 1] == "A"
    (res,) = (tmp_path / "runs" / "g" / RP.LOG_DIR).rglob(RP.RESULT_FILE)
    obj = json.loads(res.read_text(encoding="utf-8"))
    assert obj["models"] == ["A"] and list(obj["processes"]) == ["A"] and obj["pair_check"]["performed"] is False
    assert RP.main([*common, "--models", "A", "--devices", "cpu", "cpu"], launcher=launcher) == RP.EXIT_PRECHECK
    assert RP.main([*common, "--devices", "cpu", "cpu"], launcher=launcher) == RP.EXIT_PRECHECK  # e1.models 밖 (B)
    assert len(launched) == 1


# ---------- 원격 작업 e1 ----------
def e1_code_lines():
    out = []
    for ln in E1_SCRIPT.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            out.append(re.sub(r"\s+#\s.*$", "", ln))
    return out


def test_common_values_and_job_command_for_e1():
    v = RS.common_values("EXTRA_JOBS", "E1_CONFIG", "E1_RUN_GROUP", "E1_GATE", "JOBS")
    assert v["EXTRA_JOBS"].split()[0] == "e1"  # E3 작업은 tests/test_e3_remote.py
    v["EXTRA_JOBS"] = "e1"
    assert v == {"EXTRA_JOBS": "e1", "E1_CONFIG": "configs/e1_p1.yaml", "E1_RUN_GROUP": "e1_p1",
                 "E1_GATE": "/workspace/logs/e1_p1_gate.json", "JOBS": "pilot final_p1 final_p2 evaluate"}
    r = RS.bash_common('job_command e1 && printf "%s\\n" "${JOB_CMD[*]}"')
    assert r.returncode == 0 and r.stdout.strip() == "scripts/e1/remote_e1.sh", r.stderr
    assert (REPO / "configs" / "e1_p1.yaml").is_file() and os.access(E1_SCRIPT, os.X_OK)


def test_remote_e1_script_static():
    text = E1_SCRIPT.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert subprocess.run([RS.BASH, "-n", str(E1_SCRIPT)], capture_output=True).returncode == 0
    assert lines[0] == "#!/usr/bin/env bash" and "# 어디서:" in "\n".join(lines[:25]) and "# 사용법:" in text
    code = e1_code_lines()
    assert code[:3] == ["set -euo pipefail", "SCRIPT_NAME=remote_e1.sh",
                        'source "$(dirname "${BASH_SOURCE[0]}")/../remote/common.sh"']
    src = "\n".join(code)
    meld = [ln.strip() for ln in code if re.search(r"(?i)meld", ln)]
    assert meld == ["require_no_meld"] and code.index("require_no_meld") < code.index('instance_ready "$E1_CONFIG"')
    assert not re.search(r"(?i)ravdess", src)
    for pat in (r"\brm\b", r"--force", r"mv -f", r"cp -f", r"(?i)token", r"(?i)secret", r"open\([^)]*[\"']w[\"']",
                r"git (clean|reset|stash)"):
        assert not re.search(pat, src), pat
    assert [ch for ch in (chr(0xB7), chr(0x2014), chr(0x2013)) if ch in text] == []
    args = re.search(r"E1_ARGS=\((.*?)\)\n", text, re.S).group(1)
    for part in ('--run-group "$E1_RUN_GROUP"', "--models A", '--config "$E1_CONFIG"', '--export-dir "$EXPORT_DIR"',
                 '"${RECORD_ARGS[@]}"', '--require-record "$REQUIRED_RECORD"'):
        assert part in args, part
    assert 'scripts/preflight.py --config "$E1_CONFIG"' in src and "pytest_step" in code
    assert '--devices "$DEVICE_A" --shard 1/2' in src and '--devices "$DEVICE_B" --shard 2/2' in src
    assert "set -m" in code and "trap stop_shards INT TERM" in code
    assert src.index("--dry-run") < src.index("--shard 1/2") < src.index('run_step "단계 5 합치기"')
    assert text.count('open(attempt_path, "x"') == 1 and text.count('open(gate_path, "x"') == 1
    assert "configs/" not in src and "DEFAULT_CONFIG" not in src  # 설정 파일은 common.sh의 E1_CONFIG만
    for body in re.findall(r"<<'PY'[^\n]*\n(.*?)\nPY\n", text, re.S):
        ast.parse(body, feature_version=(3, 11))
        if hasattr(tokenize, "FSTRING_START"):
            assert fstring_311_problems(body) == []


def test_remote_e1_gate_writer(tmp_path):
    """게이트 판정: 합치기 실행의 상태 파일이 모두 complete, 모델 A만, 조각 없음일 때만 게이트를 한 번 쓴다."""
    body = re.search(r"<<'PY'[^\n]*\n(.*?)\nPY\n", E1_SCRIPT.read_text(encoding="utf-8"), re.S).group(1)
    base = {"all_complete": True, "counts": {"complete": 15},
            "invocation": {"exit_code": 0, "dry_run": False, "required_records": ["container_image"], "models": ["A"]},
            "environment": {"check": {"ok": True, "problems": [], "values": {}}}}
    cases = {"ok": (base, 0, True), "shard": ({**base, "invocation": {**base["invocation"], "shard": {"k": 1, "n": 2}}},
                                            0, False),
             "models": ({**base, "invocation": {**base["invocation"], "models": None}}, 0, False),
             "code": (base, 3, False), "incomplete": ({**base, "all_complete": False}, 0, False)}
    for name, (obj, code, ok) in cases.items():
        d = tmp_path / name
        d.mkdir()
        (d / "status.json").write_text(json.dumps(obj), encoding="utf-8")
        args = [str(d / "status.json"), str(code), "c" * 40, str(d / "attempt.json"), str(d / "gate.json"),
                "tone_emotion_v2_remote_final_gate_v1", "log", "container_image", "configs/e1_p1.yaml", "e1_p1"]
        r = subprocess.run([sys.executable, "-", *args], input=body, capture_output=True, text=True)
        assert (r.returncode == 0) == ok and (d / "attempt.json").is_file(), (name, r.stdout + r.stderr)
        assert (d / "gate.json").is_file() == ok, name
        if ok:
            g = json.loads((d / "gate.json").read_text(encoding="utf-8"))
            assert g["condition"] == "e1" and g["passed"] is True and g["models"] == ["A"]
            check = subprocess.run([sys.executable, "-c", _gate_check_py(), "tone_emotion_v2_remote_final_gate_v1",
                                    "e1", "c" * 40], input=json.dumps(g), capture_output=True, text=True)
            assert check.returncode == 0, check.stdout + check.stderr
            r2 = subprocess.run([sys.executable, "-", *args], input=body, capture_output=True, text=True)
            assert r2.returncode != 0  # 게이트와 시도 기록을 덮어쓰지 않는다


def _gate_check_py():
    r = subprocess.run([RS.BASH, "-c", 'source "$1"; printf "%s" "$GATE_CHECK_PY"', "_", str(RS.REMOTE / "common.sh")],
                       capture_output=True, text=True, check=True)
    return r.stdout


def make_e1_instance(tmp):
    """launch.sh 대역 인스턴스 (test_remote_scripts.Instance와 같은 방식에 scripts/e1/remote_e1.sh 대역을 더했다)."""
    tmp = tmp.resolve()
    ns = SimpleNamespace(ws=tmp / "ws", proc=tmp / "proc", tmux_dir=tmp / "tmux", log=tmp / "fake.log", bin=tmp / "bin")
    ns.log.write_text("", encoding="utf-8")
    RS.write_exec(ns.bin / "tmux", RS.FAKE_TMUX)
    src = tmp / "src"
    (src / "scripts" / "remote").mkdir(parents=True)
    common = RS.text("common.sh").replace("\nWS=/workspace\n", f"\nWS={ns.ws}\n")
    common = re.sub(r"(?m)^PROC_DIR=/proc ", f"PROC_DIR={ns.proc} ", common)
    (src / "scripts" / "remote" / "common.sh").write_text(common, encoding="utf-8")
    shutil.copy2(RS.REMOTE / "launch.sh", src / "scripts" / "remote" / "launch.sh")
    for job in ("pilot", "final_cv", "evaluate"):
        RS.write_exec(src / "scripts" / "remote" / f"{job}.sh", RS.JOB_STUB.format(job=job))
    RS.write_exec(src / "scripts" / "e1" / "remote_e1.sh", RS.JOB_STUB.format(job="e1"))
    RS.git(src, "init", "-q")
    RS.git(src, "add", "-A")
    RS.git(src, "commit", "-q", "-m", "init")
    ns.commit = RS.git(src, "rev-parse", "HEAD")
    ns.repo = ns.ws / f"repo_{ns.commit[:12]}"
    ns.ws.mkdir()
    RS.git(tmp, "clone", "-q", str(src), str(ns.repo))
    RS.fake_proc(ns.proc, {77: ["sleep", "100"]})

    def run(*args, **extra):
        env = {k: v for k, v in os.environ.items() if k != "TMUX"}
        env.update(PATH=f"{ns.bin}{os.pathsep}{os.environ['PATH']}", FAKE_TMUX_DIR=str(ns.tmux_dir),
                   FAKE_LOG=str(ns.log), **extra)
        return subprocess.run([RS.BASH, str(ns.repo / "scripts" / "remote" / "launch.sh"), *args], capture_output=True,
                              text=True, env=env, cwd=ns.repo)
    ns.run = run
    return ns


def test_launch_runs_e1_job_with_state_file(tmp_path):
    i = make_e1_instance(tmp_path)
    r = i.run("e1", FAKE_TMUX_KEEP="1")
    assert r.returncode == 0, r.stdout + r.stderr
    (state,) = sorted((i.ws / "logs").glob("job_e1_*.json"))
    st = json.loads(state.read_text(encoding="utf-8"))
    assert st["job"] == "e1" and st["script"] == "scripts/e1/remote_e1.sh" and st["tmux_session"] == "tone_e1"
    assert st["status"] == "finished" and st["exit_code"] == 0 and st["commit"] == i.commit
    assert "stub e1 args [] in " + str(i.repo) in (i.tmux_dir / "out" / "tone_e1.out").read_text(encoding="utf-8")
    for job in ("pilot", "e1"):  # tone_e1 세션이 있으면 어느 작업도 시작하지 않는다
        r = i.run(job)
        assert r.returncode != 0 and "tmux 세션 tone_e1가 이미 있다" in r.stderr
    r = i.run("e2")
    assert r.returncode != 0 and "e1" in r.stderr and "모른다" in r.stderr


def test_launch_refuses_while_e1_script_runs(tmp_path):
    i = make_e1_instance(tmp_path)
    RS.fake_proc(i.proc, {4243: ["bash", "/workspace/repo_x/scripts/e1/remote_e1.sh"]})
    r = i.run("pilot")
    assert r.returncode != 0 and "4243 " in r.stderr


def test_status_shows_e1_job_and_shard_status(remote):  # noqa: F811
    env = RS.status_remote(remote)
    logs = remote.ws / "logs"
    RS.job_state_file(logs, "e1", "20261212T010000Z", "running")
    RS.write_json_file(remote.ws / "runs" / "e1_p1" / "final_cv_status_shard1of2.json", {
        "updated_at": "2026-12-12T01:30:00Z", "all_complete": False, "counts": {"complete": 3},
        "invocation": {"exit_code": None, "dry_run": False}, "environment": {"check": {"ok": True, "problems": []}}})
    r = remote.run("status.sh", RS.SSH_TARGET, **env)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert re.search(r"e1: running, 종료 코드 없음, .*tmux tone_e1 없음", out)
    assert "추가 실험 E1 (run group e1_p1" in out and "쌍별 상태 {'complete': 3}" in out
    assert re.search(r"상태 파일 \S*/runs/e1_p1/final_cv_status_shard2of2\.json: 없음", out)
    assert re.search(r"게이트 파일 \S*/logs/e1_p1_gate\.json: 없음", out)
    assert "final_p1: running" in out  # 기존 출력은 그대로


# ---------- scripts/eval_e1.py ----------
def test_class_f1_matches_macro_f1():
    rng = np.random.default_rng(0)
    cm = rng.integers(0, 20, size=(6, 6))
    cm[2] = 0  # 정답이 없는 클래스
    assert np.isclose(EV.class_f1(cm).mean(), cm_metrics(cm)["macro_f1"])


def test_joint_bootstrap_uses_one_speaker_sample_for_both_sets():
    rng = np.random.default_rng(1)
    K, C, seeds = 7, 4, [1, 2]
    counts = resample_counts(bootstrap_indices(K, 300, 5), K)
    same = {(w, s): rng.integers(0, 6, size=(K, C, C)) for s in seeds for w in ("seen",)}
    cl = {**same, **{("unseen", s): same[("seen", s)].copy() for s in seeds}}
    jb = EV.joint_bootstrap(cl, seeds, counts)
    for k in POOLED_METRICS:  # 같은 표본이면 두 집합의 bootstrap 값이 똑같다 (따로 뽑으면 다르다)
        assert np.array_equal(jb[("seen", k)][1], jb[("unseen", k)][1])
        assert jb[("seen", k)][1].shape == (len(seeds), 300)
    other = resample_counts(bootstrap_indices(K, 300, 6), K)
    assert not np.array_equal(EV.joint_bootstrap(cl, seeds, other)[("seen", "macro_f1")][1], jb[("seen", "macro_f1")][1])


def synthetic_rows(seeds, speakers, folds_of, n_per=4, seen_correct=True, unseen_correct=False, C=6):
    """seen: 화자마다 train이었던 fold마다 n_per행, unseen: 화자마다 n_per행. 정답은 행 번호 % C."""
    rows = []
    for s in seeds:
        for spk in speakers:
            for f in folds_of[spk]:
                for j in range(n_per):
                    y = j % C
                    rows.append({"set": "seen", "seed": s, "fold_id": f, "clip_id": f"{spk}_{j}", "speaker_id": spk,
                                 "label_id": y, "pred": y if seen_correct else (y + 1) % C})
            for j in range(n_per):
                y = j % C
                rows.append({"set": "unseen", "seed": s, "fold_id": 9, "clip_id": f"{spk}_{j}", "speaker_id": spk,
                             "label_id": y, "pred": y if unseen_correct else (y + 1) % C})
    return rows


def test_compute_results_penalty_and_seen_uses_all_train_folds(cfg):
    c = copy.deepcopy(cfg)
    c["evaluation"]["bootstrap_resamples"] = 200
    c["training"]["seeds"] = [2026, 2027]
    speakers = [f"{1000 + i}" for i in range(12)]
    folds_of = {s: ([0, 1, 2] if i % 2 else [0, 1]) for i, s in enumerate(speakers)}
    rows = synthetic_rows(c["training"]["seeds"], speakers, folds_of, n_per=6)
    res, metric_rows = EV.compute_results(c, SimpleNamespace(speakers=frozenset(speakers)), rows)
    p = res["macro_f1"]["penalty_seen_minus_unseen"]
    assert res["macro_f1"]["seen"]["mean"] == 1.0 and res["macro_f1"]["unseen"]["mean"] == 0.0
    assert p["mean"] == 1.0 and p["ci_low"] == 1.0 and p["ci_low_gt_0"] is True
    n_seen = sum(len(folds_of[s]) * 6 for s in speakers)
    assert res["counts"]["seen"]["n_rows_by_seed"] == {"2026": n_seen, "2027": n_seen}
    assert res["counts"]["unseen"]["n_rows_by_seed"] == {"2026": 72, "2027": 72}
    assert res["bootstrap"]["n_resamples"] == 200 and res["bootstrap"]["n_clusters"] == 12
    assert {r["quantity"] for r in metric_rows} == {"seen", "unseen", "penalty_seen_minus_unseen"}
    # seen의 화자별 confusion은 그 화자가 train이었던 fold의 행을 모두 더한다
    cl = EV.set_confusions(rows, [2026], {s: i for i, s in enumerate(speakers)}, 6)
    assert [int(cl[("seen", 2026)][i].sum()) for i in range(12)] == [len(folds_of[s]) * 6 for s in speakers]


def test_compute_results_penalty_boot_is_paired_difference(cfg):
    c = copy.deepcopy(cfg)
    c["evaluation"]["bootstrap_resamples"] = 150
    c["training"]["seeds"] = [1, 2]
    rng = np.random.default_rng(3)
    speakers = [f"{2000 + i}" for i in range(9)]
    rows = []
    for s in (1, 2):
        for w in ("seen", "unseen"):
            for spk in speakers:
                for j in range(8):
                    y = int(rng.integers(0, 6))
                    rows.append({"set": w, "seed": s, "fold_id": 0, "clip_id": f"{spk}_{j}", "speaker_id": spk,
                                 "label_id": y, "pred": y if rng.random() < (0.8 if w == "seen" else 0.5)
                                 else int(rng.integers(0, 6))})
    res, _ = EV.compute_results(c, SimpleNamespace(speakers=frozenset(speakers)), rows)
    spk_index = {s: i for i, s in enumerate(sorted(speakers, key=lambda s: (len(s), s)))}
    counts = resample_counts(bootstrap_indices(9, 150, c["evaluation"]["bootstrap_seed"]), 9)
    jb = EV.joint_bootstrap(EV.set_confusions(rows, [1, 2], spk_index, 6), [1, 2], counts)
    diff = (jb[("seen", "macro_f1")][1] - jb[("unseen", "macro_f1")][1]).mean(0)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    p = res["macro_f1"]["penalty_seen_minus_unseen"]
    assert np.isclose(p["ci_low"], lo) and np.isclose(p["ci_high"], hi)
    assert np.isclose(p["mean"], res["macro_f1"]["seen"]["mean"] - res["macro_f1"]["unseen"]["mean"])


def eval_args(runs, out, cfg_path=E1_CFG_PATH):
    return ["--runs-dir", str(runs), "--run-group", "e1_p1", "--config", str(cfg_path), "--device", "cpu",
            "--out", str(out)]


def test_eval_gate_refuses_missing_or_incomplete_runs(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "out" / "e1.json"
    assert EV.main(eval_args(runs, out)) == EV.EXIT_NOT_READY
    assert "not_started" in capsys.readouterr().err and not out.parent.exists()
    cfg_bytes = E1_CFG_PATH.read_bytes()
    w = SimpleNamespace(cfg_bytes=cfg_bytes, group=runs / "e1_p1")
    e1 = load_config(E1_CFG_PATH)
    for s in e1["training"]["seeds"]:
        for f in range(e1["data"]["n_folds"]):
            TF.write_run(w, f, s, "A", done=e1["training"]["epochs"])
    TF.write_run(w, 3, 2027, "A", done=5, status=None)  # 끊긴 실행 하나
    g = EV.check_gate(e1, cfg_bytes, w.group)
    assert len(g["problems"]) == 1 and "fold 3 seed 2027" in g["problems"][0]
    TF.write_run(w, 3, 2027, "A", done=e1["training"]["epochs"])
    assert EV.check_gate(e1, cfg_bytes, w.group)["problems"] == []
    fdir = w.group / FC.FAILURE_DIR
    fdir.mkdir()
    (fdir / "fold0_seed2026_x.json").write_text("{}", encoding="utf-8")
    g = EV.check_gate(e1, cfg_bytes, w.group)
    assert any("실패 기록" in p for p in g["problems"])
    assert EV.main(eval_args(runs, out)) == EV.EXIT_NOT_READY and not out.parent.exists()


def test_eval_refuses_existing_outputs_and_non_e1_config(tmp_path, capsys):
    out = tmp_path / "e1.json"
    for existing in (out, tmp_path / "e1_predictions.csv", tmp_path / "e1_metrics.csv"):
        existing.write_bytes(b"old")
        before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
        assert EV.main(eval_args(tmp_path / "runs", out)) == EV.EXIT_REFUSED
        assert "덮어쓰지 않는다" in capsys.readouterr().err
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
        existing.unlink()
    assert EV.main(eval_args(tmp_path / "runs", out, V2_CFG_PATH)) == EV.EXIT_REFUSED
    assert "e1 절이 없다" in capsys.readouterr().err
    assert EV.main(eval_args(tmp_path / "runs", tmp_path / "e1.txt")) == EV.EXIT_REFUSED
    assert not any(tmp_path.iterdir())


def test_eval_parser_has_no_selection_options():
    dests = {a.dest for a in EV.build_parser()._actions}
    assert dests == {"help", "runs_dir", "run_group", "config", "device", "out"}


@pytest.mark.skipif(real_cache_dir() is None, reason="CREMA-D 캐시가 없다 (LOGMEL_CACHE_DIR)")
def test_eval_verification_refuses_runs_that_are_not_e1_records(tmp_path, monkeypatch, capsys):
    """관문은 통과하지만(가짜 complete 실행) 대조에서 학습 기록이 E1 데이터와 맞지 않아 멈춘다 (아무것도 쓰지 않는다)."""
    monkeypatch.setenv("LOGMEL_CACHE_DIR", str(real_cache_dir()))
    runs, out = tmp_path / "runs", tmp_path / "out" / "e1.json"
    w = SimpleNamespace(cfg_bytes=E1_CFG_PATH.read_bytes(), group=runs / "e1_p1")
    e1 = load_config(E1_CFG_PATH)
    for s in e1["training"]["seeds"]:
        for f in range(e1["data"]["n_folds"]):
            d = TF.write_run(w, f, s, "A", done=e1["training"]["epochs"])
            torch.save({"format": T.CKPT_FORMAT, "kind": "best", "identity": {}}, d / T.CKPT_DIR / T.BEST)
            (d / "verify").mkdir(exist_ok=True)
    # verify 기록의 best_sha256을 지금 best.pt에 맞춘다
    for p in runs.rglob("verify_*.json"):
        best = p.parent.parent / T.CKPT_DIR / T.BEST
        obj = json.loads(p.read_text(encoding="utf-8"))
        obj["best_sha256"] = hashlib.sha256(best.read_bytes()).hexdigest()
        p.write_text(json.dumps(obj), encoding="utf-8")
    assert EV.check_gate(e1, w.cfg_bytes, w.group)["problems"] == []
    assert EV.main(eval_args(runs, out)) == EV.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "대조에서 60건" in err and "best.pt 항목" in err and "clip_filter" in err and "batch plan" in err
    assert not out.parent.exists()


# ---------- scripts/eval_e1.py 전체 흐름 (합성 E1 세계, 작은 모델로 학습한 실제 실행 기록) ----------
class E1EvalWorld:
    """test_evaluate의 합성 세계(화자 6명 x clip 6개, fold 3개, seed 2개)에 문장 코드 S0~S5를 붙이고 S1, S4를 평가 문장으로
    둔다. E1 설정(e1 절)으로 정규화 통계와 batch plan을 만들고, 모델 A를 src/train.py로 2 epoch 학습한 뒤
    scripts/verify_checkpoint.py를 돌린다."""

    def __init__(self, root, cfg):
        import test_evaluate as TE
        from conftest import write_soft_labels
        rng = np.random.default_rng(0)
        n_mels = cfg["features"]["n_mels"]
        rows, arrays = [], {}
        for si, s in enumerate(TE.SPEAKERS):
            for j, n in enumerate(TE.N_REAL):
                cid = f"{s}_SYN_{j:02d}"
                arrays[cid] = rng.normal(-30.0 + 5 * si, 10.0 + si, size=(n_mels, n)).astype(np.float32)
                label = (si + j) % 6 if j in (1, 4) else j  # 학습 clip은 화자마다 감정 0, 2, 3, 5 (batch 구성 가능)
                rows.append([cid, f"SYN/{cid}.wav", s, "X", "0.8", label, "1.0", f"S{j}", "XXX"])
        self.manifest_path = root / "manifest.csv"
        with open(self.manifest_path, "w", newline="", encoding="utf-8") as fp:
            wr = csv.writer(fp, lineterminator="\n")
            wr.writerow(["clip_id", "wav_path", "speaker_id", "voice_vote", "agreement", "label_id", "duration_sec",
                         "sentence_code", "intended_emotion_code"])
            wr.writerows(rows)
        self.folds_dir = root / "folds"
        self.folds_dir.mkdir()
        for f, (tr, va, te) in TE.FOLDS.items():
            (self.folds_dir / f"fold_{f}.json").write_text(
                json.dumps({"fold_id": f, "train": list(tr), "val": list(va), "test": list(te)}), encoding="utf-8")
        c = copy.deepcopy(cfg)
        c["data"]["n_folds"] = 3
        c["sampler"].update(n_speakers=3, n_emotions=3, fallback=[], stop_min_batch_size=9, plan_epochs=2)
        c["training"].update(epochs=2, seeds=list(TE.SEEDS))
        c["scheduler"]["warmup_epochs"] = 1
        c["evaluation"].update(bootstrap_resamples=300)
        c["e1"] = {"sentence_positions": [1, 4], "held_out_codes": ["S1", "S4"], "n_sentence_codes": 6,
                   "n_held_out_clips": 12, "n_kept_clips": 24, "models": ["A"]}
        self.cfg_path = root / "e1.yaml"
        self.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.cfg, _ = T.read_config(self.cfg_path)
        self.manifest = load_manifest(self.cfg, path=self.manifest_path, verify_meta=False)
        assert len(self.manifest.held_out) == 12
        self.folds = {f.fold_id: f for f in load_folds(self.cfg, self.manifest, self.folds_dir, verify_meta=False)}
        self.soft_labels_path = write_soft_labels(root / "soft_labels.csv", self.cfg, [(r[0], r[5]) for r in rows])
        self.cache_dir = root / "cache"
        from conftest import write_array_cache
        write_array_cache(self.cache_dir, self.cfg, self.manifest.sha256, [(x, arrays[x]) for x in self.manifest.clip_ids])
        cache = LogMelCache(self.cache_dir, self.cfg, self.manifest.sha256)
        self.stats_path = root / "norm_stats.json"
        self.stats_dicts = [compute_norm_stats(cache, self.folds[f], self.manifest).to_dict() for f in TE.FOLDS]
        self.stats_path.write_text(json.dumps({"folds": self.stats_dicts}), encoding="utf-8")
        self.plans = root / "plans"
        self.plans.mkdir()
        for f in TE.FOLDS:
            for s in TE.SEEDS:
                plan = build_batch_plan(self.cfg, self.manifest, self.folds[f], s)
                assert plan.meta["stop_criterion"]["passed"] and plan.meta["clip_filter"] == self.manifest.clip_filter
                for p, b in plan.files(self.plans).items():
                    p.write_bytes(b)
        self.runs = root / "runs"
        self.TE = TE

    def train_sources(self):
        return T.DataSources(manifest_path=self.manifest_path, folds_dir=self.folds_dir, cache_dir=self.cache_dir,
                             stats_path=self.stats_path, soft_labels_path=self.soft_labels_path, verify_meta=False)

    def sources(self):
        return EV.E1Sources(manifest_path=self.manifest_path, folds_dir=self.folds_dir, cache_dir=self.cache_dir,
                            stats_path=self.stats_path, plans_dir=self.plans, verify_meta=False)

    def args(self, out, runs=None):
        return ["--runs-dir", str(runs or self.runs), "--run-group", "e1_p1", "--config", str(self.cfg_path),
                "--device", "cpu", "--out", str(out)]


@pytest.fixture(scope="module")
def e1eval(tmp_path_factory, cfg):
    root = tmp_path_factory.mktemp("e1_eval_world")
    w = E1EvalWorld(root, cfg)
    TE, VC = w.TE, FC.VC
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(T, "build_model", TE.tiny_factory)
        mp.setattr(VC, "build_model", TE.tiny_factory)
        mp.setattr(EV.E, "build_model", TE.tiny_factory)
        TE.fake_commit(mp)
        for s in TE.SEEDS:
            for f in TE.FOLDS:
                code = T.main(["--fold", str(f), "--seed", str(s), "--model", "A", "--run-group", "e1_p1", "--device",
                               "cpu", "--no-pretrained", "--config", str(w.cfg_path), "--plans-dir", str(w.plans),
                               "--runs-dir", str(w.runs)], sources=w.train_sources())
                assert code == 0
                d = w.runs / "e1_p1" / T.run_name(f, s, "A")
                meta = json.loads((d / T.RUN_META).read_text(encoding="utf-8"))
                assert meta["data"]["clip_filter"] == w.manifest.clip_filter
                assert meta["data"]["n_train_clips"] == 12  # train 화자 3명 x 평가 문장이 아닌 clip 4개
                assert VC.main([str(d), "--device", "cpu", "--config", str(w.cfg_path), "--plans-dir", str(w.plans)],
                               sources=w.train_sources()) == VC.EXIT_PASS
        out = root / "eval" / "e1.json"
        TE.Tiny.calls = []
        assert EV.main(w.args(out), sources=w.sources()) == EV.EXIT_OK
        calls = list(TE.Tiny.calls)
        out2 = root / "eval2" / "e1.json"
        assert EV.main(w.args(out2), sources=w.sources()) == EV.EXIT_OK
    return SimpleNamespace(w=w, out=out, out2=out2, calls=calls)


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def test_eval_end_to_end_sets_and_rows(e1eval):
    w, out = e1eval.w, e1eval.out
    rows = read_rows(out.with_name("e1_predictions.csv"))
    m, seeds = w.manifest, w.TE.SEEDS
    for s in seeds:
        unseen = [r for r in rows if r["set"] == "unseen" and int(r["seed"]) == s]
        assert sorted(r["clip_id"] for r in unseen) == sorted(m.held_out)  # 평가 문장 clip마다 한 번
        seen = [r for r in rows if r["set"] == "seen" and int(r["seed"]) == s]
        want = sorted(c for f, fold in w.folds.items() for c in m.held_out_of(fold.train))
        assert sorted(r["clip_id"] for r in seen) == want and len(seen) == 3 * 3 * 2
    for r in rows:
        fold = w.folds[int(r["fold_id"])]
        assert r["clip_id"] in m.held_out and r["sentence_code"] in ("S1", "S4")
        assert r["speaker_id"] in (fold.train if r["set"] == "seen" else fold.test)
        assert int(r["label_id"]) == m.label_of(r["clip_id"])
        probs = [float(r[f"prob_{c}"]) for c in w.cfg["labels"]["class_names"]]
        assert abs(sum(probs) - 1.0) < 1e-12 and int(r["pred"]) == int(np.argmax(probs))
    for n_args, kwargs, dtype, autocast in e1eval.calls:
        assert n_args == 2 and kwargs == [] and dtype == torch.float32 and autocast is False


def test_eval_end_to_end_matches_manual_inference(e1eval):
    """fold 2, seed 2027의 seen과 unseen을 직접 다시 예측한 값과 같다 (그 fold의 E1 train 통계로 정규화)."""
    from src.dataset import make_input
    w = e1eval.w
    f, s = 2, 2027
    best = T.load_checkpoint(w.runs / "e1_p1" / T.run_name(f, s, "A") / T.CKPT_DIR / T.BEST)
    net = w.TE.Tiny("A", s)
    net.load_state_dict(best["model_state"])
    net.eval()
    st = w.stats_dicts[f]
    cache = LogMelCache(w.cache_dir, w.cfg, w.manifest.sha256)
    rows = read_rows(e1eval.out.with_name("e1_predictions.csv"))
    names = w.cfg["labels"]["class_names"]
    for which, role in (("seen", "train"), ("unseen", "test")):
        ids = w.manifest.held_out_of(w.folds[f].speakers(role))
        x = torch.stack([make_input(cache.get(c), st["mean"], st["std"], 451, 0.0) for c in ids])
        n_real = torch.tensor([cache.get(c).shape[1] for c in ids])
        with torch.no_grad():
            logits = net.classify(net.forward_features(x, n_real)).numpy()
        p = np.exp(logits.astype(np.float64) - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        got = {r["clip_id"]: r for r in rows if (r["set"], int(r["fold_id"]), int(r["seed"])) == (which, f, s)}
        assert list(got) == ids
        for i, c in enumerate(ids):
            assert int(got[c]["pred"]) == int(logits[i].argmax())
            assert [float(got[c][f"prob_{n}"]) for n in names] == p[i].tolist()


def test_eval_end_to_end_results_and_records(e1eval):
    w, out = e1eval.w, e1eval.out
    res = json.loads(out.read_text(encoding="utf-8"))
    r = res["results"]
    for k in POOLED_METRICS:
        pen = r[k]["penalty_seen_minus_unseen"]
        assert len(pen["by_seed"]) == 2 and np.isclose(pen["mean"], r[k]["seen"]["mean"] - r[k]["unseen"]["mean"])
        assert pen["ci_low"] <= pen["ci_high"] and isinstance(pen["ci_low_gt_0"], bool)
    assert r["bootstrap"]["n_resamples"] == 300 and r["bootstrap"]["n_clusters"] == 6
    assert r["counts"]["seen"]["n_rows_by_seed"] == {"2026": 18, "2027": 18}
    assert r["counts"]["unseen"]["n_rows_by_seed"] == {"2026": 12, "2027": 12}
    assert set(r["per_class_f1"]) == {"seen", "unseen", "penalty_seen_minus_unseen"}
    # 지표를 예측 CSV에서 다시 계산한 값과 같다
    rows = read_rows(out.with_name("e1_predictions.csv"))
    for which in ("seen", "unseen"):
        vals = []
        for s in w.TE.SEEDS:
            sel = [x for x in rows if x["set"] == which and int(x["seed"]) == s]
            cm = np.zeros((6, 6), dtype=np.int64)
            for x in sel:
                cm[int(x["label_id"]), int(x["pred"])] += 1
            vals.append(cm_metrics(cm)["macro_f1"])
        assert np.isclose(r["macro_f1"][which]["mean"], np.mean(vals))
    inp = res["inputs"]
    assert inp["config"]["sha256"] == sha256_file(w.cfg_path) and inp["manifest_sha256"] == w.manifest.sha256
    assert inp["norm_stats_file_sha256"] == sha256_file(w.stats_path)
    assert len(inp["best_pt_sha256"]) == 6 and len(inp["batch_plan_sha256"]) == 6
    for name, sha in inp["best_pt_sha256"].items():
        assert sha == sha256_file(w.runs / "e1_p1" / name / T.CKPT_DIR / T.BEST)
    for name, shas in inp["batch_plan_sha256"].items():
        assert all(v == sha256_file(w.plans / n) for n, v in shas.items())
    assert res["definition"]["held_out"] == w.manifest.clip_filter
    assert set(res["gate"]["states"].values()) == {FC.COMPLETE}
    assert res["code"]["training_code_commit"] == [w.TE.COMMIT] and res["packages"] == T.package_info()
    assert set(res["reference_notes"]["train_speakers_never_drawn_in_plan"]) == set(inp["best_pt_sha256"])
    assert res["files"] == {n: sha256_file(out.with_name(n)) for n in ("e1_predictions.csv", "e1_metrics.csv")}
    mrows = read_rows(out.with_name("e1_metrics.csv"))
    pen = [x for x in mrows if (x["quantity"], x["metric"], x["seed"]) == ("penalty_seen_minus_unseen", "macro_f1",
                                                                            "mean")]
    assert len(pen) == 1 and float(pen[0]["value"]) == r["macro_f1"]["penalty_seen_minus_unseen"]["mean"]


def test_eval_end_to_end_is_deterministic_and_refuses_overwrite(e1eval, monkeypatch):
    out, out2 = e1eval.out, e1eval.out2
    for n in ("e1.json", "e1_predictions.csv", "e1_metrics.csv"):
        assert out.with_name(n).read_bytes() == out2.with_name(n).read_bytes(), n
    before = {p.name: p.read_bytes() for p in out.parent.iterdir()}
    monkeypatch.setattr(EV.E, "build_model", e1eval.w.TE.tiny_factory)
    e1eval.w.TE.fake_commit(monkeypatch)
    assert EV.main(e1eval.w.args(out), sources=e1eval.w.sources()) == EV.EXIT_REFUSED
    assert {p.name: p.read_bytes() for p in out.parent.iterdir()} == before


def test_eval_end_to_end_refuses_tampered_plan(e1eval, tmp_path, monkeypatch):
    """batch plan이 학습 때와 다르면 (식별 정보의 sha256) 예측하지 않는다."""
    w = e1eval.w
    plans = tmp_path / "plans"
    shutil.copytree(w.plans, plans)
    name = plan_file_names(1, 2026)[1]
    (plans / name).write_bytes((plans / name).read_bytes() + b"\n")
    monkeypatch.setattr(EV.E, "build_model", w.TE.tiny_factory)
    w.TE.fake_commit(monkeypatch)
    src = EV.E1Sources(**{**vars(w.sources()), "plans_dir": plans})
    out = tmp_path / "out" / "e1.json"
    assert EV.main(w.args(out), sources=src) == EV.EXIT_REFUSED
    assert not out.parent.exists()
