"""K. Stage 4 평가 (src/evaluate.py, src/meld.py).

이 Mac에서는 실제 체크포인트로 CREMA-D test나 MELD를 예측하지 않는다. 합성 world(화자 6명 x clip 6개, fold 3개,
seed 2개)에서 작은 모델(Tiny)을 src/train.py로 2 epoch씩 학습해 실행 기록 12개(6쌍)를 만들고 그것으로 평가 흐름을 본다.
합성 MELD 목록(8개)과 캐시도 쓴다.
실행마다 scripts/verify_checkpoint.py를 실제로 돌려 verify pass 기록을 남긴다 (run_final_cv의 complete 판정에 필요).
보는 것: 관문(run_final_cv의 쌍 판정이 모두 complete, 실패 기록 없음, 실행 기록의 커밋과 패키지와 설정이 하나여야 시작),
평가 코드의 커밋(design.md 9절: 지금 코드가 학습 기록, 예측 때와 같은 커밋이고 dirty나 unknown이 아니어야 시작, 패키지는 기록만),
식별 정보 대조(manifest, fold, 설정, 다른 fold 통계, val 선택 규칙), 화자 누수 검사, fold train 통계로 정규화, float32,
Speaker ID 없는 추론, 덮어쓰지 않기, 지표 값과 재현성, OOF 포괄성, 실제 manifest의 S1 개수(예측 없는 감사).
"""
import copy
import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from conftest import write_array_cache, write_soft_labels

import src.evaluate as E
import src.train as T
from src.audio_features import LeakageError, LogMelCache, compute_norm_stats
from src.batch_sampler import build_batch_plan
from src.config import sha256_file
from src.dataset import CremaLogMelDataset, load_folds, load_manifest, make_input
from src.meld import MELD_LIST_COLUMNS, MeldLogMelDataset, load_meld_list
from src.metrics import classification_metrics
from src.models import derive_seed

SEEDS = (2026, 2027)
GROUP = "cv"
SPEAKERS = ("9001", "9002", "9003", "9004", "9005", "9006")
FOLDS = {0: (("9004", "9005", "9006"), ("9003",), ("9001", "9002")),
         1: (("9001", "9002", "9006"), ("9005",), ("9003", "9004")),
         2: (("9002", "9003", "9004"), ("9001",), ("9005", "9006"))}
N_REAL = (1, 37, 200, 449, 450, 451)
MELD_N = 8


class Tiny(nn.Module):
    """ResNet18과 같은 인터페이스(1채널 입력, forward_features(x, n_real))의 작은 모델. forward_features가 받는 입력을
    기록한다."""
    calls = []

    def __init__(self, model_type, seed):
        super().__init__()
        self.pretrained = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive_seed(seed, "tiny_eval_test_model"))
            self.backbone = nn.Sequential(nn.Conv2d(1, 4, 5, stride=(8, 16)), nn.BatchNorm2d(4), nn.ReLU(),
                                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.classifier = nn.Linear(4, 6)
            if model_type == "B":
                self.projector = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))

    def forward_features(self, *args, **kwargs):
        Tiny.calls.append((len(args), sorted(kwargs), args[0].dtype if args else None,
                           torch.is_autocast_enabled()))
        return self.backbone(args[0])

    def classify(self, h):
        return self.classifier(h)

    def project(self, h):
        return nn.functional.normalize(self.projector(h), dim=1)

    def forward(self, x, n_real):
        return self.classify(self.forward_features(x, n_real))


def tiny_factory(model_type, cfg, seed, pretrained=None):
    return Tiny(model_type, seed)


class World:
    """합성 manifest, fold 3개, 캐시, fold별 train 통계, batch plan, 설정, MELD 목록과 캐시."""

    def __init__(self, root, cfg):
        self.root = root
        rng = np.random.default_rng(0)
        n_mels = cfg["features"]["n_mels"]
        rows, arrays = [], {}
        for si, s in enumerate(SPEAKERS):
            for j, n in enumerate(N_REAL):
                cid = f"{s}_SYN_{j:02d}"
                arrays[cid] = rng.normal(-30.0 + 5 * si, 10.0 + si, size=(n_mels, n)).astype(np.float32)
                rows.append([cid, f"SYN/{cid}.wav", s, "X", "0.4" if j in (1, 4) else "0.8", (si + j) % 6, "1.0", "SYN",
                             "XXX"])
        self.manifest_path = root / "manifest.csv"
        with open(self.manifest_path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(["clip_id", "wav_path", "speaker_id", "voice_vote", "agreement", "label_id", "duration_sec",
                        "sentence_code", "intended_emotion_code"])
            w.writerows(rows)
        self.folds_dir = root / "folds"
        self.folds_dir.mkdir()
        for f, (tr, va, te) in FOLDS.items():
            (self.folds_dir / f"fold_{f}.json").write_text(
                json.dumps({"fold_id": f, "train": list(tr), "val": list(va), "test": list(te)}), encoding="utf-8")
        c = copy.deepcopy(cfg)
        c["data"]["n_folds"] = 3
        c["sampler"].update(n_speakers=3, n_emotions=3, fallback=[], stop_min_batch_size=9)
        c["training"].update(epochs=2, seeds=list(SEEDS))
        c["sampler"]["plan_epochs"] = 2
        c["scheduler"]["warmup_epochs"] = 1
        c["evaluation"].update(bootstrap_resamples=300)
        self.cfg_path = root / "config.yaml"
        self.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.cfg, _ = T.read_config(self.cfg_path)
        self.manifest = load_manifest(self.cfg, path=self.manifest_path, verify_meta=False)
        self.folds = {f.fold_id: f for f in load_folds(self.cfg, self.manifest, self.folds_dir, verify_meta=False)}
        self.soft_labels_path = write_soft_labels(root / "soft_labels.csv", self.cfg, [(r[0], r[5]) for r in rows])
        self.cache_dir = root / "cache"
        write_array_cache(self.cache_dir, self.cfg, self.manifest.sha256, [(x, arrays[x]) for x in self.manifest.clip_ids])
        cache = LogMelCache(self.cache_dir, self.cfg, self.manifest.sha256)
        self.stats_path = root / "norm_stats.json"
        self.stats_dicts = [compute_norm_stats(cache, self.folds[f], self.manifest).to_dict() for f in FOLDS]
        self.stats_path.write_text(json.dumps({"folds": self.stats_dicts}), encoding="utf-8")
        self.plans = root / "plans"
        self.plans.mkdir()
        for f in FOLDS:
            for s in SEEDS:
                plan = build_batch_plan(self.cfg, self.manifest, self.folds[f], s)
                assert plan.meta["stop_criterion"]["passed"]
                for p, b in plan.files(self.plans).items():
                    p.write_bytes(b)
        # MELD 합성 목록과 캐시 (대화 4개, 화자 2명)
        mrows, marr = [], []
        for i in range(MELD_N):
            cid = f"dia{i // 2}_utt{i % 2}"
            n = (5, 120, 451, 300, 1, 77, 451, 260)[i]
            mrows.append([cid, f"MELD/test_audio/{cid}.wav", i // 2, i % 2, ("Joey", "Ross")[i % 2], "x", i % 6,
                          1000, "0.1"])
            marr.append((cid, rng.normal(-25.0, 12.0, size=(n_mels, n)).astype(np.float32)))
        self.meld_list = root / "meld_list.csv"
        with open(self.meld_list, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(MELD_LIST_COLUMNS)
            w.writerows(mrows)
        self.meld_meta = root / "meld_meta.json"
        self.meld_meta.write_text(json.dumps({"outputs_sha256": {self.meld_list.name: sha256_file(self.meld_list)},
                                              "counts": {"final": MELD_N}}), encoding="utf-8")
        self.meld_cache = root / "meld_cache"
        write_array_cache(self.meld_cache, self.cfg, sha256_file(self.meld_list), marr)

    def sources(self, **kw):
        base = dict(manifest_path=self.manifest_path, folds_dir=self.folds_dir, cache_dir=self.cache_dir,
                    stats_path=self.stats_path, verify_meta=False, meld_list=self.meld_list, meld_meta=self.meld_meta,
                    meld_cache_dir=self.meld_cache)
        base.update(kw)
        return E.EvalSources(**base)

    def train_sources(self):
        return T.DataSources(manifest_path=self.manifest_path, folds_dir=self.folds_dir, cache_dir=self.cache_dir,
                             stats_path=self.stats_path, soft_labels_path=self.soft_labels_path, verify_meta=False)


FC = E.final_cv_tools()  # scripts/run_final_cv.py (평가 관문이 쓰는 바로 그 모듈)
VC = FC.VC
COMMIT = "test-commit"  # world의 실행 기록과 평가가 함께 쓰는 커밋


def fake_commit(mp, commit=COMMIT, dirty=None):
    """지금 코드의 커밋을 흉내 낸다. 실제 저장소의 git 상태(개발 중 dirty일 수 있다)에 좌우되지 않는다.
    dirty가 None이면 world의 학습 때처럼 git 정보 없이 환경변수(TONE_EMOTION_COMMIT) 출처로, 아니면 git 출처로 둔다.
    commit이 None이면 git도 환경변수도 없어 unknown이 된다."""
    if dirty is None:
        mp.setattr(T, "git_commit_info", lambda exclude=(): None)
        if commit is None:
            mp.delenv(T.COMMIT_ENV, raising=False)
        else:
            mp.setenv(T.COMMIT_ENV, commit)
        return
    info = {"commit": commit, "source": "git", "dirty": dirty, "status_lines": [" M src/evaluate.py"] if dirty else [],
            "n_status_lines": 1 if dirty else 0}
    mp.setattr(T, "git_commit_info", lambda exclude=(): copy.deepcopy(info))


@pytest.fixture(autouse=True)
def _current_commit(monkeypatch):
    """모든 테스트에서 지금 코드는 world의 실행 기록과 같은 커밋이다 (커밋 대조를 통과한다). 테스트가 바꿀 수 있다."""
    fake_commit(monkeypatch)


@pytest.fixture(scope="module")
def world(tmp_path_factory, cfg):
    """실행 기록 12개(3 fold x seed 2개 x A, B)를 src/train.py로 만들고(Tiny, CPU, 2 epoch) verify_checkpoint.py로
    확인한다. run_final_cv의 판정으로 6쌍이 모두 complete인 상태다."""
    root = tmp_path_factory.mktemp("eval_world")
    w = World(root, cfg)
    w.runs = root / "runs"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(T, "build_model", tiny_factory)
        mp.setattr(VC, "build_model", tiny_factory)
        fake_commit(mp)
        for f, s, m in E.expected_runs(w.cfg):
            code = T.main(["--fold", str(f), "--seed", str(s), "--model", m, "--run-group", GROUP, "--device", "cpu",
                           "--no-pretrained", "--config", str(w.cfg_path), "--plans-dir", str(w.plans),
                           "--runs-dir", str(w.runs)], sources=w.train_sources())
            assert code == 0
            code = VC.main([str(w.runs / GROUP / T.run_name(f, s, m)), "--device", "cpu", "--config", str(w.cfg_path),
                            "--plans-dir", str(w.plans)], sources=w.train_sources())
            assert code == VC.EXIT_PASS
    w.cfg_bytes = w.cfg_path.read_bytes()
    gate = E.check_runs_complete(w.cfg, w.cfg_bytes, w.runs / GROUP)
    assert gate["problems"] == [] and set(gate["states"].values()) == {FC.COMPLETE}
    return w


@pytest.fixture
def use_tiny(monkeypatch):
    monkeypatch.setattr(E, "build_model", tiny_factory)
    Tiny.calls = []


def fresh_runs(world, tmp_path):
    """학습 기록을 복사한 runs 폴더 (평가 산출물 없음)."""
    dst = tmp_path / "runs"
    shutil.copytree(world.runs, dst)
    return dst


def run_eval(world, runs, cmd, *extra, sources=None, config=None):
    args = [cmd, "--run-group", GROUP, "--runs-dir", str(runs), "--config", str(config or world.cfg_path)]
    if cmd == "predict":
        args += ["--device", "cpu"]
    return E.main(args + list(extra), sources=sources or world.sources())


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def eval_dir(runs):
    return Path(runs) / GROUP / "evaluation"


@pytest.fixture(scope="module")
def evaluated(world, tmp_path_factory):
    """predict와 metrics를 한 번 돌린 runs 폴더."""
    runs = tmp_path_factory.mktemp("evaluated") / "runs"
    shutil.copytree(world.runs, runs)
    with pytest.MonkeyPatch.context() as mp:
        fake_commit(mp)  # module 범위라 autouse fixture보다 먼저 돈다
        mp.setattr(E, "build_model", tiny_factory)
        Tiny.calls = []
        assert run_eval(world, runs, "predict") == 0
        calls = list(Tiny.calls)
        assert run_eval(world, runs, "metrics") == 0
    return runs, calls


# ---------- 예측 ----------
def test_predict_writes_oof_covering_every_clip_once(world, evaluated):
    runs, _ = evaluated
    rows = read_csv(eval_dir(runs) / E.OOF_FILE)
    assert len(rows) == len(world.manifest) * len(SEEDS) * 2
    for s in SEEDS:
        for m in E.MODELS:
            ids = [r["clip_id"] for r in rows if int(r["seed"]) == s and r["model"] == m]
            assert sorted(ids) == sorted(world.manifest.clip_ids)
    for r in rows:
        fold = world.folds[int(r["fold"])]
        assert r["speaker_id"] in fold.test and r["speaker_id"] not in fold.train | fold.val
        probs = [float(r[f"prob_{c}"]) for c in world.cfg["labels"]["class_names"]]
        assert math.isclose(sum(probs), 1.0, abs_tol=1e-12)
        assert int(r["pred_label_id"]) == int(np.argmax(probs))
        assert int(r["label_id"]) == world.manifest.label_of(r["clip_id"])
    meta = json.loads((eval_dir(runs) / E.PRED_META).read_text(encoding="utf-8"))
    for n in (E.OOF_FILE, E.MELD_FILE):
        assert meta["outputs_sha256"][n] == sha256_file(eval_dir(runs) / n)
    assert len(meta["runs"]) == 12 and meta["inference"]["dtype"] == "float32"
    assert meta["data"]["meld_n"] == MELD_N
    env = meta["eval_environment"]  # 평가 코드의 커밋과 패키지 (design.md 9절)
    assert (env["commit"], env["commit_source"], env["dirty"], env["training_code_commit"]) == (COMMIT, "env", None, COMMIT)
    assert env["packages_same_as_training"] is True and env["package_differences"] == {"training": {}}
    assert env["packages"] == {k: T.package_info()[k] for k in FC.PACKAGE_KEYS}
    menv = json.loads((eval_dir(runs) / E.METRICS_META).read_text(encoding="utf-8"))["eval_environment"]
    assert (menv["commit"], menv["training_code_commit"], menv["prediction_code_commit"]) == (COMMIT, COMMIT, COMMIT)
    assert menv["packages_same_as_training"] is True and menv["packages_same_as_prediction"] is True
    meld = read_csv(eval_dir(runs) / E.MELD_FILE)
    assert len(meld) == MELD_N * 12


def test_predict_uses_float32_and_only_x(evaluated):
    _, calls = evaluated
    assert calls, "모델이 불리지 않았다"
    for n_args, kwargs, dtype, autocast in calls:
        assert n_args == 2 and kwargs == [] and dtype == torch.float32 and autocast is False  # (x, n_real)만


def test_predictions_match_manual_inference_with_fold_train_stats(world, evaluated):
    """fold 1, seed 2027, B 모델을 직접 다시 만들어 그 fold train 통계로 정규화해 예측한 값과 같다."""
    runs, _ = evaluated
    f, s, m = 1, 2027, "B"
    best = T.load_checkpoint(Path(runs) / GROUP / T.run_name(f, s, m) / T.CKPT_DIR / T.BEST)
    net = Tiny(m, s)
    net.load_state_dict(best["model_state"])
    net.eval()
    st = world.stats_dicts[f]
    cache = LogMelCache(world.cache_dir, world.cfg, world.manifest.sha256)
    ids = world.manifest.clips_of(world.folds[f].test)
    x = torch.stack([make_input(cache.get(c), st["mean"], st["std"], 451, 0.0) for c in ids])
    n_real = torch.tensor([cache.get(c).shape[1] for c in ids])
    with torch.no_grad():
        logits = net.classify(net.forward_features(x, n_real)).numpy()
    p = np.exp(logits.astype(np.float64) - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    rows = {r["clip_id"]: r for r in read_csv(eval_dir(runs) / E.OOF_FILE)
            if (int(r["fold"]), int(r["seed"]), r["model"]) == (f, s, m)}
    names = world.cfg["labels"]["class_names"]
    for i, c in enumerate(ids):
        assert int(rows[c]["pred_label_id"]) == int(logits[i].argmax())
        assert [float(rows[c][f"prob_{n}"]) for n in names] == p[i].tolist()
    other = world.stats_dicts[0]  # 다른 fold 통계로 정규화하면 값이 달라진다 (위 대조가 의미 있음)
    assert (other["mean"], other["std"]) != (st["mean"], st["std"])


def test_no_overwrite(world, evaluated, use_tiny):
    runs, _ = evaluated
    before = {p.name: p.read_bytes() for p in eval_dir(runs).iterdir()}
    assert run_eval(world, runs, "predict") == E.EXIT_REFUSED
    assert run_eval(world, runs, "metrics") == E.EXIT_REFUSED
    assert {p.name: p.read_bytes() for p in eval_dir(runs).iterdir()} == before


def test_write_all_new_refuses_any_existing(tmp_path):
    (tmp_path / "b.csv").write_bytes(b"old")
    with pytest.raises(E.EvalError):
        E.write_all_new(tmp_path, [("a.csv", b"1"), ("b.csv", b"2")])
    assert not (tmp_path / "a.csv").exists() and (tmp_path / "b.csv").read_bytes() == b"old"


# ---------- 관문: run_final_cv의 판정으로 모든 쌍이 complete, 실패 기록 없음, 환경 하나 ----------
LAST = (2, 2027)  # 합성 계획의 마지막 쌍 (seed 2027, fold 2)


def _edit_meta(d, fn):
    meta = json.loads((d / T.RUN_META).read_text(encoding="utf-8"))
    fn(meta)
    (d / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")


def _last_b(g):
    return g / T.run_name(*LAST, "B")


def _drop_run(g):
    shutil.rmtree(_last_b(g))


def _failure(g):
    (_last_b(g) / T.FAILURE).write_text("{}", encoding="utf-8")


def _stopped(g):
    _edit_meta(_last_b(g), lambda m: m["sessions"][-1]["end"].update(status="stopped_after_epoch"))


def _short_log(g):
    lines = (_last_b(g) / T.TRAIN_LOG).read_text(encoding="utf-8").splitlines(keepends=True)
    (_last_b(g) / T.TRAIN_LOG).write_text("".join(lines[:-1]), encoding="utf-8")


def _verify_fail(g):
    """45 epoch를 끝냈는데 확인(verify_checkpoint)만 fail로 끝난 쌍 (검토자 재현 1의 앞 절반)."""
    d = _last_b(g)
    (d / VC.VERIFY_DIR / "verify_20261210T235959Z.json").write_text(json.dumps(
        {"status": "fail", "best_sha256": sha256_file(d / T.CKPT_DIR / T.BEST), "last_epoch": 2,
         "checked_at": "2026-12-10T23:59:59+00:00"}), encoding="utf-8")


def _no_verify(g):
    shutil.rmtree(_last_b(g) / VC.VERIFY_DIR)


def _final_cv_failure(g):
    """run_final_cv가 쓴 실패 기록만 있다 (실행 폴더는 멀쩡하다)."""
    (g / FC.FAILURE_DIR).mkdir()
    (g / FC.FAILURE_DIR / f"fold{LAST[0]}_seed{LAST[1]}_20261210T000000Z.json").write_text(json.dumps(
        {"kind": "verify", "reason": "verify fail"}), encoding="utf-8")


def _unnamed_failure_file(g):
    (g / FC.FAILURE_DIR).mkdir()
    (g / FC.FAILURE_DIR / "note.json").write_text("{}", encoding="utf-8")


def _failed_pair_result(g):
    d = g / FC.RP.LOG_DIR / f"fold{LAST[0]}_seed{LAST[1]}" / "20261210T000000Z_train"
    d.mkdir(parents=True)
    (d / FC.RP.RESULT_FILE).write_text(json.dumps(
        {"mode": "train", "exit_code": FC.RP.EXIT_PROCESS_FAILED, "timeout": {"seconds": 10, "timed_out": True},
         "processes": {"A": {"returncode": 0}, "B": {"returncode": -9}}}), encoding="utf-8")


def _both(g, fn, pair=(0, 2026)):
    for m in E.MODELS:
        _edit_meta(g / T.run_name(*pair, m), fn)


def _other_commit(g):
    """한 쌍의 두 실행이 다른 커밋으로 돌았다 (쌍 안에서는 같아 check_pair는 통과한다. 검토자 재현 2)."""
    _both(g, lambda m: [x["code"].update(commit="0" * 40) for x in m["sessions"]])


def _dirty(g):
    _both(g, lambda m: [x["code"].update(dirty=True) for x in m["sessions"]])


def _other_packages(g):
    _both(g, lambda m: [x["packages"].update(torch="9.9.9") for x in m["sessions"]])


def _outside_plan(g):
    shutil.copytree(g / T.run_name(0, 2026, "A"), g / "fold0_seed1999_A")


IMAGE = "example.org/cuda:13.2.1-base@sha256:" + "ab" * 32


def _other_device(g):
    """한 쌍의 두 실행이 다른 장치(GPU 종류)에서 돌았다 (쌍 안에서는 같다)."""
    _both(g, lambda m: [x["device"].update(name="Other GPU") for x in m["sessions"]])


def _mixed_container_image(g):
    """한 쌍의 기록에만 컨테이너 이미지가 있다 (다른 실행의 세션에는 없다)."""
    _both(g, lambda m: [x.update(external={**(x.get("external") or {}), "container_image": IMAGE})
                        for x in m["sessions"]])


GATE_CASES = {
    "drop_run": (_drop_run, "fold 2 seed 2027: run_final_cv 판정 blocked"),
    "failure_json": (_failure, "fold 2 seed 2027: run_final_cv 판정 failed"),
    "stopped": (_stopped, "fold 2 seed 2027: run_final_cv 판정 interrupted"),
    "short_log": (_short_log, "fold 2 seed 2027: run_final_cv 판정 interrupted"),
    "verify_fail": (_verify_fail, "verify_checkpoint 결과가 fail"),
    "no_verify": (_no_verify, "verify pass 기록이 없다"),
    "final_cv_failure": (_final_cv_failure, "final_cv_failures/에 실패 기록 1개"),
    "unnamed_failure_file": (_unnamed_failure_file, "final_cv_failures/에 실패 기록 1개"),
    "failed_pair_result": (_failed_pair_result, "run_pair.py 종료 코드 3"),
    "other_commit": (_other_commit, "code_commit가 하나가 아니다"),
    "dirty": (_dirty, "커밋되지 않은 변경(dirty)"),
    "other_packages": (_other_packages, "packages가 하나가 아니다"),
    "outside_plan": (_outside_plan, "계획(설정의 fold와 seed) 밖의 실행 폴더"),
    "other_device": (_other_device, "device_name가 하나가 아니다"),
    "mixed_container_image": (_mixed_container_image, "external.container_image가 하나가 아니다"),
}


@pytest.mark.parametrize("case", sorted(GATE_CASES))
def test_gate_refuses_before_opening_model_or_data(world, tmp_path, monkeypatch, capsys, case):
    mutate, want = GATE_CASES[case]
    runs = fresh_runs(world, tmp_path)
    mutate(runs / GROUP)

    def boom(*a, **k):
        raise AssertionError("관문을 통과하지 못했는데 모델이나 데이터를 열었다")

    for name in ("build_model", "EvalData", "LogMelCache", "infer"):
        monkeypatch.setattr(E, name, boom)
    capsys.readouterr()
    assert run_eval(world, runs, "predict") == E.EXIT_NOT_READY
    assert want in capsys.readouterr().err
    assert not eval_dir(runs).exists()


def test_reviewer_probe_verify_fail_and_failure_record_now_refused(world, tmp_path, monkeypatch, use_tiny):
    """검토자 재현 1: 마지막 쌍이 45 epoch를 끝냈고 verify만 fail이라 final_cv_failures/에 기록이 있다. 전에는 종료
    코드 0으로 OOF와 MELD 예측을 썼다. design.md 9절에 따라 아무 예측도 만들지 않는다."""
    runs = fresh_runs(world, tmp_path)
    _verify_fail(runs / GROUP)
    _final_cv_failure(runs / GROUP)
    gate = E.check_runs_complete(world.cfg, world.cfg_bytes, runs / GROUP)
    assert gate["states"]["fold 2 seed 2027"] == FC.FAILED
    assert run_eval(world, runs, "predict") == E.EXIT_NOT_READY and not Tiny.calls
    assert not eval_dir(runs).exists()


def test_reviewer_probe_pair_under_other_commit_now_refused(world, tmp_path, use_tiny):
    """검토자 재현 2: 한 쌍이 다른 커밋으로 돌았다 (쌍 판정은 complete). 실행 기록의 커밋이 하나가 아니라 멈춘다."""
    runs = fresh_runs(world, tmp_path)
    _other_commit(runs / GROUP)
    gate = E.check_runs_complete(world.cfg, world.cfg_bytes, runs / GROUP)
    assert set(gate["states"].values()) == {FC.COMPLETE}  # 쌍 판정만으로는 잡히지 않는다
    assert any("code_commit" in p for p in gate["problems"])
    assert run_eval(world, runs, "predict") == E.EXIT_NOT_READY and not Tiny.calls


def test_gate_lists_every_problem_and_records_environment(world, tmp_path):
    runs = fresh_runs(world, tmp_path)
    shutil.rmtree(runs / GROUP / T.run_name(0, 2026, "A"))
    (runs / GROUP / T.run_name(1, 2027, "A") / T.FAILURE).write_text("{}", encoding="utf-8")
    probs = E.check_runs_complete(world.cfg, world.cfg_bytes, runs / GROUP)["problems"]
    assert any(p.startswith("fold 0 seed 2026:") for p in probs) and any(p.startswith("fold 1 seed 2027:") for p in probs)
    ok = E.check_runs_complete(world.cfg, world.cfg_bytes, world.runs / GROUP)
    assert ok["problems"] == [] and ok["environment"]["code_commit"] == ["test-commit"]
    assert len(ok["environment"]["config_sha256"]) == 1


def test_gate_require_record(world, tmp_path, use_tiny, capsys):
    """predict --require-record container_image: 모든 세션에 비지 않은 값으로 있고 하나여야 관문을 통과한다. 주지 않으면
    기록이 없어도 통과한다 (기존 실행). 평가 장치의 이름은 대조하지 않고 기록만 한다."""
    runs = fresh_runs(world, tmp_path)
    assert E.check_runs_complete(world.cfg, world.cfg_bytes, runs / GROUP)["problems"] == []
    capsys.readouterr()
    assert run_eval(world, runs, "predict", "--require-record", "container_image") == E.EXIT_NOT_READY
    assert "external 기록 container_image가 없거나 비었다" in capsys.readouterr().err
    assert not eval_dir(runs).exists() and not Tiny.calls
    for d in sorted((runs / GROUP).iterdir()):
        if d.is_dir() and FC.RUN_DIR_RE.fullmatch(d.name):
            _edit_meta(d, lambda m: [x.update(external={"container_image": IMAGE}) for x in m["sessions"]])
    gate = E.check_runs_complete(world.cfg, world.cfg_bytes, runs / GROUP, ("container_image",))
    assert gate["problems"] == [] and gate["environment"]["external.container_image"] == [IMAGE]
    assert run_eval(world, runs, "predict", "--require-record", "container_image") == 0
    gate_meta = json.loads((eval_dir(runs) / E.PRED_META).read_text(encoding="utf-8"))["runs_gate"]
    assert gate_meta["required_records"] == ["container_image"]
    assert gate_meta["environment"]["external.container_image"] == [IMAGE]
    assert gate_meta["environment"]["device_name"] == [T.device_info(torch.device("cpu"))["name"]]


# ---------- 평가 코드의 커밋 (design.md 9절) ----------
D19_CASES = {
    "other_commit": (dict(commit="0" * 40), f"지금 코드 커밋 {'0' * 40}가 학습 기록의 커밋 {COMMIT}와 다르다"),
    "dirty": (dict(dirty=True), "지금 작업 트리에 커밋되지 않은 변경이 있다 (dirty)"),
    "unknown": (dict(commit=None), "지금 코드의 커밋을 알 수 없다 (unknown)"),
}


def _no_open(monkeypatch):
    """커밋 대조에서 멈추면 모델, 데이터, 예측 파일을 열지도 쓰지도 않는다."""
    def boom(*a, **k):
        raise AssertionError("커밋 대조를 통과하지 못했는데 모델이나 데이터를 열었거나 파일을 썼다")

    for name in ("build_model", "EvalData", "LogMelCache", "infer", "load_manifest", "load_predictions",
                 "read_agreement", "compute_metrics", "write_all_new"):
        monkeypatch.setattr(E, name, boom)


def _predicted(evaluated, tmp_path):
    """predict만 끝난 runs 폴더 (지표 파일을 지운 사본)."""
    runs = tmp_path / "runs"
    shutil.copytree(evaluated[0], runs)
    for n in E.METRIC_FILES:
        (eval_dir(runs) / n).unlink()
    return runs


@pytest.mark.parametrize("case", sorted(D19_CASES))
def test_predict_refuses_other_dirty_or_unknown_commit(world, tmp_path, monkeypatch, capsys, case):
    """지금 코드가 학습 기록과 다른 커밋이거나 dirty이거나 unknown이면 모델과 데이터를 열기 전에 멈춘다 (종료 코드 1)."""
    kw, want = D19_CASES[case]
    runs = fresh_runs(world, tmp_path)
    fake_commit(monkeypatch, **{"commit": COMMIT, **kw})
    _no_open(monkeypatch)
    capsys.readouterr()
    assert run_eval(world, runs, "predict") == E.EXIT_NOT_READY
    assert want in capsys.readouterr().err
    assert not eval_dir(runs).exists()


@pytest.mark.parametrize("case", sorted(D19_CASES) + ["other_prediction_commit"])
def test_metrics_refuses_other_dirty_or_unknown_commit(world, evaluated, tmp_path, monkeypatch, capsys, case):
    """metrics도 같다. 지금 코드가 예측 때(predictions_meta.json) 커밋과 달라도 멈춘다. 아무것도 쓰지 않는다."""
    runs = _predicted(evaluated, tmp_path)
    if case == "other_prediction_commit":
        p = eval_dir(runs) / E.PRED_META
        pm = json.loads(p.read_text(encoding="utf-8"))
        pm["eval_environment"]["commit"] = "1" * 40
        p.write_text(json.dumps(pm), encoding="utf-8")
        want = f"지금 코드 커밋 {COMMIT}가 예측 때 커밋 {'1' * 40}와 다르다"
    else:
        kw, want = D19_CASES[case]
        fake_commit(monkeypatch, **{"commit": COMMIT, **kw})
    before = {q.name: q.read_bytes() for q in eval_dir(runs).iterdir()}
    _no_open(monkeypatch)
    capsys.readouterr()
    assert run_eval(world, runs, "metrics") == E.EXIT_NOT_READY
    assert want in capsys.readouterr().err
    assert {q.name: q.read_bytes() for q in eval_dir(runs).iterdir()} == before
    assert sorted(before) == sorted(E.PRED_FILES)


def test_package_difference_is_recorded_not_refused(world, tmp_path, monkeypatch, capsys, use_tiny):
    """패키지 버전만 학습 기록과 다르면 멈추지 않고 경고 줄을 출력하고 meta의 eval_environment에 남긴다.
    지금 코드는 git 출처의 깨끗한 작업 트리다 (학습 기록은 환경변수 출처지만 커밋이 같다)."""
    runs = fresh_runs(world, tmp_path)
    fake_commit(monkeypatch, dirty=False)
    real_info = T.package_info
    real = real_info()
    monkeypatch.setattr(T, "package_info", lambda: {**real, "torch": "9.9.9"})
    capsys.readouterr()
    assert run_eval(world, runs, "predict") == 0
    out = capsys.readouterr().out
    assert "경고: 평가 환경의 패키지 버전이 기록과 다르다" in out and "training: torch 지금 9.9.9" in out
    env = json.loads((eval_dir(runs) / E.PRED_META).read_text(encoding="utf-8"))["eval_environment"]
    assert (env["commit"], env["commit_source"], env["dirty"], env["training_code_commit"]) == (COMMIT, "git", False, COMMIT)
    assert env["packages"]["torch"] == "9.9.9" and env["packages_same_as_training"] is False
    assert env["package_differences"] == {"training": {"torch": {"current": "9.9.9", "recorded": [real["torch"]]}}}
    assert env["training_packages"] == [{k: real[k] for k in FC.PACKAGE_KEYS}]
    assert run_eval(world, runs, "metrics") == 0  # 같은 환경: 예측 때와 같고 학습 기록과 다르다
    menv = json.loads((eval_dir(runs) / E.METRICS_META).read_text(encoding="utf-8"))["eval_environment"]
    assert menv["packages_same_as_training"] is False and menv["packages_same_as_prediction"] is True
    assert menv["prediction_code_commit"] == COMMIT and menv["package_differences"]["prediction"] == {}
    for n in E.METRIC_FILES:  # 원래 패키지로 지표만 다시: 학습 기록과 같고 예측 때와 다르다 (역시 멈추지 않는다)
        (eval_dir(runs) / n).unlink()
    monkeypatch.setattr(T, "package_info", real_info)
    capsys.readouterr()
    assert run_eval(world, runs, "metrics") == 0
    assert "prediction: torch 지금 " + str(real["torch"]) in capsys.readouterr().out
    menv = json.loads((eval_dir(runs) / E.METRICS_META).read_text(encoding="utf-8"))["eval_environment"]
    assert menv["packages_same_as_training"] is True and menv["packages_same_as_prediction"] is False
    assert menv["package_differences"]["prediction"] == {"torch": {"current": real["torch"], "recorded": ["9.9.9"]}}


def test_commit_problems_rules():
    """평가 코드 커밋 규칙 단위 확인. 환경변수 출처(dirty None)는 run_final_cv와 같이 막지 않는다."""
    ok = {"commit": "c1", "commit_source": "git", "dirty": False}
    assert E.commit_problems(ok, ["c1"]) == [] and E.commit_problems(ok, ["c1"], "c1", after_predict=True) == []
    assert E.commit_problems({**ok, "commit_source": "env", "dirty": None}, ["c1"]) == []
    assert len(E.commit_problems({**ok, "dirty": True}, ["c1"])) == 1
    assert len(E.commit_problems({**ok, "commit": "unknown"}, ["unknown"])) == 1
    assert "하나가 아니다" in E.commit_problems(ok, ["c1", "c2"])[0]
    assert "하나가 아니다" in E.commit_problems(ok, [])[0]
    assert "예측 때 커밋 None" in E.commit_problems(ok, ["c1"], None, after_predict=True)[0]


# ---------- 식별 정보 대조 ----------
def _refused(world, runs, monkeypatch, want=E.EXIT_REFUSED, **kw):
    called = []
    monkeypatch.setattr(E, "infer", lambda *a, **k: called.append(1))
    code = run_eval(world, runs, "predict", **kw)
    assert code == want and not called
    assert not eval_dir(runs).exists() or not any(eval_dir(runs).iterdir())


def test_refuses_changed_manifest(world, tmp_path, monkeypatch, use_tiny, capsys):
    """manifest가 바뀌면 그 manifest로 만든 캐시와 통계가 있어도 학습 때 기록한 manifest sha256과 달라 멈춘다."""
    runs = fresh_runs(world, tmp_path)
    m = tmp_path / "manifest.csv"
    m.write_text(world.manifest_path.read_text(encoding="utf-8").replace(",0.8,", ",0.81,", 1), encoding="utf-8")
    _refused(world, runs, monkeypatch, sources=world.sources(manifest_path=m))  # 옛 캐시와 맞지 않아 멈춘다
    man = load_manifest(world.cfg, path=m, verify_meta=False)
    old = LogMelCache(world.cache_dir, world.cfg, world.manifest.sha256)
    cdir = tmp_path / "cache2"
    write_array_cache(cdir, world.cfg, man.sha256, [(c, old.get(c)) for c in man.clip_ids])
    cache = LogMelCache(cdir, world.cfg, man.sha256)
    sp = tmp_path / "stats2.json"
    sp.write_text(json.dumps({"folds": [compute_norm_stats(cache, world.folds[f], man).to_dict() for f in FOLDS]}),
                  encoding="utf-8")
    capsys.readouterr()
    _refused(world, runs, monkeypatch, sources=world.sources(manifest_path=m, cache_dir=cdir, stats_path=sp))
    assert "manifest sha256이 학습 때와 다르다" in capsys.readouterr().err


def test_refuses_changed_fold_file(world, tmp_path, monkeypatch, use_tiny):
    runs = fresh_runs(world, tmp_path)
    d = tmp_path / "folds"
    shutil.copytree(world.folds_dir, d)
    p = d / "fold_1.json"
    p.write_text(json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=2), encoding="utf-8")  # 내용 같고 바이트 다름
    _refused(world, runs, monkeypatch, sources=world.sources(folds_dir=d))


def test_refuses_other_fold_stats(world, tmp_path, monkeypatch, use_tiny):
    runs = fresh_runs(world, tmp_path)
    swapped = copy.deepcopy(world.stats_dicts)
    swapped[0] = {**world.stats_dicts[1], "fold_id": 0}  # fold 0 자리에 fold 1 train 통계
    p = tmp_path / "norm_stats.json"
    p.write_text(json.dumps({"folds": swapped}), encoding="utf-8")
    _refused(world, runs, monkeypatch, sources=world.sources(stats_path=p))


def test_refuses_changed_config(world, tmp_path, monkeypatch, use_tiny, capsys):
    """학습 때와 다른 설정 파일이면 관문(run_final_cv 판정: 설정 사본과 식별 정보의 sha256)에서 멈춘다."""
    runs = fresh_runs(world, tmp_path)
    c = tmp_path / "config.yaml"
    c.write_bytes(world.cfg_path.read_bytes() + b"# changed\n")
    capsys.readouterr()
    _refused(world, runs, monkeypatch, want=E.EXIT_NOT_READY, config=c)
    assert "설정 sha256이 지금 설정 파일과 다르다" in capsys.readouterr().err


def test_refuses_checkpoint_not_chosen_by_val(world, tmp_path, monkeypatch, use_tiny):
    """val_metrics.jsonl에서 val Macro-F1이 처음 최대인 epoch가 best.pt의 epoch와 다르면 멈춘다."""
    runs = fresh_runs(world, tmp_path)
    d = runs / GROUP / T.run_name(0, 2026, "A")
    best = T.load_checkpoint(d / T.CKPT_DIR / T.BEST)
    rows = [json.loads(x) for x in (d / T.VAL_LOG).read_text(encoding="utf-8").splitlines()]
    other = 1 if best["epoch"] == 2 else 2
    for r in rows:
        r["value"] = 0.9 if r["epoch"] == other else 0.1
    (d / T.VAL_LOG).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    _refused(world, runs, monkeypatch)


def test_meld_dataset_rejects_other_fold_stats(world):
    from src.audio_features import load_norm_stats
    ml = load_meld_list(world.cfg, world.meld_list, world.meld_meta)
    cache = LogMelCache(world.meld_cache, world.cfg, ml.sha256)
    st1 = load_norm_stats(world.stats_path, 1)
    ds = MeldLogMelDataset(world.cfg, ml, cache, st1, 1)
    assert len(ds) == MELD_N and set(ds[0]) == {"x", "n_real", "label", "clip_id"}  # 화자 정보 없음
    with pytest.raises(ValueError):
        MeldLogMelDataset(world.cfg, ml, cache, st1, 0)
    with pytest.raises(ValueError):
        CremaLogMelDataset(world.cfg, world.folds[0], "test", world.manifest,
                           LogMelCache(world.cache_dir, world.cfg, world.manifest.sha256), st1)


def test_meld_list_sha_must_match_meta(world, tmp_path):
    p = tmp_path / world.meld_list.name
    p.write_bytes(world.meld_list.read_bytes().replace(b"Joey", b"Jory"))
    with pytest.raises(ValueError):
        load_meld_list(world.cfg, p, world.meld_meta)


# ---------- 화자 누수 ----------
def test_check_test_rows_rejects_non_test_speaker(world):
    fold = world.folds[0]
    E.check_test_rows(world.manifest.clips_of(fold.test), fold, world.manifest)
    for role in ("train", "val"):
        with pytest.raises(LeakageError):
            E.check_test_rows(world.manifest.clips_of(fold.test) + world.manifest.clips_of(fold.speakers(role))[:1],
                              fold, world.manifest)


def test_predict_stops_when_dataset_yields_val_speakers(world, tmp_path, monkeypatch, use_tiny):
    runs = fresh_runs(world, tmp_path)
    real = E.CremaLogMelDataset
    monkeypatch.setattr(E, "CremaLogMelDataset", lambda cfg, fold, role, *a, **k: real(cfg, fold, "val", *a, **k))
    assert run_eval(world, runs, "predict") == E.EXIT_REFUSED
    assert not eval_dir(runs).exists()


def test_metrics_side_rejects_row_from_wrong_fold(world, evaluated):
    runs, _ = evaluated
    rows = read_csv(eval_dir(runs) / E.OOF_FILE)
    E._check_oof(rows, world.manifest, world.folds, SEEDS, 6)
    bad = [dict(r) for r in rows]
    bad[0]["fold"] = str((int(bad[0]["fold"]) + 1) % 3)
    with pytest.raises(LeakageError):
        E._check_oof(bad, world.manifest, world.folds, SEEDS, 6)
    dup = rows + rows[:1]
    with pytest.raises(E.EvalError):
        E._check_oof(dup, world.manifest, world.folds, SEEDS, 6)


def _loaded(world, runs):
    cfg, _, sha = E._config(world.cfg_path)
    return cfg, E.load_predictions(cfg, sha, Path(runs) / GROUP, world.sources())


def test_metrics_refuses_oof_missing_a_clip(world, evaluated):
    """(seed, model) 하나에서 clip 하나가 빠지거나 다른 clip으로 바뀐 OOF로는 지표를 계산하지 않는다."""
    runs, _ = evaluated
    cfg, (pm, oof, meld_rows, man, folds, meld, agr) = _loaded(world, runs)
    assert E.compute_metrics(cfg, pm, oof, meld_rows, man, folds, meld, agr)  # 원본은 통과
    key = lambda r: (r["seed"], r["model"])  # noqa: E731
    k0 = key(oof[0])
    same = [i for i, r in enumerate(oof) if key(r) == k0]
    missing = [r for i, r in enumerate(oof) if i != same[-1]]
    with pytest.raises(E.EvalError, match="덮지 않는다"):
        E.compute_metrics(cfg, pm, missing, meld_rows, man, folds, meld, agr)
    swapped = [dict(r) for r in oof]  # 같은 fold의 다른 clip을 두 번 (개수는 같고 한 clip이 빠진다)
    a, b = next((i, j) for i in same for j in same if i < j and oof[i]["fold"] == oof[j]["fold"])
    swapped[b] = {**swapped[a]}
    with pytest.raises(E.EvalError, match="두 번 예측했다"):
        E.compute_metrics(cfg, pm, swapped, meld_rows, man, folds, meld, agr)


def test_metrics_refuses_speaker_without_s1_clips(world, evaluated):
    """S1에 표본이 하나도 없는 화자가 있으면 값을 채워 넣지 않고 그 화자를 밝혀 멈춘다."""
    runs, _ = evaluated
    cfg, (pm, oof, meld_rows, man, folds, meld, agr) = _loaded(world, runs)
    agr = {c: (0.0 if man.speaker_of(c) == "9003" else v) for c, v in agr.items()}
    with pytest.raises(E.EvalError, match=r"cremad_s1: 표본이 없는 화자 \['9003'\]"):
        E.compute_metrics(cfg, pm, oof, meld_rows, man, folds, meld, agr)


def test_s1_count_on_real_manifest(cfg):
    """예측을 쓰지 않는 데이터 감사. 고정 manifest에서 지표 코드의 S1(agreement >= 0.5)은 5,794개이고 agreement가
    정확히 0.5인 794개를 모두 포함한다. 화자 91명 모두 S1 clip이 있다 (S1 화자별 Accuracy에 빈 화자가 없다)."""
    man = load_manifest(cfg)  # manifests/의 고정 파일 (meta의 sha256과 대조)
    agr = E.read_agreement(man)
    clips = list(man.clip_ids)
    mask = E.s1_mask(clips, agr, cfg)
    half = np.array([agr[c] == 0.5 for c in clips])
    assert cfg["evaluation"]["s1_min_agreement"] == 0.5
    assert len(clips) == 6783 and int(mask.sum()) == 5794
    assert int(half.sum()) == 794 and mask[half].all()
    assert int((np.array([agr[c] for c in clips]) > 0.5).sum()) == 5794 - 794
    assert {man.speaker_of(c) for c, m in zip(clips, mask) if m} == set(man.speakers) and len(man.speakers) == 91


def test_infer_rejects_non_float32_logits(world):
    class Half(Tiny):
        def classify(self, h):
            return super().classify(h).double()

    ml = load_meld_list(world.cfg, world.meld_list, world.meld_meta)
    from src.audio_features import load_norm_stats
    ds = MeldLogMelDataset(world.cfg, ml, LogMelCache(world.meld_cache, world.cfg, ml.sha256),
                           load_norm_stats(world.stats_path, 0), 0)
    with pytest.raises(E.EvalError):
        E.infer(Half("A", 1), ds, torch.device("cpu"), 4)


# ---------- 지표 ----------
def _summary(runs):
    return read_csv(eval_dir(runs) / E.SUMMARY_FILE)


def _pick(rows, ds, metric, model, seed):
    hit = [r for r in rows if (r["dataset"], r["metric"], r["model"], r["seed"]) == (ds, metric, model, str(seed))]
    assert len(hit) == 1, (ds, metric, model, seed)
    return hit[0]


def test_primary_metric_definition(world, evaluated):
    runs, _ = evaluated
    oof = read_csv(eval_dir(runs) / E.OOF_FILE)
    summ = _summary(runs)
    prim = [r for r in summ if r["primary"] == "1"]
    assert len(prim) == 1
    p = prim[0]
    assert (p["dataset"], p["metric"], p["model"], p["seed"]) == ("cremad_s0", "macro_f1", "B_minus_A", "mean")
    diffs = []
    for s in SEEDS:
        f1 = {}
        for m in E.MODELS:
            rs = [r for r in oof if int(r["seed"]) == s and r["model"] == m]
            f1[m] = classification_metrics([int(r["label_id"]) for r in rs], [int(r["pred_label_id"]) for r in rs], 6)[
                "macro_f1"]
            assert math.isclose(float(_pick(summ, "cremad_s0", "macro_f1", m, s)["value"]), f1[m], abs_tol=1e-12)
        diffs.append(f1["B"] - f1["A"])
        assert math.isclose(float(_pick(summ, "cremad_s0", "macro_f1", "B_minus_A", s)["value"]), diffs[-1],
                            abs_tol=1e-12)
    assert math.isclose(float(p["value"]), float(np.mean(diffs)), abs_tol=1e-12)
    lo, hi = float(p["ci_low"]), float(p["ci_high"])
    assert lo <= hi and p["ci_low_gt_0"] == ("1" if lo > 0 else "0") and p["n_resamples"] == "300"
    meta = json.loads((eval_dir(runs) / E.METRICS_META).read_text(encoding="utf-8"))
    assert meta["primary"]["value"] == float(p["value"]) and meta["primary"]["ci_low_gt_0"] == (lo > 0)
    assert meta["bootstrap"]["resamples"] == 300 and meta["bootstrap"]["seed"] == world.cfg["evaluation"]["bootstrap_seed"]
    assert meta["meld_ci"]["unit"] == "dialogue_id"  # 설정의 확정 값 (design.md 8절)


def test_s1_and_speaker_rows(world, evaluated):
    runs, _ = evaluated
    oof = read_csv(eval_dir(runs) / E.OOF_FILE)
    summ = _summary(runs)
    s1 = {r[0] for r in csv.reader(open(world.manifest_path, encoding="utf-8")) if r[4] in ("0.8",)}
    for s in SEEDS:
        rs = [r for r in oof if int(r["seed"]) == s and r["model"] == "A" and r["clip_id"] in s1]
        ref = classification_metrics([int(r["label_id"]) for r in rs], [int(r["pred_label_id"]) for r in rs], 6)
        assert math.isclose(float(_pick(summ, "cremad_s1", "uar", "A", s)["value"]), ref["uar"], abs_tol=1e-12)
    for ds in ("cremad_s0", "cremad_s1"):
        for metric in ("speaker_acc_mean", "speaker_acc_iqr", "speaker_acc_bottom25_mean", "uar"):
            r = _pick(summ, ds, metric, "B_minus_A", "mean")
            assert r["ci_low"] != "" and r["ci_low_gt_0"] in ("0", "1")
    spk = read_csv(eval_dir(runs) / E.SPEAKER_FILE)
    assert len(spk) == 2 * len(SPEAKERS) * len(SEEDS) * 2
    assert all(int(r["n"]) == 6 for r in spk if r["dataset"] == "cremad_s0")


def test_meld_rows_are_fold_means(world, evaluated):
    runs, _ = evaluated
    meld = read_csv(eval_dir(runs) / E.MELD_FILE)
    summ = _summary(runs)
    for s in SEEDS:
        vals = {}
        for m in E.MODELS:
            per = []
            for f in FOLDS:
                rs = [r for r in meld if (int(r["fold"]), int(r["seed"]), r["model"]) == (f, s, m)]
                per.append(classification_metrics([int(r["label_id"]) for r in rs],
                                                  [int(r["pred_label_id"]) for r in rs], 6)["macro_f1"])
            vals[m] = per
            assert math.isclose(float(_pick(summ, "meld", "macro_f1", m, s)["value"]), float(np.mean(per)),
                                abs_tol=1e-12)
    r = _pick(summ, "meld", "macro_f1", "B_minus_A", "mean")
    lo, hi = float(r["ci_low"]), float(r["ci_high"])  # 설정의 단위(dialogue_id)로 신뢰구간이 나온다 (design.md 8절)
    assert lo <= hi and r["ci_low_gt_0"] == ("1" if lo > 0 else "0") and r["n_resamples"] == "300"
    assert _pick(summ, "meld", "macro_f1", "A", "n_models")["value"] == "6"
    by_model = read_csv(eval_dir(runs) / E.MELD_MODEL_FILE)
    assert len(by_model) == 12


def test_metrics_reproducible_and_no_meld_ci_when_unit_null(world, evaluated, tmp_path):
    """같은 예측이면 지표 파일이 바이트 단위로 같다. 설정의 MELD 단위(dialogue_id)로 신뢰구간이 나오고, 단위를 null로 두면 나오지 않는다."""
    runs, _ = evaluated
    other = tmp_path / "runs"
    shutil.copytree(runs, other)
    for n in E.METRIC_FILES:
        (eval_dir(other) / n).unlink()
    assert run_eval(world, other, "metrics") == 0
    for n in E.METRIC_FILES:
        assert (eval_dir(other) / n).read_bytes() == (eval_dir(runs) / n).read_bytes(), n
    assert world.cfg["evaluation"]["meld_bootstrap_unit"] == "dialogue_id"
    r0 = _pick(_summary(runs), "meld", "uar", "B_minus_A", "mean")
    assert r0["ci_low"] != "" and r0["n_resamples"] == "300"
    assert json.loads((eval_dir(runs) / E.METRICS_META).read_text(encoding="utf-8"))["meld_ci"]["n_clusters"] == 4
    # 단위를 바꾼 설정은 예측 때 설정과 sha256이 달라 metrics가 받지 않는다 -> 함수로 직접 본다
    cfg2 = copy.deepcopy(world.cfg)
    cfg2["evaluation"]["meld_bootstrap_unit"] = None
    pm, oof, meld, manifest, folds, ml, agreement = E.load_predictions(world.cfg, sha256_file(world.cfg_path),
                                                                         runs / GROUP, world.sources())
    files = dict(E.compute_metrics(cfg2, pm, oof, meld, manifest, folds, ml, agreement))
    import io
    rows = list(csv.DictReader(io.StringIO(files[E.SUMMARY_FILE].decode("utf-8"))))
    r = _pick(rows, "meld", "uar", "B_minus_A", "mean")
    assert r["ci_low"] == "" and r["ci_low_gt_0"] == ""  # 단위가 없으면 신뢰구간 없음
    assert json.loads(files[E.METRICS_META])["meld_ci"]["unit"] is None
    # CREMA-D 행은 MELD 단위와 관계없이 같다
    base = {(x["dataset"], x["metric"], x["model"], x["seed"]): x for x in _summary(runs) if x["dataset"] != "meld"}
    assert {k: v for k, v in base.items()} == {(x["dataset"], x["metric"], x["model"], x["seed"]): x for x in rows
                                               if x["dataset"] != "meld"}


def test_failure_cases(world, evaluated):
    runs, _ = evaluated
    rows = read_csv(eval_dir(runs) / E.FAILURE_FILE)
    spk = [r for r in rows if r["kind"] == "speaker_bottom25"]
    assert len(spk) == 2 * math.ceil(len(SPEAKERS) / 4)
    oof = read_csv(eval_dir(runs) / E.OOF_FILE)
    for r in (x for x in rows if x["kind"] == "clip_wrong_all_seeds"):
        preds = [x for x in oof if x["clip_id"] == r["clip_id"] and x["model"] == r["model"]]
        assert len(preds) == len(SEEDS) and all(x["pred_label_id"] != x["label_id"] for x in preds)


def test_metrics_requires_finished_predictions(world, tmp_path):
    runs = fresh_runs(world, tmp_path)
    assert run_eval(world, runs, "metrics") == E.EXIT_REFUSED


def test_package_differences_skip_late_keys_missing_from_all_records():
    """transformers, safetensors(E3부터 기록)는 기록 가운데 하나라도 키가 있을 때만 비교한다 (v2 기록의 평가 결과가 같다)."""
    pk = {"python": "3.12.14", "torch": "2.15.0"}
    late = {"transformers": "5.27.1", "safetensors": "0.8.0"}
    assert E.package_differences({**pk, **late}, [pk, pk]) == {}
    assert E.package_differences({**pk, **late}, [{**pk, **late}]) == {}
    assert E.package_differences({**pk, **late}, [{**pk, **late, "transformers": "5.0.0"}]) == {
        "transformers": {"current": "5.27.1", "recorded": ["5.0.0"]}}
    assert set(E.package_differences({**pk, **late}, [pk, {**pk, **late}])) == set(late)  # 섞이면 본다
    assert set(E.package_differences({**pk, **late}, [])) == {*pk, *late}  # 기록이 없으면 모두 다르다 (기존 규칙)
