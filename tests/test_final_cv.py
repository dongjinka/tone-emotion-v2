"""L. 본 실행(design.md 10절 단계 4) 운영: scripts/run_final_cv.py.

이 Mac에서는 학습을 돌리지 않는다. 실행 폴더는 src.train이 쓰는 기록 파일(run_meta.json, train_log.csv, val_metrics.jsonl,
step_log.csv, config.yaml, checkpoints/, verify/)의 형식만 흉내 낸 가짜 폴더다. run_pair.py와 verify_checkpoint.py는
main(..., run_command=...)으로 넣는 가짜 명령이 대신한다 (가짜 명령이 실행 폴더와 pair_result.json을 쓴다). 시간 상한은
실제 run_pair.main에 잠드는 가짜 학습 명령을 넣어 확인한다. 네트워크를 쓰지 않는다.
"""
import ast
import copy
import csv
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import tokenize
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

import src.train as T
from src.config import REPO, sha256_bytes, sha256_file
from test_train import fstring_311_problems


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"final_cv_tools_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FC = load_script("run_final_cv")
RP, VC = FC.RP, FC.VC
GROUP = "final_cv"
EPOCHS = 3
SEEDS = [2026, 2027]
TIMEOUT = 1234
PKG = {"python": "3.13.16", "torch": "2.11.0+cu130", "torchvision": "0.26.0+cu130", "numpy": "2.0.2", "cuda": "13.0",
       "cudnn": 91000}
COMMIT = "0123456789abcdef0123456789abcdef01234567"
CACHE_SHA = "ca" * 32


# ---------- 가짜 세계 ----------
@pytest.fixture
def world(cfg, tmp_path):
    c = copy.deepcopy(cfg)
    c["training"].update(epochs=EPOCHS, seeds=list(SEEDS))
    c["sampler"]["plan_epochs"] = EPOCHS
    c["stage4"] = {"pair_timeout_seconds": TIMEOUT}
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    runs = tmp_path / "runs"
    return SimpleNamespace(cfg=c, cfg_path=cfg_path, cfg_bytes=cfg_path.read_bytes(), runs=runs, group=runs / GROUP,
                           export=tmp_path / "export", tmp=tmp_path,
                           plan=[(f, s) for s in SEEDS for f in range(c["data"]["n_folds"])])


def probe(packages=None, commit=COMMIT, dirty=False, cache=CACHE_SHA):
    def fn(cfg, cfg_bytes, runs_dir):
        return {"packages": dict(packages or PKG), "platform": "fake", "commit": commit, "commit_source": "git",
                "dirty": dirty, "status_lines": [], "config_sha256": sha256_bytes(cfg_bytes), "cache_dir": "/fake",
                "cache_data_sha256": cache}
    return fn


def identity(w, fold, seed, model):
    return {"fold_id": fold, "seed": seed, "model_type": model, "config_sha256": sha256_bytes(w.cfg_bytes),
            "feature_config_sha256": "f" * 64, "manifest_sha256": "m" * 64, "fold_file_sha256": f"fold{fold}",
            "train_clip_list_sha256": f"train{fold}", "val_clip_list_sha256": f"val{fold}",
            "cache_data_sha256": CACHE_SHA, "norm_mean": -40.0 - fold, "norm_std": 20.0 + fold,
            "norm_stats_clip_list_sha256": f"stats{fold}", "soft_labels_sha256": "s" * 64,
            "plan_data_sha256": f"plan{fold}_{seed}", "plan_meta_sha256": f"planmeta{fold}_{seed}",
            "batch_plan_seed": seed, "val_diag_batches_sha256": f"diag{fold}_{seed}", "pretrained": True,
            "pretrained_weights_sha256": "w" * 64, "device_type": "cuda"}


def _csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp, lineterminator="\n")
        wr.writerow(fields)
        wr.writerows(rows)


def write_run(w, fold, seed, model, done=EPOCHS, status="completed", verify="pass", failure=False, packages=None,
              commit=COMMIT, last=True, best=True, sessions=1, group=None):
    """가짜 실행 폴더. done epoch까지 기록이 있고 마지막 세션의 끝 상태가 status(None이면 끝 기록 없음)다."""
    d = (group or w.group) / T.run_name(fold, seed, model)
    d.mkdir(parents=True, exist_ok=True)
    sess = [{"mode": "train", "resume": i > 0, "start_epoch": 0, "args": {"device": "cuda:0"},
             "code": {"commit": commit, "source": "git", "dirty": False},
             "packages": {**(packages or PKG), "platform": "fake"}, "end": None} for i in range(sessions)]
    if status is not None:
        sess[-1]["end"] = {"status": status, "ended_at": "2026-12-10T00:00:00+00:00", "last_epoch": done}
    meta = {"format": T.RUN_META_FORMAT, "fold_id": fold, "seed": seed, "model_type": model, "run_group": GROUP,
            "identity": identity(w, fold, seed, model), "model": {"init_sha256": {"backbone_classifier": f"i{fold}"}},
            "data_sources": None, "sessions": sess}
    (d / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")
    (d / T.CONFIG_COPY).write_bytes(w.cfg_bytes)
    _csv(d / T.TRAIN_LOG, ["epoch", "steps"], [[e, 2] for e in range(1, done + 1)])
    (d / T.VAL_LOG).write_text("".join(json.dumps({"epoch": e}) + "\n" for e in range(1, done + 1)), encoding="utf-8")
    _csv(d / T.STEP_LOG, ["epoch", "step", "batch_clips_sha256"],
         [[e, s, f"h{fold}_{seed}_{e}_{s}"] for e in range(1, done + 1) for s in (1, 2)])
    ck = d / T.CKPT_DIR
    ck.mkdir(exist_ok=True)
    if last and done:
        (ck / T.LAST).write_bytes(f"last {fold} {seed} {model} {done}".encode() * 50)
    if best and done:
        (ck / T.BEST).write_bytes(f"best {fold} {seed} {model}".encode() * 20)
    if verify and best and done:
        (d / VC.VERIFY_DIR).mkdir(exist_ok=True)
        (d / VC.VERIFY_DIR / "verify_20261210T000000Z.json").write_text(json.dumps({
            "status": verify, "best_sha256": sha256_file(ck / T.BEST), "last_epoch": done,
            "checked_at": "2026-12-10T00:00:00+00:00"}), encoding="utf-8")
    if failure:
        (d / T.FAILURE).write_text(json.dumps({"where": "GradScaler 건너뜀 허용 기준", "epoch": done + 1}),
                                   encoding="utf-8")
    return d


def write_pair(w, fold, seed, **kw):
    b_kw = kw.pop("b", {})
    return {"A": write_run(w, fold, seed, "A", **kw), "B": write_run(w, fold, seed, "B", **{**kw, **b_kw})}


def write_result(w, fold, seed, mode, code, timed_out=False):
    d = RP.new_dir(w.group / RP.LOG_DIR / f"fold{fold}_seed{seed}", f"20261210T000000Z_{mode}")
    res = {"format": "tone_emotion_pair_result_v1", "mode": mode, "exit_code": code, "fold_id": fold, "seed": seed,
           "timeout": {"seconds": TIMEOUT, "timed_out": timed_out, "at": None},
           "processes": {m: {"returncode": code, "seconds": 600.0} for m in "AB"},
           "pair_check": {"performed": code == 0, "mismatches": [] if code == 0 else None}}
    (d / RP.RESULT_FILE).write_text(json.dumps(res), encoding="utf-8")
    return d


class Fake:
    """run_pair.py와 verify_checkpoint.py 대신. pair[(fold, seed)]와 verify[폴더 이름]으로 종료 코드를 정한다."""

    def __init__(self, w, pair=None, verify=None, timed_out=()):
        self.w, self.pair, self.verify, self.timed_out = w, pair or {}, verify or {}, set(timed_out)
        self.calls = []

    def __call__(self, kind, argv):
        self.calls.append((kind, list(argv)))
        if kind == "run_pair":
            args = RP.build_parser().parse_args(argv)  # run_pair.py가 받는 인자인지
            key = (args.fold, args.seed)
            code = self.pair.get(key, 0)
            mode = "resume" if args.resume else "train"
            if code == 0:
                write_pair(self.w, *key, verify=None)
            elif code in (1, 3):
                write_pair(self.w, *key, done=1, status=None, verify=None)
            if code in (0, 1, 3, 130):
                write_result(self.w, *key, mode, code, timed_out=key in self.timed_out)
            return code
        assert kind == "verify"
        args = VC.build_parser().parse_args(argv)
        d = Path(args.run_dir)
        code = self.verify.get(d.name, 0)
        if code in (0, 1):
            (d / VC.VERIFY_DIR).mkdir(exist_ok=True)
            VC.write_new(d / VC.VERIFY_DIR, "verify_20261210T010101Z", json.dumps({
                "status": "pass" if code == 0 else "fail", "best_sha256": sha256_file(d / T.CKPT_DIR / T.BEST),
                "last_epoch": EPOCHS, "checked_at": "2026-12-10T01:01:01+00:00"}).encode())
        return code

    def kinds(self):
        return [(k, a[a.index("--fold") + 1], a[a.index("--seed") + 1], "--resume" in a) if k == "run_pair"
                else (k, Path(a[0]).name) for k, a in self.calls]


def run(w, *extra, fake=None, env=None, devices=("cuda:0", "cuda:1"), export=True):
    argv = ["--run-group", GROUP, "--config", str(w.cfg_path), "--runs-dir", str(w.runs), "--devices", *devices,
            "--record", "cache=inputs/logmel", *extra]
    if export:
        argv += ["--export-dir", str(w.export)]
    return FC.main(argv, run_command=fake or Fake(w), probe_environment=env or probe())


@pytest.fixture(autouse=True)
def fake_devices(monkeypatch):
    """cuda:N 장치가 있는 것처럼 (run_pair.py와 run_final_cv.py의 장치 확인. 학습은 하지 않는다)."""
    real = T.resolve_device
    monkeypatch.setattr(T, "resolve_device",
                        lambda name: torch.device("cpu") if name.startswith("cuda:") else real(name))


def status(w):
    return json.loads((w.group / FC.STATUS_FILE).read_text(encoding="utf-8"))


def failure_records(w):
    d = w.group / FC.FAILURE_DIR
    return sorted(d.glob("*.json")) if d.is_dir() else []


def states(w):
    return {p: FC.judge_pair(w.group, *p, EPOCHS, w.cfg_bytes)["state"] for p in w.plan}


# ---------- 계획, 시간 상한, 인자 ----------
def test_full_run_order_timeout_verify_and_export(world, capsys):
    w = world
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_OK
    pairs = [c for c in fake.calls if c[0] == "run_pair"]
    assert [(int(a[a.index("--fold") + 1]), int(a[a.index("--seed") + 1])) for _, a in pairs] == w.plan  # seed마다 fold
    for _, a in pairs:
        assert a[a.index("--timeout-seconds") + 1] == str(TIMEOUT)  # 설정의 stage4.pair_timeout_seconds
        assert a[a.index("--devices") + 1:a.index("--devices") + 3] == ["cuda:0", "cuda:1"]
        assert "--resume" not in a and "--allow-commit-change" not in a and "--model" not in a
        assert a[a.index("--record") + 1] == "cache=inputs/logmel"
    # 쌍마다 run_pair 다음에 A, B verify (장치는 각자 학습한 장치)
    for i, (f, s) in enumerate(w.plan):
        for j, (m, dev) in enumerate((("A", "cuda:0"), ("B", "cuda:1")), 1):
            kind, a = fake.calls[3 * i + j]
            assert (kind, Path(a[0]).name, a[a.index("--device") + 1]) == ("verify", f"fold{f}_seed{s}_{m}", dev)
    st = status(w)
    assert st["all_complete"] is True and st["counts"]["complete"] == len(w.plan)
    assert st["config"]["pair_timeout_seconds"] == TIMEOUT and st["invocation"]["exit_code"] == 0
    assert st["environment"]["check"]["ok"] and st["environment"]["check"]["values"]["packages"] == [PKG]
    zips = sorted(w.export.glob("*.zip"))
    assert [z.name for z in zips] == sorted(FC.export_name(GROUP, f, s, "complete") for f, s in w.plan)
    assert failure_records(w) == []


def test_parser_has_no_timeout_or_continue_or_per_model_option():
    opts = {o for a in FC.build_parser()._actions for o in a.option_strings}
    assert not [o for o in opts if "timeout" in o or "continue" in o or "keep" in o or "skip" in o]
    assert not [o for o in opts if re.search(r"(^|-)(a|b|model)(-|$)", o.lstrip("-"))]
    argv = FC.pair_argv(SimpleNamespace(run_group=GROUP, devices=["cuda:0", "cuda:1"], config=Path("c.yaml"),
                                        record=["k=v"]), Path("/r"), 1, 2027, True, 1800)
    args = RP.build_parser().parse_args(argv)  # run_pair.py가 그대로 받는다
    assert (args.fold, args.seed, args.resume, args.timeout_seconds) == (1, 2027, True, 1800.0)
    assert not args.allow_commit_change and not args.keep_other_on_failure and args.smoke_steps is None
    assert args.stop_after_epoch is None  # 설정의 epoch 끝까지
    vargs = VC.build_parser().parse_args(FC.verify_argv(SimpleNamespace(config=Path("c.yaml")), Path("/r/x"), "cuda:1"))
    assert vargs.device == "cuda:1"


@pytest.mark.parametrize("value", [None, 0, -5, "1800", True, float("nan"), float("inf"), "missing_section"])
def test_timeout_must_come_from_config(world, value, capsys):
    w = world
    c = copy.deepcopy(w.cfg)
    if value == "missing_section":
        del c["stage4"]
    else:
        c["stage4"] = {"pair_timeout_seconds": value} if value is not None else {}
    w.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_STOPPED
    assert fake.calls == [] and not w.group.exists()
    assert "stage4.pair_timeout_seconds" in capsys.readouterr().out


def test_same_device_and_bad_paths_refused(world):
    w = world
    fake = Fake(w)
    assert run(w, fake=fake, devices=("cuda:0", "cuda:0")) == FC.EXIT_STOPPED
    assert FC.main(["--run-group", GROUP, "--config", str(w.cfg_path), "--runs-dir", str(w.runs),
                    "--export-dir", str(w.group / "x")], run_command=fake, probe_environment=probe()) == FC.EXIT_STOPPED
    assert FC.main(["--run-group", GROUP, "--config", str(w.cfg_path), "--runs-dir", str(w.runs),
                    "--export-dir", str(REPO / "final_cv_export_x")], run_command=fake,
                   probe_environment=probe()) == FC.EXIT_STOPPED
    assert fake.calls == [] and not (REPO / "final_cv_export_x").exists()


# ---------- 상태 판정 ----------
def test_judge_states(world):
    w = world
    write_pair(w, 0, 2026)  # complete
    write_pair(w, 1, 2026, done=2, status=None, verify=None)  # interrupted (세션이 끊겼다)
    write_pair(w, 2, 2026, done=2, status="failed", verify=None, b={"failure": True})  # failure.json
    write_pair(w, 4, 2026, verify=None)  # 학습은 끝났고 verify가 없다
    write_pair(w, 0, 2027, done=1, status=None, verify=None, b={"last": False, "best": False})  # B는 last.pt가 없다
    write_run(w, 1, 2027, "A", done=2, status=None, verify=None)  # A만 있다
    write_pair(w, 2, 2027, b={"verify": "fail"})  # verify fail
    write_pair(w, 3, 2027, b={"done": 2, "status": None, "verify": None})  # A는 끝났고 B는 끊겼다
    write_pair(w, 4, 2027, b={"packages": {**PKG, "torch": "9.9"}})  # 끝까지 갔는데 check_pair가 어긋난다
    got = states(w)
    assert got == {(0, 2026): "complete", (1, 2026): "interrupted", (2, 2026): "failed", (3, 2026): "not_started",
                   (4, 2026): "needs_verify", (0, 2027): "blocked", (1, 2027): "blocked", (2, 2027): "failed",
                   (3, 2027): "interrupted", (4, 2027): "failed"}
    j = FC.judge_pair(w.group, 0, 2027, EPOCHS, w.cfg_bytes)
    assert any("모델 B" in r and "last.pt" in r for r in j["reasons"])
    j = FC.judge_pair(w.group, 4, 2027, EPOCHS, w.cfg_bytes)
    assert j["failures"][0]["kind"] == "check_pair" and "packages" in j["reasons"][0]


def test_failure_sources_from_records(world):
    w = world
    write_pair(w, 0, 2026, done=1, status=None, verify=None)
    assert states(w)[(0, 2026)] == "interrupted"
    write_result(w, 0, 2026, "train", RP.EXIT_INTERRUPTED)  # Ctrl-C는 실패가 아니다
    write_result(w, 0, 2026, "train", RP.EXIT_PRECHECK)  # 시작 전 검사도 실패가 아니다
    assert states(w)[(0, 2026)] == "interrupted"
    write_result(w, 0, 2026, "resume", RP.EXIT_PROCESS_FAILED, timed_out=True)  # 시간 초과
    j = FC.judge_pair(w.group, 0, 2026, EPOCHS, w.cfg_bytes)
    assert j["state"] == "failed" and "시간 상한 1234초 초과" in j["reasons"][0]
    write_pair(w, 1, 2026)
    FC.write_failure(w.group, GROUP, 1, 2026, "verify", "이유", {})
    assert states(w)[(1, 2026)] == "failed"
    write_pair(w, 2, 2026)
    write_result(w, 2, 2026, "train", RP.EXIT_PAIR_MISMATCH)
    assert states(w)[(2, 2026)] == "failed"


def test_complete_requires_config_copy_and_full_records(world):
    w = world
    d = write_pair(w, 0, 2026)
    assert states(w)[(0, 2026)] == "complete"
    (d["A"] / T.CONFIG_COPY).write_bytes(w.cfg_bytes + b"# x\n")
    assert states(w)[(0, 2026)] == "interrupted"  # 끝난 것으로 보지 않는다 (resume에서 src.train이 사본을 대조한다)
    (d["A"] / T.CONFIG_COPY).write_bytes(w.cfg_bytes)
    lines = (d["B"] / T.VAL_LOG).read_text(encoding="utf-8").splitlines(keepends=True)
    (d["B"] / T.VAL_LOG).write_text("".join(lines[:-1]), encoding="utf-8")
    assert states(w)[(0, 2026)] == "interrupted"
    (d["B"] / T.VAL_LOG).write_text("".join(lines), encoding="utf-8")
    (d["B"] / T.CKPT_DIR / T.BEST).write_bytes(b"other best")  # verify 결과가 지금 best.pt와 맞지 않는다
    assert states(w)[(0, 2026)] == "needs_verify"


# ---------- 건너뛰기, resume, 실패 ----------
def test_skip_complete_resume_interrupted_verify_only(world):
    w = world
    write_pair(w, 0, 2026)
    write_pair(w, 1, 2026, done=2, status=None, verify=None)
    write_pair(w, 2, 2026, verify=None)
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_OK
    k = fake.kinds()
    assert ("run_pair", "0", "2026", False) not in k and ("run_pair", "0", "2026", True) not in k
    assert k[:6] == [("run_pair", "1", "2026", True), ("verify", "fold1_seed2026_A"), ("verify", "fold1_seed2026_B"),
                     ("verify", "fold2_seed2026_A"), ("verify", "fold2_seed2026_B"), ("run_pair", "3", "2026", False)]
    assert status(w)["all_complete"] is True
    fake2 = Fake(w)
    assert run(w, fake=fake2) == FC.EXIT_OK and fake2.calls == []  # 다시 실행하면 모두 건너뛴다


@pytest.mark.parametrize("case", ["timeout", "process", "mismatch", "verify"])
def test_failure_stops_remaining_and_is_not_rerun(world, case, capsys):
    w = world
    key = (1, 2026)
    if case == "verify":
        fake = Fake(w, verify={"fold1_seed2026_B": 1})
    else:
        fake = Fake(w, pair={key: 1 if case == "mismatch" else 3}, timed_out=[key] if case == "timeout" else [])
    assert run(w, fake=fake) == FC.EXIT_PAIR_FAILED
    ran = [(int(a[a.index("--fold") + 1]), int(a[a.index("--seed") + 1])) for k, a in fake.calls if k == "run_pair"]
    assert ran == [(0, 2026), (1, 2026)]  # 남은 쌍을 돌리지 않는다
    recs = failure_records(w)
    assert len(recs) == 1 and recs[0].name.startswith("fold1_seed2026_")
    rec = json.loads(recs[0].read_text(encoding="utf-8"))
    assert rec["kind"] == ("verify" if case == "verify" else "run_pair")
    if case == "timeout":
        assert "시간 상한 1234초 초과" in rec["reason"]
    st = status(w)
    assert st["invocation"]["stop"]["pair"] == {"fold_id": 1, "seed": 2026}
    assert st["pairs"][1]["state"] == "failed" and st["all_complete"] is False
    assert "멈춤 (fold 1 seed 2026)" in capsys.readouterr().out
    # 실패한 쌍도 내보낸다 (원인 확인용 last.pt 포함)
    zp = w.export / FC.export_name(GROUP, 1, 2026, "failed")
    with zipfile.ZipFile(zp) as zf:
        names = set(zf.namelist())
    assert f"{GROUP}/fold1_seed2026_A/checkpoints/last.pt" in names
    assert f"{GROUP}/{FC.FAILURE_DIR}/{recs[0].name}" in names
    # 다시 실행해도 그 쌍과 남은 쌍을 돌리지 않는다 (결과를 보고 다시 돌리지 않는다)
    fake2 = Fake(w)
    assert run(w, fake=fake2) == FC.EXIT_PAIR_FAILED and fake2.calls == []
    assert len(failure_records(w)) == 1  # 실패 기록을 고치거나 더 쓰지 않는다


def test_existing_failure_json_blocks_start(world):
    w = world
    write_pair(w, 0, 2026)
    write_pair(w, 3, 2027, done=1, status="failed", verify=None, b={"failure": True})
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_PAIR_FAILED and fake.calls == []
    assert status(w)["invocation"]["stop"]["pair"] == {"fold_id": 3, "seed": 2027}


@pytest.mark.parametrize("code,exit_code", [(RP.EXIT_PRECHECK, FC.EXIT_STOPPED), (RP.EXIT_INTERRUPTED,
                                                                                    FC.EXIT_INTERRUPTED)])
def test_precheck_or_interrupt_stops_without_failure_record(world, code, exit_code):
    w = world
    fake = Fake(w, pair={(0, 2026): code})
    assert run(w, fake=fake) == exit_code
    assert failure_records(w) == [] and len(fake.calls) == 1
    assert status(w)["invocation"]["exit_code"] == exit_code


def test_verify_not_started_stops_without_failure(world):
    w = world
    fake = Fake(w, verify={"fold0_seed2026_A": VC.EXIT_NOT_STARTED})
    assert run(w, fake=fake) == FC.EXIT_STOPPED
    assert failure_records(w) == [] and states(w)[(0, 2026)] == "needs_verify"
    fake2 = Fake(w)
    assert run(w, fake=fake2) == FC.EXIT_OK  # 다음 실행은 verify부터 한다
    assert fake2.kinds()[:2] == [("verify", "fold0_seed2026_A"), ("verify", "fold0_seed2026_B")]


def test_blocked_pair_stops_and_nothing_deleted(world):
    w = world
    write_run(w, 0, 2026, "A", done=1, status=None, verify=None)
    before = sorted(p.relative_to(w.runs) for p in w.runs.rglob("*"))
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_STOPPED and fake.calls == []
    after = sorted(p.relative_to(w.runs) for p in w.runs.rglob("*"))
    assert set(before) <= set(after)  # 아무것도 지우지 않는다


def test_low_disk_stops_before_pair(world, monkeypatch):
    w = world
    monkeypatch.setattr(FC, "MIN_FREE_BYTES", 2 ** 62)
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_STOPPED and fake.calls == [] and failure_records(w) == []


def _write_cfg(w, c):
    w.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    w.cfg_bytes = w.cfg_path.read_bytes()


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "4294967296", None])
def test_min_free_bytes_must_be_positive_int(world, bad, capsys):
    """stage4.min_free_bytes가 있는데 양의 정수(bool 아님)가 아니면 아무것도 시작하지 않는다."""
    w = world
    c = copy.deepcopy(w.cfg)
    c["stage4"]["min_free_bytes"] = bad
    with pytest.raises(FC.StartError):
        FC.min_free_bytes(c)
    _write_cfg(w, c)
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_STOPPED and fake.calls == [] and not w.group.exists()
    assert "stage4.min_free_bytes" in capsys.readouterr().out


def test_min_free_bytes_from_config_or_default(world, capsys):
    """키가 없으면 MIN_FREE_BYTES(2 GiB, v2 값). 있으면 그 값으로 쌍 시작 전 여유 공간을 본다 (MIN_FREE_BYTES는 그대로)."""
    w = world
    assert "min_free_bytes" not in w.cfg["stage4"] and FC.min_free_bytes(w.cfg) == FC.MIN_FREE_BYTES == 2 * 2 ** 30
    assert run(w, "--dry-run") == FC.EXIT_OK and not w.group.exists()  # dry-run은 상태 파일도 쓰지 않는다
    assert "여유 공간 하한 2.00 GB (stage4.min_free_bytes, 설정에 없어 기본값)" in capsys.readouterr().out
    c = copy.deepcopy(w.cfg)
    c["stage4"]["min_free_bytes"] = 2 ** 62
    _write_cfg(w, c)
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_STOPPED and fake.calls == [] and failure_records(w) == []
    st = status(w)
    assert st["config"]["min_free_bytes"] == 2 ** 62 and "stage4.min_free_bytes" in st["invocation"]["stop"]["reason"]
    c["stage4"]["min_free_bytes"] = 1
    _write_cfg(w, c)
    assert run(w, fake=fake) == FC.EXIT_OK and status(w)["config"]["min_free_bytes"] == 1


def test_e3_stage4_operational_values():
    """E3 설정의 운영 값: 한 쌍의 시간 상한 E3-L 1800(v2 값), E3-W 3600, E3-T 7200초, 여유 공간 하한은 E3-W와 E3-T만
    4 GiB (체크포인트가 크다). v2와 E1 설정은 키가 없어 기본값(2 GiB)이다."""
    from src.config import load_config

    want = {"v2_p1": (1800, None), "v2_p2": (1800, None), "e1_p1": (1800, None), "e3_l": (1800, None),
            "e3_w": (3600, 4 * 2 ** 30), "e3_t": (7200, 4 * 2 ** 30)}
    for name, (timeout, free) in want.items():
        c = load_config(REPO / "configs" / f"{name}.yaml")
        assert (c["stage4"]["pair_timeout_seconds"], c["stage4"].get("min_free_bytes")) == (timeout, free), name
        assert FC.pair_timeout(c) == timeout and FC.min_free_bytes(c) == (free or FC.MIN_FREE_BYTES), name


def test_real_run_pair_timeout_from_config(world, monkeypatch):
    """실제 run_pair.main에 잠드는 가짜 학습 명령을 넣는다. 설정의 시간 상한이 넘어가 run_pair가 두 프로세스를 끝낸다."""
    w = world
    c = copy.deepcopy(w.cfg)
    c["stage4"]["pair_timeout_seconds"] = 1
    w.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    w.cfg_bytes = w.cfg_path.read_bytes()
    monkeypatch.setattr(RP, "TERMINATE_GRACE_SECONDS", 5)
    seen = []

    def command(kind, argv):
        assert kind == "run_pair"
        seen.append(argv)
        return RP.main(argv, launcher=lambda a: [sys.executable, "-c", "import time; time.sleep(60)"])

    t0 = time.monotonic()
    assert run(w, fake=command) == FC.EXIT_PAIR_FAILED
    assert time.monotonic() - t0 < 30
    assert len(seen) == 1 and seen[0][seen[0].index("--timeout-seconds") + 1] == "1"
    (res_dir,) = (w.group / RP.LOG_DIR / "fold0_seed2026").iterdir()
    res = json.loads((res_dir / RP.RESULT_FILE).read_text(encoding="utf-8"))
    assert res["timeout"] == {"seconds": 1.0, "timed_out": True, "at": res["timeout"]["at"]} and res["exit_code"] == 3
    assert {m: res["processes"][m]["status"] for m in "AB"} == {"A": "terminated", "B": "terminated"}
    (rec,) = failure_records(w)
    assert "시간 상한 1초 초과" in json.loads(rec.read_text(encoding="utf-8"))["reason"]


# ---------- dry-run ----------
def test_dry_run_runs_nothing_and_writes_nothing(world, capsys):
    w = world
    write_pair(w, 0, 2026)
    write_pair(w, 1, 2026, done=2, status=None, verify=None)
    before = {p: p.read_bytes() for p in w.runs.rglob("*") if p.is_file()}
    fake = Fake(w)
    assert run(w, "--dry-run", fake=fake) == FC.EXIT_OK
    out = capsys.readouterr().out
    assert fake.calls == [] and not w.export.exists() and not (w.group / FC.STATUS_FILE).exists()
    assert {p: p.read_bytes() for p in w.runs.rglob("*") if p.is_file()} == before
    assert "fold 0 seed 2026: complete" in out and "fold 1 seed 2026: interrupted" in out and "--resume" in out
    assert "1234초" in out
    write_pair(w, 2, 2026, b={"failure": True})
    assert run(w, "--dry-run", fake=fake) == FC.EXIT_PAIR_FAILED and fake.calls == []  # 실제 실행과 같은 판단


# ---------- 환경 대조 ----------
@pytest.mark.parametrize("case", ["packages", "commit", "dirty", "cache", "config_copy_sha", "unknown_commit"])
def test_environment_mismatch_stops(world, case, capsys):
    w = world
    write_pair(w, 0, 2026)
    env = probe()
    if case == "packages":
        env = probe(packages={**PKG, "torch": "2.12.0+cu130"})
    elif case == "commit":
        env = probe(commit="f" * 40)
    elif case == "dirty":
        env = probe(dirty=True)
    elif case == "cache":
        env = probe(cache="cb" * 32)
    elif case == "unknown_commit":  # 끊긴 쌍 (끝난 쌍이면 check_pair가 먼저 실패로 본다)
        write_pair(w, 1, 2026, commit="unknown", done=2, status=None, verify=None)
    else:  # 기록의 설정 sha256이 다른 실행이 섞였다
        d = write_pair(w, 1, 2026, done=2, status=None, verify=None)
        meta = json.loads((d["A"] / T.RUN_META).read_text(encoding="utf-8"))
        meta["identity"]["config_sha256"] = "0" * 64
        (d["A"] / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")
    fake = Fake(w)
    assert run(w, fake=fake, env=env) == FC.EXIT_STOPPED and fake.calls == []
    out = capsys.readouterr().out
    assert "경고: 환경이나 실행 기록이 서로 다르다" in out
    assert status(w)["environment"]["check"]["ok"] is False


def test_dirty_session_record_is_refused(world, capsys):
    """실행 기록의 한 세션이 커밋되지 않은 변경(dirty)이 있는 코드로 돌았으면 아무것도 돌리지 않는다. 끝난 쌍이면
    check_pair가 실패로 보고, 끊긴 쌍이면 환경 대조가 멈춘다."""
    w = world
    write_pair(w, 0, 2026)
    d = write_pair(w, 1, 2026, done=2, status=None, verify=None, sessions=2)
    meta = json.loads((d["B"] / T.RUN_META).read_text(encoding="utf-8"))
    meta["sessions"][1]["code"]["dirty"] = True
    (d["B"] / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")
    chk = FC.environment_check(FC.group_run_metas(w.group), probe()(None, w.cfg_bytes, None), w.plan)
    assert not chk["ok"] and any("fold1_seed2026_B 세션 2" in p and "dirty" in p for p in chk["problems"])
    fake = Fake(w)
    assert run(w, fake=fake) == FC.EXIT_STOPPED and fake.calls == []
    assert "커밋되지 않은 변경(dirty)" in capsys.readouterr().out
    for m in "AB":  # 끝난 쌍의 두 실행이 모두 dirty
        p = w.group / T.run_name(0, 2026, m) / T.RUN_META
        meta = json.loads(p.read_text(encoding="utf-8"))
        meta["sessions"][0]["code"]["dirty"] = True
        p.write_text(json.dumps(meta), encoding="utf-8")
    assert states(w)[(0, 2026)] == FC.FAILED
    assert run(w, fake=fake) == FC.EXIT_PAIR_FAILED and fake.calls == []


def test_environment_check_values_and_fold_keys(world):
    w = world
    write_pair(w, 0, 2026)
    d = write_pair(w, 0, 2027)
    metas = FC.group_run_metas(w.group)
    cur = probe()(None, w.cfg_bytes, None)
    assert FC.environment_check(metas, cur, w.plan)["ok"]
    meta = json.loads((d["B"] / T.RUN_META).read_text(encoding="utf-8"))
    meta["identity"]["norm_mean"] = 1.0  # 같은 fold인데 seed가 다른 실행과 정규화 통계가 다르다
    (d["B"] / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")
    chk = FC.environment_check(FC.group_run_metas(w.group), cur, w.plan)
    assert not chk["ok"] and any("fold 0의 norm_mean" in p for p in chk["problems"])
    write_run(w, 0, 1999, "A")  # 계획 밖
    chk = FC.environment_check(FC.group_run_metas(w.group), cur, w.plan)
    assert any("계획" in p and "fold0_seed1999_A" in p for p in chk["problems"])



LATE = {"transformers": "5.27.1", "safetensors": "0.8.0"}


def test_package_keys_and_package_info_record_transformers_and_safetensors():
    """실행 기록(run_meta 세션의 packages)과 지금 환경에 transformers, safetensors 버전을 남긴다 (E3)."""
    assert T.PACKAGE_KEYS == (*PKG, *LATE) and T.LATE_PACKAGE_KEYS == tuple(LATE) and FC.PACKAGE_KEYS == T.PACKAGE_KEYS
    pk = T.package_info()
    assert set(pk) == {*T.PACKAGE_KEYS, "platform"}
    import safetensors
    import transformers
    assert (pk["transformers"], pk["safetensors"]) == (transformers.__version__, safetensors.__version__)
    assert T.compared_package_keys([PKG, PKG]) == tuple(PKG)  # 키가 없는 기록(v2, E1)끼리
    assert T.compared_package_keys([PKG, {**PKG, **LATE}]) == T.PACKAGE_KEYS  # 하나라도 있으면 넣는다
    assert T.compared_package_keys([]) == tuple(PKG)


def test_late_package_keys_compared_only_when_recorded(world):
    """v2 형식 기록(키 없음)은 지금 환경에 transformers가 있어도 같다고 본다. E3 형식 기록(키 있음)은 값을 대조하고,
    키가 있는 기록과 없는 기록이 한 그룹에 섞이면 어긋난다."""
    w = world
    write_pair(w, 0, 2026)
    cur = probe(packages={**PKG, **LATE})(None, w.cfg_bytes, None)
    chk = FC.environment_check(FC.group_run_metas(w.group), cur, w.plan)
    assert chk["ok"] and chk["values"]["packages"] == [PKG]
    assert T.check_pair(w.group / T.run_name(0, 2026, "A"), w.group / T.run_name(0, 2026, "B")) == []
    write_pair(w, 1, 2026, packages={**PKG, **LATE})  # 섞였다
    chk = FC.environment_check(FC.group_run_metas(w.group), cur, w.plan)
    assert not chk["ok"] and any(p.startswith("packages가 하나가 아니다") for p in chk["problems"])

    w2 = SimpleNamespace(**{**vars(w), "group": w.tmp / "runs" / "e3"})
    d = write_pair(w2, 0, 2026, packages={**PKG, **LATE})
    metas = FC.group_run_metas(w2.group)
    assert FC.environment_check(metas, cur, w.plan)["ok"]
    assert FC.environment_check(metas, cur, w.plan)["values"]["packages"] == [{**PKG, **LATE}]
    other = probe(packages={**PKG, **LATE, "transformers": "5.28.0"})(None, w.cfg_bytes, None)
    assert not FC.environment_check(metas, other, w.plan)["ok"]
    assert not FC.environment_check(metas, probe()(None, w.cfg_bytes, None), w.plan)["ok"]  # 지금 환경에 키가 없다
    assert T.check_pair(d["A"], d["B"]) == []
    meta = json.loads((d["B"] / T.RUN_META).read_text(encoding="utf-8"))
    meta["sessions"][0]["packages"]["safetensors"] = "0.9.0"
    (d["B"] / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")
    assert any(m.startswith("packages:") for m in T.check_pair(d["A"], d["B"]))


# ---------- 장치 이름과 컨테이너 이미지 (원격 실행) ----------
GPU = "NVIDIA GeForce RTX 3090"
IMAGE = "example.org/cuda:13.2.1-base@sha256:" + "ab" * 32


def probe_dev(names, **kw):
    """probe에 --devices 두 장치의 이름(device_names)을 더한다 (current_environment(devices=...)와 같은 모양)."""
    base = probe(**kw)

    def fn(cfg, cfg_bytes, runs_dir):
        return {**base(cfg, cfg_bytes, runs_dir), "device_names": dict(zip(("cuda:0", "cuda:1"), names))}
    return fn


def set_sessions(d, device=None, external=None, index=None):
    """실행 폴더 d의 세션(index를 주면 그 세션만)에 장치 이름과 external 기록을 넣는다."""
    meta = json.loads((d / T.RUN_META).read_text(encoding="utf-8"))
    for i, sess in enumerate(meta["sessions"]):
        if index is not None and i != index:
            continue
        if device is not None:
            sess["device"] = {"type": "cuda", "index": 0, "name": device, "total_memory_mb": 24000.0}
        if external is not None:
            sess["external"] = dict(external)
    (d / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")


def set_pair(dirs, **kw):
    for d in dirs.values():
        set_sessions(d, **kw)


class RecordingFake(Fake):
    """Fake와 같고, 새로 쓴 실행 기록의 세션에 src.train처럼 장치 이름과 이번 --record를 external로 남긴다."""

    def __init__(self, w, device=GPU, **kw):
        super().__init__(w, **kw)
        self.device = device

    def __call__(self, kind, argv):
        code = super().__call__(kind, argv)
        if kind == "run_pair" and code == 0:
            args = RP.build_parser().parse_args(argv)
            for m in RP.MODELS:
                set_sessions(self.w.group / T.run_name(args.fold, args.seed, m), device=self.device,
                             external=T.parse_records(args.record))
        return code


@pytest.mark.parametrize("case", ["session_other_gpu", "devices_differ", "current_vs_record", "unknown_current_ok"])
def test_device_name_must_be_one(world, capsys, case):
    """세션의 device.name(GPU 종류)이 모든 세션에서 하나이고, 지금 --devices 두 장치의 이름도 서로 같고 기록과 같아야
    한다. 지금 장치 이름을 알 수 없으면(dry-run에서 CUDA 없음) 지금 쪽은 대조에서 뺀다."""
    w = world
    set_pair(write_pair(w, 0, 2026), device=GPU)
    d = write_pair(w, 1, 2026, done=2, status=None, verify=None, sessions=2)
    set_pair(d, device=GPU)
    names = (GPU, GPU)
    if case == "session_other_gpu":
        set_sessions(d["B"], device="Tesla T4", index=1)  # 이어 간 세션만 다른 GPU에서 돌았다
    elif case == "devices_differ":
        names = (GPU, "NVIDIA GeForce RTX 4090")
    elif case == "current_vs_record":
        names = ("Tesla T4", "Tesla T4")
    else:
        names = (None, None)
    chk = FC.environment_check(FC.group_run_metas(w.group), probe_dev(names)(None, w.cfg_bytes, None), w.plan)
    fake = RecordingFake(w)
    code = run(w, fake=fake, env=probe_dev(names))
    if case == "unknown_current_ok":
        assert chk["ok"] and chk["values"]["device_name"] == [GPU]
        assert code == FC.EXIT_OK
        return
    assert not chk["ok"] and any(p.startswith("device_name가 하나가 아니다") for p in chk["problems"])
    assert code == FC.EXIT_STOPPED and fake.calls == []  # 아무것도 돌리지 않는다
    assert "device_name가 하나가 아니다" in capsys.readouterr().out
    assert not (w.group / FC.FAILURE_DIR).exists()  # 시작 전 대조라 실패 기록을 남기지 않는다


def test_current_environment_device_names(world, monkeypatch):
    """current_environment(devices=...)는 src.train.device_info와 같은 규칙의 이름을 넣고 쓸 수 없는 장치는 None이다."""
    def resolve(name):
        if name == "cpu":
            return torch.device("cpu")
        raise T.RunError(f"{name}를 쓸 수 없다")
    monkeypatch.setattr(T, "resolve_device", resolve)
    cur = FC.current_environment(world.cfg, world.cfg_bytes, world.runs, devices=["cpu", "cuda:1"])
    assert cur["device_names"] == {"cpu": T.device_info(torch.device("cpu"))["name"], "cuda:1": None}
    assert "device_names" not in FC.current_environment(world.cfg, world.cfg_bytes, world.runs)  # 평가 쪽 호출


def test_container_image_record_is_compared(world, capsys):
    """external.container_image는 요구하지 않아도 모든 세션과 이번 --record에서 하나여야 한다 (섞이면 어긋남)."""
    w = world
    set_pair(write_pair(w, 0, 2026), device=GPU, external={"container_image": IMAGE})
    d = write_pair(w, 1, 2026, done=2, status=None, verify=None)
    set_pair(d, device=GPU)
    fake = Fake(w)
    assert run(w, "--record", f"container_image={IMAGE}", fake=fake) == FC.EXIT_STOPPED and fake.calls == []
    assert "external.container_image가 하나가 아니다" in capsys.readouterr().out  # 끊긴 쌍의 기록에는 없다
    set_pair(d, external={"container_image": IMAGE})
    assert run(w, "--record", "container_image=other/image@sha256:" + "0" * 64, fake=fake) == FC.EXIT_STOPPED
    assert fake.calls == [] and not (w.group / FC.FAILURE_DIR).exists()  # 이번 실행의 값이 기록과 다르면 돌리기 전에 멈춘다
    assert "external.container_image가 하나가 아니다" in capsys.readouterr().out
    fake = RecordingFake(w)
    assert run(w, "--record", f"container_image={IMAGE}", fake=fake) == FC.EXIT_OK
    pairs = [a for k, a in fake.calls if k == "run_pair"]
    assert pairs and all(f"container_image={IMAGE}" in a for a in pairs)  # run_pair.py로 넘긴다
    st = status(w)
    assert st["environment"]["check"]["values"]["external.container_image"] == [IMAGE]
    assert st["environment"]["current"]["records"]["container_image"] == IMAGE


def test_require_record(world, capsys):
    """--require-record container_image: 이번 --record에 비지 않은 값이 없으면 시작하지 않고, 기록의 어느 세션에라도
    없으면 환경 대조에서 멈춘다. 모두 있으면 돌고 상태 파일에 남긴다."""
    w = world
    fake = Fake(w)
    for extra in ([], ["--record", "container_image="]):
        assert run(w, "--require-record", "container_image", *extra, fake=fake) == FC.EXIT_STOPPED
        assert fake.calls == [] and not w.group.exists()
        assert "--require-record ['container_image']" in capsys.readouterr().out
    req = ("--record", f"container_image={IMAGE}", "--require-record", "container_image")
    write_pair(w, 0, 2026)  # 컨테이너 이미지 기록이 없는 실행
    assert run(w, *req, fake=fake) == FC.EXIT_STOPPED and fake.calls == []
    out = capsys.readouterr().out
    assert "fold0_seed2026_A 세션 1: external 기록 container_image가 없거나 비었다" in out
    assert not (w.group / FC.FAILURE_DIR).exists()
    for m in RP.MODELS:
        set_sessions(w.group / T.run_name(0, 2026, m), device=GPU, external={"container_image": IMAGE})
    fake = RecordingFake(w)
    assert run(w, *req, fake=fake, env=probe_dev((GPU, GPU))) == FC.EXIT_OK
    st = status(w)
    assert st["invocation"]["required_records"] == ["container_image"] and st["all_complete"] is True
    assert st["environment"]["check"]["values"]["external.container_image"] == [IMAGE]
    assert st["environment"]["check"]["values"]["device_name"] == [GPU]
    metas = FC.group_run_metas(w.group)
    assert FC.environment_check(metas, None, w.plan, ("container_image",))["ok"]
    set_sessions(w.group / T.run_name(2, 2027, "B"), external={})  # 한 실행의 기록에서 빠지면 평가 관문도 멈춘다
    chk = FC.environment_check(FC.group_run_metas(w.group), None, w.plan, ("container_image",))
    assert not chk["ok"] and any("fold2_seed2027_B 세션 1: external 기록 container_image" in p for p in chk["problems"])


# ---------- 내보내기 ----------
def test_export_contents_and_no_duplicates(world):
    w = world
    write_pair(w, 0, 2026)
    write_result(w, 0, 2026, "train", 0)
    (w.group / "fold0_seed2026_A" / "run_meta.json.tmp123").write_text("x", encoding="utf-8")  # 쓰다 만 임시 파일
    j = {p: FC.judge_pair(w.group, *p, EPOCHS, w.cfg_bytes) for p in w.plan}
    made = FC.export_pending(w.group, GROUP, w.export, j)
    assert [(m["fold_id"], m["seed"], m["state"]) for m in made] == [(0, 2026, "complete")]
    zp = Path(made[0]["path"])
    with zipfile.ZipFile(zp) as zf:
        man = json.loads(zf.read(FC.EXPORT_MANIFEST))
        names = set(zf.namelist())
        for f in man["files"]:
            assert sha256_bytes(zf.read(f["path"])) == f["sha256"]
        info = {i.filename: i.compress_type for i in zf.infolist()}
    assert f"{GROUP}/fold0_seed2026_A/checkpoints/best.pt" in names  # 평가가 쓴다
    assert f"{GROUP}/fold0_seed2026_A/checkpoints/last.pt" not in names  # complete 쌍은 뺀다
    assert f"{GROUP}/fold0_seed2026_A/run_meta.json.tmp123" not in names
    assert any(n.startswith(f"{GROUP}/{RP.LOG_DIR}/fold0_seed2026/") for n in names)
    assert info[f"{GROUP}/fold0_seed2026_B/checkpoints/best.pt"] == zipfile.ZIP_STORED
    reasons = {x["path"]: x["reason"] for x in man["excluded"]}
    assert "complete 쌍의 last.pt" in reasons[f"{GROUP}/fold0_seed2026_B/checkpoints/last.pt"]
    assert (man["run_group"], man["fold_id"], man["seed"], man["state"]) == (GROUP, 0, 2026, "complete")
    assert FC.export_pending(w.group, GROUP, w.export, j) == []  # 이미 있으면 다시 만들지 않는다
    assert [p.name for p in w.export.iterdir()] == [zp.name]  # 임시 파일이 남지 않는다


# ---------- 가져오기 ----------
def _complete_and_export(w, pairs):
    for p in pairs:
        write_pair(w, *p)
        write_result(w, *p, "train", 0)
    j = {p: FC.judge_pair(w.group, *p, EPOCHS, w.cfg_bytes) for p in pairs}
    return FC.export_pending(w.group, GROUP, w.export, j)


def _fresh(w, name):
    """같은 설정, 새 실행 기록 위치 (다음 세션)."""
    return SimpleNamespace(**{**vars(w), "runs": w.tmp / name, "group": w.tmp / name / GROUP,
                              "export": w.tmp / f"{name}_export"})


def test_import_from_export_then_continue(world):
    w = world
    _complete_and_export(w, [(0, 2026), (1, 2026)])
    w2 = _fresh(w, "session2")
    fake = Fake(w2)
    assert run(w2, "--import-from", str(w.export), fake=fake) == FC.EXIT_OK
    k = fake.kinds()
    assert ("run_pair", "0", "2026", False) not in k and ("run_pair", "1", "2026", False) not in k
    assert k[0] == ("run_pair", "2", "2026", False)
    for p in ((0, 2026), (1, 2026)):
        src = w.group / f"fold{p[0]}_seed{p[1]}_A" / T.CKPT_DIR / T.BEST
        dst = w2.group / f"fold{p[0]}_seed{p[1]}_A" / T.CKPT_DIR / T.BEST
        assert dst.read_bytes() == src.read_bytes()
        assert not (w2.group / f"fold{p[0]}_seed{p[1]}_A" / T.CKPT_DIR / T.LAST).exists()
    st = status(w2)
    assert st["invocation"]["import"]["result"]["copied"] > 0 and st["all_complete"] is True
    (ledger,) = (w2.group / FC.IMPORT_LEDGER_DIR).glob("*.json")
    assert json.loads(ledger.read_text(encoding="utf-8"))["complete"] is True
    # 새 세션의 내보내기에는 가져온 쌍도 들어 있다 (다음 세션은 이 세션의 내보내기만 붙이면 된다)
    assert len(list(w2.export.glob("*.zip"))) == len(w.plan)
    # 같은 출처로 다시 실행해도 충돌하지 않고 모두 건너뛴다
    fake2 = Fake(w2)
    assert run(w2, "--import-from", str(w.export), fake=fake2) == FC.EXIT_OK and fake2.calls == []


def test_import_extracted_folder_and_raw_tree_with_interrupted_pair(world):
    w = world
    (made,) = _complete_and_export(w, [(0, 2026)])
    ext = w.tmp / "dataset" / "extracted"
    with zipfile.ZipFile(made["path"]) as zf:
        zf.extractall(ext)  # zip을 풀어 둔 폴더를 준 경우
    write_pair(w, 1, 2026, done=2, status=None, verify=None)  # 세션이 끊긴 쌍 (실행 기록 폴더로만 전달된다)
    w2 = _fresh(w, "session2")
    fake = Fake(w2)
    assert run(w2, "--import-from", str(w.tmp / "dataset"), "--import-from", str(w.runs), fake=fake) == FC.EXIT_OK
    assert fake.kinds()[0] == ("run_pair", "1", "2026", True)  # 끊긴 쌍은 last.pt에서 이어 간다
    assert (w2.group / "fold1_seed2026_B" / T.CKPT_DIR / T.LAST).is_file()


def test_dry_run_with_import_reports_failures_in_sources(world, capsys):
    w = world
    _complete_and_export(w, [(0, 2026)])
    w2 = _fresh(w, "session2")
    fake = Fake(w2)
    assert run(w2, "--import-from", str(w.export), "--dry-run", fake=fake) == FC.EXIT_OK
    assert fake.calls == [] and not w2.runs.exists()  # 복사하지 않았다
    write_pair(w, 1, 2026, done=2, status=None, verify=None)
    write_result(w, 1, 2026, "train", RP.EXIT_PROCESS_FAILED, timed_out=True)
    assert run(w2, "--import-from", str(w.runs), "--dry-run", fake=fake) == FC.EXIT_PAIR_FAILED
    assert "가져올 기록에 실패 기록이 있다" in capsys.readouterr().out and not w2.runs.exists()
    assert run(w2, "--import-from", str(w.runs), fake=fake) == FC.EXIT_PAIR_FAILED and fake.calls == []


def test_import_never_overwrites(world, capsys):
    w = world
    _complete_and_export(w, [(0, 2026)])
    w2 = _fresh(w, "session2")
    target = w2.group / "fold0_seed2026_A" / T.TRAIN_LOG
    target.parent.mkdir(parents=True)
    target.write_text("epoch,steps\n1,2\n", encoding="utf-8")
    fake = Fake(w2)
    assert run(w2, "--import-from", str(w.export), fake=fake) == FC.EXIT_STOPPED and fake.calls == []
    assert target.read_text(encoding="utf-8") == "epoch,steps\n1,2\n"
    assert sorted(p.name for p in w2.group.rglob("*") if p.is_file()) == [FC.STATUS_FILE, T.TRAIN_LOG]
    assert "덮어쓰지 않는다" in capsys.readouterr().out


def test_import_conflicting_sources_and_env_mismatch_copy_nothing(world):
    w = world
    _complete_and_export(w, [(0, 2026)])
    other = _fresh(w, "other")
    write_pair(other, 0, 2026, done=2, status=None, verify=None)  # 같은 쌍의 다른 상태
    w2 = _fresh(w, "session2")
    assert run(w2, "--import-from", str(w.export), "--import-from", str(other.runs)) == FC.EXIT_STOPPED
    assert not (w2.group / "fold0_seed2026_A").exists()
    # 이전 세션 기록의 패키지가 지금 환경과 다르면 아무것도 복사하지 않는다
    assert run(w2, "--import-from", str(w.export), env=probe(packages={**PKG, "numpy": "1.0"})) == FC.EXIT_STOPPED
    assert not (w2.group / "fold0_seed2026_A").exists()
    st = status(w2)
    assert "error" in st["invocation"]["import"]


def test_import_detects_tampered_zip(world):
    w = world
    (made,) = _complete_and_export(w, [(0, 2026)])
    bad = w.tmp / "bad"
    bad.mkdir()
    with zipfile.ZipFile(made["path"]) as zin, zipfile.ZipFile(bad / "x.zip", "w") as zout:
        for i in zin.infolist():
            data = zin.read(i.filename)
            if i.filename.endswith("best.pt"):
                data = data + b"!"
            zout.writestr(i, data)
    w2 = _fresh(w, "session2")
    assert run(w2, "--import-from", str(bad)) == FC.EXIT_STOPPED
    assert [p.name for p in w2.runs.rglob("*") if p.is_file()] == [FC.STATUS_FILE]  # 아무것도 복사하지 않았다
    assert "manifest와 다르다" in status(w2)["invocation"]["import"]["error"]


@pytest.mark.parametrize("bad", ["final_cv/../outside.txt", "final_cv/fold0_seed2026_A/../../outside.txt",
                                 "../outside.txt", "/abs/outside.txt", "final_cv/./x.txt", "other/x.txt",
                                 "final_cv\\..\\outside.txt"])
def test_import_refuses_path_escaping_run_group(world, bad):
    """내보내기 manifest의 경로가 run group 밖을 가리키거나 '..', '.', 절대 경로, 역슬래시를 쓰면 아무것도 복사하지
    않는다 (zip과 그것을 푼 폴더 모두)."""
    w = world
    assert FC._safe_rel(bad, GROUP) is None
    data = b"escape"
    man = {"format": FC.EXPORT_FORMAT, "run_group": GROUP,
           "files": [{"path": bad, "size": len(data), "sha256": sha256_bytes(data)}]}
    src = w.tmp / "evil"
    src.mkdir()
    with zipfile.ZipFile(src / "evil.zip", "w") as zf:
        zf.writestr(FC.EXPORT_MANIFEST, json.dumps(man))
        zf.writestr(bad, data)
    ext = w.tmp / "evil_extracted"
    ext.mkdir()
    (ext / FC.EXPORT_MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    for source in (src, ext):
        w2 = _fresh(w, f"session_{source.name}")
        fake = Fake(w2)
        assert run(w2, "--import-from", str(source), fake=fake) == FC.EXIT_STOPPED and fake.calls == []
        assert "manifest의 항목이 규칙에 맞지 않는다" in status(w2)["invocation"]["import"]["error"]
        assert [p.name for p in w2.runs.rglob("*") if p.is_file()] == [FC.STATUS_FILE]
    assert not (w.tmp / "outside.txt").exists() and not (w.runs / "outside.txt").exists()


def test_reimport_after_local_resume_skips_superseded(world):
    w = world
    write_pair(w, 0, 2026, done=2, status=None, verify=None)
    w2 = _fresh(w, "session2")
    assert run(w2, "--import-from", str(w.runs), fake=Fake(w2, pair={(1, 2026): RP.EXIT_PRECHECK})) == FC.EXIT_STOPPED
    assert states(w2)[(0, 2026)] == "complete"  # 가져온 끊긴 쌍을 이어서 끝냈다
    fake = Fake(w2)
    assert run(w2, "--import-from", str(w.runs), fake=fake) == FC.EXIT_OK  # 바뀐 파일은 건너뛴다
    assert ("run_pair", "0", "2026", True) not in fake.kinds()


# ---------- 하위 프로세스와 스크립트 정적 검사 ----------
def test_subprocess_runner_streams_output_and_returns_code(capfd):
    assert FC.run_subprocess([sys.executable, "-c", "print('hello from child'); raise SystemExit(5)"]) == 5
    assert "hello from child" in capfd.readouterr().out
    cmd = FC.script_command("run_pair", ["--fold", "0"])
    assert cmd[:2] == [sys.executable, str(REPO / "scripts" / "run_pair.py")] and cmd[2:] == ["--fold", "0"]
    assert FC.script_command("verify", ["x"])[1] == str(REPO / "scripts" / "verify_checkpoint.py")


def test_subprocess_runner_forwards_one_sigint_and_drains_output(capfd):
    """Ctrl-C(SIGINT)를 받으면 하위 프로세스에 한 번 넘기고, 정리하는 동안 오는 다음 Ctrl-C는 무시하며 출력을 끝까지 읽는다."""
    child = ("import signal, sys, time\n"
             "def stop(*a):\n"
             "    print('child got sigint', flush=True)\n"
             "    time.sleep(1.0)\n"
             "    print('child cleaned up', flush=True)\n"
             "    sys.exit(130)\n"
             "signal.signal(signal.SIGINT, stop)\n"
             "print('child ready', flush=True)\n"
             "time.sleep(30)\n")
    timers = [threading.Timer(t, lambda: os.kill(os.getpid(), signal.SIGINT)) for t in (1.5, 1.9)]
    for tm in timers:
        tm.start()
    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        FC.run_subprocess([sys.executable, "-c", child])
    for tm in timers:
        tm.join()
    out = capfd.readouterr().out
    assert out.count("child got sigint") == 1 and "child cleaned up" in out and time.monotonic() - t0 < 20


def test_script_static():
    src = (REPO / "scripts" / "run_final_cv.py").read_text(encoding="utf-8")
    ast.parse(src, feature_version=(3, 11))
    if hasattr(tokenize, "FSTRING_START"):
        assert fstring_311_problems(src) == []
    for word in ('"test"', "'test'", "MELD", "meld", "splits/", "outputs/audit", "data_root", "wav_of", "load_folds",
                 "macro_f1", "val_ce", "uar", "accuracy", "--allow-commit-change\"", ".unlink(", "rmtree", "os.remove",
                 "rmdir", "--stop-after-epoch", "--smoke-steps", "--no-pretrained"):
        assert word not in src, word
    assert [ch for ch in ("·", "—", "–") if ch in src] == []


def test_this_test_file_python311_syntax():
    src = Path(__file__).read_text(encoding="utf-8")
    ast.parse(src, feature_version=(3, 11))
    if hasattr(tokenize, "FSTRING_START"):
        assert fstring_311_problems(src) == []
