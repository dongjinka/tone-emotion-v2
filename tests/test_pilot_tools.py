"""J. Pilot 실행 도구 (design.md 10절 단계 3): scripts/run_pair.py, verify_checkpoint.py, summarize_pilot.py, preflight.py.

이 Mac에서는 학습을 돌리지 않는다. 실행 폴더는 tests/test_train.py와 같은 합성 world(화자 6명 x clip 6개)로 만든다.
  합성 설정: sampler 3화자 x 3감정(batch 9, epoch당 2 step), epochs 3(warmup 2), seeds [2026], model.pretrained false.
  모듈마다 한 번: run_pair.py로 smoke 1 step(실제 src.train 하위 프로세스 두 개, CPU에서 A 다음 B), 그 뒤 같은 폴더에
  A와 B를 2 epoch까지 돌리고(--stop-after-epoch 2) resume으로 3 epoch까지 잇는다(프로세스 안, ResNet18 사전학습 없음),
  verify_checkpoint.py를 두 실행 폴더에 돌린다. 나머지 테스트는 이 폴더를 읽거나 복사해서 고친다 (체크포인트는 복사하지
  않고 symlink로 가리킨다).
run_pair.py의 프로세스 제어(순서, 동시 실행, 실패 시 종료, 로그)는 torch를 읽지 않는 가짜 명령으로 본다. 가짜 명령과
합성 입력은 main(..., launcher=...)과 main(..., sources=...)로 넣는다 (명령행에는 없다).
"""
import ast
import copy
import csv
import importlib.util
import json
import random
import shutil
import sys
import time
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from conftest import SynthWorld

import src.audio_features as af
import src.train as T
from src.audio_features import LogMelCache, compute_norm_stats
from src.batch_sampler import build_batch_plan
from src.config import REPO
from test_train import fstring_311_problems

SEED = 2026
GROUP = "pilot"
SCRIPTS = ("run_pair", "verify_checkpoint", "summarize_pilot", "preflight")


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"pilot_tools_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RP, VC, SP, KP = (load_script(n) for n in SCRIPTS)

# src.train을 합성 입력으로 띄우는 하위 프로세스 (run_pair.py의 launcher로 넣는다. 저장소의 git 상태에 기대지 않게
# 커밋은 환경변수 TONE_EMOTION_COMMIT로 고정한다)
E2E_CHILD = (
    "import json, os, sys\n"
    "from pathlib import Path\n"
    "import src.train as T\n"
    "s = json.loads(os.environ['PILOT_TOOLS_TEST_SOURCES'])\n"
    "T.git_commit_info = lambda exclude=(): None\n"
    "src = T.DataSources(manifest_path=Path(s['manifest']), folds_dir=Path(s['folds']), cache_dir=Path(s['cache']),\n"
    "                    stats_path=Path(s['stats']), soft_labels_path=Path(s['soft']), verify_meta=False)\n"
    "sys.exit(T.main(sys.argv[1:], sources=src))\n")

# torch를 읽지 않는 가짜 학습 명령. 동작은 환경변수 RUN_PAIR_FAKE(JSON)로 정한다
FAKE_CHILD = r'''
import json, os, sys, time
argv = sys.argv[1:]
model = argv[argv.index("--model") + 1]
plan = json.loads(os.environ["RUN_PAIR_FAKE"])
p = plan.get(model, {})
events = plan["events"]
def ev(x):
    with open(events, "a") as fp:
        fp.write(x + " " + model + "\n")
ev("start")
print("fake " + model + " argv " + json.dumps(argv), flush=True)
print("fake " + model + " to stderr", file=sys.stderr, flush=True)
if p.get("wait_for"):
    t0 = time.time()
    while True:
        txt = open(events).read()
        if all(("start " + m) in txt for m in p["wait_for"]):
            break
        if time.time() - t0 > p.get("wait_timeout", 10):
            ev("timeout")
            sys.exit(9)
        time.sleep(0.05)
time.sleep(p.get("sleep", 0))
ev("end")
sys.exit(p.get("code", 0))
'''


def fake_launcher(argv):
    return [sys.executable, "-c", FAKE_CHILD, *argv]


def e2e_launcher(argv):
    return [sys.executable, "-c", E2E_CHILD, *argv]


def fix_commit(mp, commit="test-commit"):
    mp.setattr(T, "git_commit_info", lambda exclude=(): None)
    mp.setenv(T.COMMIT_ENV, commit)


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def read_csv(p):
    with open(p, newline="", encoding="utf-8") as fp:
        r = csv.DictReader(fp)
        return r.fieldnames, list(r)


def write_csv(p, fields, rows):
    with open(p, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def copy_run(src, dst, link_checkpoints=True, keep_verify=True):
    """실행 폴더 복사. checkpoints/는 원본 폴더를 가리키는 symlink로 둔다 (link_checkpoints=False면 빈 폴더).
    keep_verify=False면 verify_checkpoint.py의 결과 폴더는 복사하지 않는다."""
    dst.mkdir(parents=True)
    for p in Path(src).iterdir():
        if p.name == VC.VERIFY_DIR and not keep_verify:
            continue
        if p.name == T.CKPT_DIR:
            if link_checkpoints:
                (dst / p.name).symlink_to(p, target_is_directory=True)
            else:
                (dst / p.name).mkdir()
        elif p.is_dir():
            shutil.copytree(p, dst / p.name)
        else:
            shutil.copy2(p, dst / p.name)
    return dst


@pytest.fixture(autouse=True)
def keep_global_rng():
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    yield
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])


# ---------- 공통 실행 폴더 ----------
@pytest.fixture(scope="module")
def pilot(cfg, tmp_path_factory):
    root = tmp_path_factory.mktemp("pilot")
    (root / "world").mkdir()
    w = SynthWorld(root / "world", cfg)
    cache = LogMelCache(w.cache_dir, cfg, w.manifest.sha256)
    stats_path = root / "norm_stats.json"
    stats_path.write_text(json.dumps(
        {"folds": [compute_norm_stats(cache, w.folds[f], w.manifest).to_dict() for f in (0, 1)]}), encoding="utf-8")
    sources = T.DataSources(manifest_path=w.manifest_path, folds_dir=w.folds_dir, cache_dir=w.cache_dir,
                            stats_path=stats_path, soft_labels_path=w.soft_labels_path, verify_meta=False)
    c = copy.deepcopy(cfg)
    c["sampler"].update(n_speakers=3, n_emotions=3, fallback=[], stop_min_batch_size=9, plan_epochs=3)
    c["training"].update(epochs=3, seeds=[SEED])
    c["model"]["pretrained"] = False
    cfg_path = root / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cfg_dict, _ = T.read_config(cfg_path)
    plans = root / "plans"
    plans.mkdir()
    for f in (0, 1):
        plan = build_batch_plan(cfg_dict, w.manifest, w.folds[f], SEED)
        assert plan.steps_per_epoch == 2 and plan.meta["stop_criterion"]["passed"]
        for p, b in plan.files(plans).items():
            p.write_bytes(b)
    runs = root / "runs"
    common = ["--fold", "0", "--seed", str(SEED), "--run-group", GROUP, "--config", str(cfg_path),
              "--plans-dir", str(plans), "--runs-dir", str(runs)]
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    with pytest.MonkeyPatch.context() as mp:
        fix_commit(mp)
        mp.setenv("PILOT_TOOLS_TEST_SOURCES", json.dumps({
            "manifest": str(w.manifest_path), "folds": str(w.folds_dir), "cache": str(w.cache_dir),
            "stats": str(stats_path), "soft": str(w.soft_labels_path)}))
        t0 = time.monotonic()
        smoke_code = RP.main(common + ["--devices", "cpu", "cpu", "--smoke-steps", "1",
                                       "--record", "cache=inputs/logmel"], launcher=e2e_launcher)
        smoke_seconds = time.monotonic() - t0
        for extra in (["--stop-after-epoch", "2"], ["--resume"]):
            for m in ("A", "B"):
                assert T.main(["--model", m, "--device", "cpu", *common, *extra,
                               "--record", "cache=inputs/logmel"], sources=sources) == T.EXIT_OK
        dirs = {m: runs / GROUP / T.run_name(0, SEED, m) for m in ("A", "B")}
        verify_codes = {m: VC.main([str(d), "--config", str(cfg_path), "--plans-dir", str(plans)], sources=sources)
                        for m, d in dirs.items()}
    random.setstate(rng[0])
    np.random.set_state(rng[1])
    torch.set_rng_state(rng[2])
    return SimpleNamespace(root=root, world=w, sources=sources, cfg_path=cfg_path, cfg=cfg_dict, plans=plans,
                           runs=runs, dirs=dirs, smoke_code=smoke_code, smoke_seconds=smoke_seconds,
                           verify_codes=verify_codes, common=common)


def pair_copy(pilot, root):
    """두 실행 폴더를 root/<runs>/pilot/ 아래로 복사한다 (checkpoints는 symlink)."""
    return {m: copy_run(d, root / "runs" / GROUP / d.name) for m, d in pilot.dirs.items()}


# ---------- run_pair.py: 실제 src.train (smoke) ----------
def test_run_pair_smoke_end_to_end(pilot):
    """run_pair.py가 src.train 두 프로세스를 띄워 smoke 폴더를 만들고 대조한다. 로그와 결과 파일이 남는다."""
    assert pilot.smoke_code == RP.EXIT_OK
    for m in ("A", "B"):
        sm = pilot.dirs[m] / T.SMOKE_DIR
        meta = read_json(sm / T.RUN_META)
        assert meta["smoke_steps"] == 1 and meta["sessions"][-1]["end"]["status"] == "smoke_done"
        assert meta["external"] == {"cache": "inputs/logmel"}
        assert not (sm / T.CKPT_DIR).exists()
    logs = sorted((pilot.runs / GROUP / RP.LOG_DIR / f"fold0_seed{SEED}").iterdir())
    assert len(logs) == 1 and logs[0].name.endswith("_smoke")
    res = read_json(logs[0] / RP.RESULT_FILE)
    assert res["exit_code"] == 0 and res["sequential"] is True
    assert res["pair_check"]["performed"] and res["pair_check"]["mismatches"] == []
    assert res["pair_check"]["dirs"] == {m: str(pilot.dirs[m] / T.SMOKE_DIR) for m in "AB"}
    assert {m: res["processes"][m]["returncode"] for m in "AB"} == {"A": 0, "B": 0}
    a_start, b_start = res["processes"]["A"]["started_at"], res["processes"]["B"]["started_at"]
    assert a_start <= b_start and res["processes"]["A"]["ended_at"] <= b_start  # 같은 장치라 순서대로
    for m in ("A", "B"):
        text = (logs[0] / f"{m}.log").read_text(encoding="utf-8")
        assert f"[{m} fold 0 seed {SEED}] epoch 1/3" in text


# ---------- run_pair.py: 가짜 명령 ----------
def _rp_args(pilot, runs, *extra):
    return ["--fold", "0", "--seed", str(SEED), "--run-group", GROUP, "--config", str(pilot.cfg_path),
            "--runs-dir", str(runs), *extra]


def _set_fake(mp, tmp_path, **models):
    events = tmp_path / "events.txt"
    events.write_text("", encoding="utf-8")
    mp.setenv("RUN_PAIR_FAKE", json.dumps({"events": str(events), **models}))
    return events


def _result(runs):
    d = sorted((Path(runs) / GROUP / RP.LOG_DIR / f"fold0_seed{SEED}").iterdir())
    return d, read_json(d[-1] / RP.RESULT_FILE)


def test_run_pair_commands_differ_only_in_model_and_device(pilot, tmp_path):
    seen = {}

    def launcher(argv):
        seen[argv[argv.index("--model") + 1]] = list(argv)
        return [sys.executable, "-c", "import sys; sys.exit(0)"]

    runs = tmp_path / "runs"
    code = RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu", "--stop-after-epoch", "2", "--num-workers", "0",
                            "--plans-dir", str(pilot.plans), "--record", "a=1", "--record", "b=x:2"),
                   launcher=launcher)
    assert seen["A"][:4] == ["--model", "A", "--device", "cpu"]
    assert seen["B"][:4] == ["--model", "B", "--device", "cpu"]
    assert seen["A"][4:] == seen["B"][4:]
    rest = seen["A"][4:]
    for opt in ("--stop-after-epoch", "--num-workers", "--plans-dir", "--runs-dir", "--config", "--record"):
        assert opt in rest
    assert rest.count("--record") == 2 and "--no-pretrained" not in rest
    assert rest[rest.index("--runs-dir") + 1] == str(runs.resolve())
    # 실행 폴더가 없으니 대조할 수 없다: 0이 아닌 코드
    assert code == RP.EXIT_PAIR_MISMATCH
    _, res = _result(runs)
    assert res["pair_check"]["performed"] is False and res["pair_check"]["error"]


def test_run_pair_has_no_per_model_or_no_pretrained_option(pilot, tmp_path):
    help_text = RP.build_parser().format_help()
    assert "--no-pretrained" not in help_text
    with pytest.raises(SystemExit) as e:
        RP.main(_rp_args(pilot, tmp_path, "--no-pretrained"), launcher=fake_launcher)
    assert e.value.code == 2
    opts = {s for a in RP.build_parser()._actions for s in a.option_strings}
    assert not any(o.endswith(("-a", "-b", "_a", "_b")) for o in opts)


def test_run_pair_same_device_runs_sequentially(pilot, tmp_path, monkeypatch, capsys):
    events = _set_fake(monkeypatch, tmp_path, A={"sleep": 0.3}, B={})
    runs = tmp_path / "runs"
    RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu"), launcher=fake_launcher)
    assert events.read_text(encoding="utf-8").split("\n")[:4] == ["start A", "end A", "start B", "end B"]
    out = capsys.readouterr().out
    assert "[A] fake A argv" in out and "[B] fake B to stderr" in out


def test_run_pair_different_devices_run_together(pilot, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "resolve_device", lambda name: None)  # 이 Mac에는 cuda:0, cuda:1이 없다
    events = _set_fake(monkeypatch, tmp_path, A={"wait_for": ["A", "B"], "wait_timeout": 8},
                       B={"wait_for": ["A", "B"], "wait_timeout": 8})
    runs = tmp_path / "runs"
    RP.main(_rp_args(pilot, runs), launcher=fake_launcher)  # 기본 --devices cuda:0 cuda:1
    _, res = _result(runs)
    assert res["sequential"] is False and res["devices"] == {"A": "cuda:0", "B": "cuda:1"}
    assert {m: res["processes"][m]["returncode"] for m in "AB"} == {"A": 0, "B": 0}
    assert "timeout" not in events.read_text(encoding="utf-8")


def test_run_pair_failure_terminates_other(pilot, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "resolve_device", lambda name: None)
    events = _set_fake(monkeypatch, tmp_path, A={"wait_for": ["B"], "code": 3}, B={"sleep": 60})
    runs = tmp_path / "runs"
    t0 = time.monotonic()
    code = RP.main(_rp_args(pilot, runs), launcher=fake_launcher)
    assert time.monotonic() - t0 < 20
    assert code == RP.EXIT_PROCESS_FAILED
    _, res = _result(runs)
    assert res["processes"]["A"]["returncode"] == 3
    assert res["processes"]["A"]["status"] == "exited"
    assert res["processes"]["B"]["status"] == "terminated" and res["processes"]["B"]["returncode"] != 0
    assert res["pair_check"]["performed"] is False and res["exit_code"] == RP.EXIT_PROCESS_FAILED
    assert "end B" not in events.read_text(encoding="utf-8")


def test_run_pair_keep_other_on_failure(pilot, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "resolve_device", lambda name: None)
    _set_fake(monkeypatch, tmp_path, A={"code": 3}, B={"sleep": 0.5})
    runs = tmp_path / "runs"
    assert RP.main(_rp_args(pilot, runs, "--keep-other-on-failure"), launcher=fake_launcher) == RP.EXIT_PROCESS_FAILED
    _, res = _result(runs)
    assert res["processes"]["B"]["status"] == "exited" and res["processes"]["B"]["returncode"] == 0


def test_run_pair_sequential_failure_skips_b(pilot, tmp_path, monkeypatch):
    events = _set_fake(monkeypatch, tmp_path, A={"code": 2}, B={})
    runs = tmp_path / "runs"
    assert RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu"), launcher=fake_launcher) == RP.EXIT_PROCESS_FAILED
    _, res = _result(runs)
    assert res["processes"]["A"]["returncode"] == 2
    assert res["processes"]["B"]["status"] == "not_started" and res["processes"]["B"]["returncode"] is None
    assert "start B" not in events.read_text(encoding="utf-8")


def test_run_pair_logs_not_overwritten(pilot, tmp_path, monkeypatch):
    _set_fake(monkeypatch, tmp_path, A={}, B={})
    runs = tmp_path / "runs"
    RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu"), launcher=fake_launcher)
    dirs, _ = _result(runs)
    first = {p.name: p.read_bytes() for p in dirs[0].iterdir()}
    assert {"A.log", "B.log", RP.RESULT_FILE} <= set(first)
    assert b"fake A argv" in first["A.log"] and b"fake A to stderr" in first["A.log"]
    RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu"), launcher=fake_launcher)
    dirs2, _ = _result(runs)
    assert len(dirs2) == 2
    assert {p.name: p.read_bytes() for p in dirs2[0].iterdir()} == first


def test_run_pair_timeout_concurrent_terminates_both(pilot, tmp_path, monkeypatch, capsys):
    """--timeout-seconds가 지나면 함께 도는 두 프로세스를 끝내고 pair_result.json에 시간 초과를 남긴다 (종료 코드 3)."""
    monkeypatch.setattr(T, "resolve_device", lambda name: None)
    events = _set_fake(monkeypatch, tmp_path, A={"sleep": 60}, B={"sleep": 60})
    runs = tmp_path / "runs"
    t0 = time.monotonic()
    code = RP.main(_rp_args(pilot, runs, "--timeout-seconds", "1.5"), launcher=fake_launcher)
    assert 1.5 <= time.monotonic() - t0 < 20
    assert code == RP.EXIT_PROCESS_FAILED
    _, res = _result(runs)
    assert res["timeout"]["seconds"] == 1.5 and res["timeout"]["timed_out"] is True and res["timeout"]["at"]
    for m in "AB":
        assert res["processes"][m]["status"] == "terminated" and res["processes"][m]["returncode"] != 0
    assert res["pair_check"]["performed"] is False and "시간 제한" in res["pair_check"]["error"]
    assert res["exit_code"] == RP.EXIT_PROCESS_FAILED
    assert "end" not in events.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert "시간 제한 1.5초가 지나 A를 끝낸다" in out and "시간 제한 1.5초가 지나 멈췄다" in out


def test_run_pair_timeout_sequential_skips_b(pilot, tmp_path, monkeypatch):
    """순서대로 돌 때 A가 도는 중에 시간이 지나면 A를 끝내고 B는 시작하지 않는다."""
    events = _set_fake(monkeypatch, tmp_path, A={"sleep": 60}, B={})
    runs = tmp_path / "runs"
    code = RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu", "--timeout-seconds", "1"), launcher=fake_launcher)
    assert code == RP.EXIT_PROCESS_FAILED
    _, res = _result(runs)
    assert res["timeout"]["timed_out"] is True
    assert res["processes"]["A"]["status"] == "terminated"
    assert res["processes"]["B"]["status"] == "not_started" and res["processes"]["B"]["returncode"] is None
    assert "start B" not in events.read_text(encoding="utf-8")


def test_run_pair_timeout_sequential_deadline_before_b(pilot, tmp_path, monkeypatch, capsys):
    """A가 0으로 끝났어도 그때 시간 제한이 지났으면 B를 시작하지 않는다 (시간 제한은 쌍 전체에 적용한다)."""
    events = _set_fake(monkeypatch, tmp_path, A={"sleep": 1.5}, B={})

    def wait_past_deadline(procs, kill_other, deadline=None, timeout_seconds=None):  # A가 끝날 때까지 기다린다
        while any(p.running() for p in procs.values()):
            time.sleep(0.05)
        return False

    monkeypatch.setattr(RP, "_wait_concurrent", wait_past_deadline)
    runs = tmp_path / "runs"
    code = RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu", "--timeout-seconds", "0.5"), launcher=fake_launcher)
    assert code == RP.EXIT_PROCESS_FAILED
    _, res = _result(runs)
    assert res["timeout"]["timed_out"] is True
    assert res["processes"]["A"]["status"] == "exited" and res["processes"]["A"]["returncode"] == 0
    assert res["processes"]["B"]["status"] == "not_started"
    assert "start B" not in events.read_text(encoding="utf-8")
    assert "시간 제한 0.5초가 지나 B를 시작하지 않는다" in capsys.readouterr().out


def test_run_pair_timeout_not_reached_or_absent(pilot, tmp_path, monkeypatch):
    """시간 안에 끝나면 지금과 같다 (종료 코드는 대조 결과로 정한다). 주지 않으면 seconds는 null이다."""
    monkeypatch.setattr(T, "resolve_device", lambda name: None)
    _set_fake(monkeypatch, tmp_path, A={}, B={})
    for i, extra in enumerate((["--timeout-seconds", "60"], [], ["--devices", "cpu", "cpu", "--timeout-seconds", "60"])):
        runs = tmp_path / f"runs{i}"
        code = RP.main(_rp_args(pilot, runs, *extra), launcher=fake_launcher)
        _, res = _result(runs)
        assert code == RP.EXIT_PAIR_MISMATCH  # 가짜 명령이라 실행 폴더가 없어 대조할 수 없다 (시간 초과가 아니다)
        assert res["timeout"] == {"seconds": 60.0 if extra else None, "timed_out": False, "at": None}
        assert {m: res["processes"][m]["status"] for m in "AB"} == {"A": "exited", "B": "exited"}
        assert res["pair_check"]["error"] and "시간 제한" not in res["pair_check"]["error"]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_run_pair_timeout_must_be_positive(pilot, tmp_path, value, capsys):
    calls = []

    def launcher(argv):
        calls.append(argv)
        return fake_launcher(argv)

    runs = tmp_path / "runs"
    assert RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu", "--timeout-seconds", value),
                   launcher=launcher) == RP.EXIT_PRECHECK
    assert calls == [] and "--timeout-seconds" in capsys.readouterr().err


@pytest.mark.parametrize("case", ["fresh_with_records", "resume_without_last"])
def test_run_pair_precheck_refuses_before_launch(pilot, tmp_path, case):
    runs = tmp_path / "runs"
    d = runs / GROUP / T.run_name(0, SEED, "B")
    d.mkdir(parents=True)
    (d / "x.txt").write_text("x", encoding="utf-8")
    calls = []

    def launcher(argv):
        calls.append(argv)
        return fake_launcher(argv)

    extra = ["--resume"] if case == "resume_without_last" else []
    assert RP.main(_rp_args(pilot, runs, "--devices", "cpu", "cpu", *extra), launcher=launcher) == RP.EXIT_PRECHECK
    assert calls == [] and not (runs / GROUP / RP.LOG_DIR).exists()


def test_run_pair_pair_check_pass_and_mismatch(pilot, tmp_path, monkeypatch):
    """--resume으로 이미 끝난 실행 폴더(복사본)를 대조한다. 같으면 0, 식별 정보가 다르면 1."""
    _set_fake(monkeypatch, tmp_path, A={}, B={})
    dirs = pair_copy(pilot, tmp_path)
    runs = tmp_path / "runs"
    args = _rp_args(pilot, runs, "--devices", "cpu", "cpu", "--resume")
    assert RP.main(args, launcher=fake_launcher) == RP.EXIT_OK
    meta = read_json(dirs["B"] / T.RUN_META)
    meta["identity"]["norm_mean"] += 1.0
    (dirs["B"] / T.RUN_META).write_text(json.dumps(meta), encoding="utf-8")
    assert RP.main(args, launcher=fake_launcher) == RP.EXIT_PAIR_MISMATCH
    _, res = _result(runs)
    assert any(x.startswith("norm_mean") for x in res["pair_check"]["mismatches"])


# ---------- verify_checkpoint.py ----------
def _verify_files(d):
    return sorted((Path(d) / VC.VERIFY_DIR).glob("verify_*.json"))


def test_verify_passes_on_both_runs(pilot):
    assert pilot.verify_codes == {"A": 0, "B": 0}
    for m, d in pilot.dirs.items():
        files = _verify_files(d)
        assert len(files) == 1
        res = read_json(files[0])
        assert res["status"] == "pass" and res["exit_code"] == 0 and all(x["ok"] for x in res["checks"])
        assert res["best_sha256"] == T.sha256_file(d / T.CKPT_DIR / T.BEST)
        assert {k: v["cells_different"] for k, v in res["comparison"].items()} == {"checkpoint": 0, "val_log": 0}
        assert res["device"]["same_device_type"] is True
        assert res["model_type"] == m


def test_verify_reads_only_val_clips_and_no_test_dataset(pilot, tmp_path, monkeypatch):
    roles, read = [], []
    real_ds, real_get = T.CremaLogMelDataset, af.LogMelCache.get

    class Spy(real_ds):
        def __init__(self, cfg, fold, role, *a, **k):
            roles.append(role)
            super().__init__(cfg, fold, role, *a, **k)

    def get(self, clip_id):
        read.append(clip_id)
        return real_get(self, clip_id)

    monkeypatch.setattr(T, "CremaLogMelDataset", Spy)
    monkeypatch.setattr(af.LogMelCache, "get", get)
    out = tmp_path / "v"
    code = VC.main([str(pilot.dirs["B"]), "--config", str(pilot.cfg_path), "--plans-dir", str(pilot.plans),
                    "--out-dir", str(out)], sources=pilot.sources)
    assert code == 0
    assert sorted(set(roles)) == ["train", "val"]
    assert read and set(read) == set(pilot.world.clips(0, "val"))
    assert not set(read) & set(pilot.world.clips(0, "test"))
    assert len(list(out.glob("verify_*.json"))) == 1


def _tampered_best(pilot, tmp_path):
    d = copy_run(pilot.dirs["A"], tmp_path / "A", link_checkpoints=False, keep_verify=False)
    ck_dir = pilot.dirs["A"] / T.CKPT_DIR
    (d / T.CKPT_DIR / T.LAST).symlink_to(ck_dir / T.LAST)
    best = T.load_checkpoint(ck_dir / T.BEST)
    cm = best["val_metrics"]["confusion_matrix"]
    n = sum(map(sum, cm))
    c = next(j for j in range(len(cm)) if sum(row[j] for row in cm) != n)  # 원래 예측이 모두 c가 아닌 클래스
    st = best["model_state"]
    st["classifier.weight"].zero_()
    st["classifier.bias"].fill_(-10.0)
    st["classifier.bias"][c] = 10.0
    torch.save(best, d / T.CKPT_DIR / T.BEST)
    return d


def test_verify_fails_on_tampered_weights(pilot, tmp_path):
    d = _tampered_best(pilot, tmp_path)
    assert VC.main([str(d), "--config", str(pilot.cfg_path), "--plans-dir", str(pilot.plans)],
                   sources=pilot.sources) == VC.EXIT_FAIL
    files = _verify_files(d)
    assert len(files) == 1
    res = read_json(files[0])
    assert res["status"] == "fail"
    for k in ("checkpoint", "val_log"):
        assert res["comparison"][k]["cells_different"] > 0
        assert res["comparison"][k]["confusion_matrix_equal"] is False
        assert set(res["comparison"][k]["metric_diff_recomputed_minus_recorded"]) == {"accuracy", "macro_f1", "uar",
                                                                                        "val_ce", "val_soft_ce"}


def test_verify_fails_on_val_log_tamper(pilot, tmp_path):
    d = copy_run(pilot.dirs["A"], tmp_path / "A", keep_verify=False)
    best_epoch = T.load_checkpoint(d / T.CKPT_DIR / T.BEST)["epoch"]
    lines = [json.loads(x) for x in (d / T.VAL_LOG).read_text(encoding="utf-8").splitlines()]
    row = next(x for x in lines if x["epoch"] == best_epoch)
    cm = row["confusion_matrix"]
    i = next(r for r in range(len(cm)) if sum(cm[r]) > 0)
    j = next(k for k in range(len(cm[i])) if cm[i][k] > 0)
    cm[i][j] -= 1
    cm[i][(j + 1) % len(cm[i])] += 1
    (d / T.VAL_LOG).write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    assert VC.main([str(d), "--config", str(pilot.cfg_path), "--plans-dir", str(pilot.plans)],
                   sources=pilot.sources) == VC.EXIT_FAIL
    files = _verify_files(d)
    assert len(files) == 1
    res = read_json(files[0])
    assert res["comparison"]["checkpoint"]["cells_different"] == 0
    assert res["comparison"]["val_log"]["cells_different"] == 2


def test_verify_fails_when_last_misses_required_key(pilot, tmp_path):
    d = copy_run(pilot.dirs["B"], tmp_path / "B", link_checkpoints=False, keep_verify=False)
    ck_dir = pilot.dirs["B"] / T.CKPT_DIR
    (d / T.CKPT_DIR / T.BEST).symlink_to(ck_dir / T.BEST)
    last = T.load_checkpoint(ck_dir / T.LAST)
    assert set(VC.RESUME_REQUIRED_KEYS) <= set(last)
    del last["optimizer_state"]
    torch.save(last, d / T.CKPT_DIR / T.LAST)
    assert VC.main([str(d), "--config", str(pilot.cfg_path), "--plans-dir", str(pilot.plans)],
                   sources=pilot.sources) == VC.EXIT_FAIL
    files = _verify_files(d)
    assert len(files) == 1
    res = read_json(files[0])
    bad = [x for x in res["checks"] if not x["ok"]]
    assert bad and "optimizer_state" in bad[0]["detail"] and "comparison" not in res


def test_verify_config_mismatch_and_missing_inputs(pilot, tmp_path):
    other = tmp_path / "other.yaml"
    other.write_bytes(pilot.cfg_path.read_bytes() + b"\n# changed\n")
    out = tmp_path / "v"
    assert VC.main([str(pilot.dirs["A"]), "--config", str(other), "--plans-dir", str(pilot.plans),
                    "--out-dir", str(out)], sources=pilot.sources) == VC.EXIT_FAIL
    assert VC.main([str(tmp_path / "nope"), "--config", str(pilot.cfg_path)]) == VC.EXIT_NOT_STARTED
    d = copy_run(pilot.dirs["A"], tmp_path / "A")
    (d / T.RUN_META).unlink()
    assert VC.main([str(d), "--config", str(pilot.cfg_path), "--out-dir", str(out)]) == VC.EXIT_NOT_STARTED


# ---------- summarize_pilot.py ----------
def _summarize(pilot, dirs, out):
    code = SP.main([str(dirs["A"]), str(dirs["B"]), "--config", str(pilot.cfg_path), "--out-dir", str(out)],
                   sources=pilot.sources)
    return code, read_json(out / SP.REPORT_JSON), (out / SP.REPORT_TXT).read_text(encoding="utf-8")


def _status(rep):
    return {x["id"]: x["status"] for x in rep["judged"]}


@pytest.fixture(scope="module")
def report(pilot, tmp_path_factory):
    return _summarize(pilot, pilot.dirs, tmp_path_factory.mktemp("report"))


def _loss_decreases(d):
    _, tl = read_csv(d / T.TRAIN_LOG)
    return float(tl[-1]["train_total_mean"]) < float(tl[0]["train_total_mean"])


def test_summarize_untampered(report, pilot):
    code, rep, _ = report
    st = _status(rep)
    assert set(st) == {"pair_check", "config_current", "same_init", "same_optimizer", "same_batch_plan",
                       "pretrained_as_config", "loss_recorded", "train_loss_decreases", "anchor_recorded",
                       "diagnostics_recorded", "sampler_stop", "grad_norm_recorded", "timing_recorded",
                       "records_continuous", "checkpoint_verified", "validation_works"}
    # CPU 실행이라 peak VRAM이 없다. 합성 world의 라벨은 입력과 무관한 난수라 train loss 감소는 기록대로 판정된다.
    # 나머지는 모두 통과
    want_decrease = all(_loss_decreases(d) for d in pilot.dirs.values())
    assert st["train_loss_decreases"] == ("pass" if want_decrease else "fail")
    assert {k for k, v in st.items() if v != "pass"} - {"train_loss_decreases"} == {"timing_recorded"}
    assert code == SP.EXIT_NOT_PASSED and rep["summary"]["all_pass"] is False
    timing = next(x for x in rep["judged"] if x["id"] == "timing_recorded")
    assert "VRAM" in timing["detail"] and "cpu" in timing["detail"]


def test_summarize_numbers(report, pilot):
    _, rep, text = report
    n = rep["numbers"]
    rows = n["loss"]["rows"]
    assert [r["epoch"] for r in rows] == [1, 2, 3]
    assert all(r["A_ce"] is not None and r["B_sac"] is not None for r in rows)
    assert n["sac_anchors"]["valid_anchor_fraction_min"] == 1.0 and n["sac_anchors"]["n_steps"] == 6
    assert set(n["grad_norm"]["A"]) == {"total", "backbone", "classifier"}
    assert set(n["grad_norm"]["B"]) == {"total", "backbone", "classifier", "projector"}
    assert [r["epoch"] for r in n["diagnostics"]["rows"]] == [1, 2, 3]
    med = {}
    for m, d in pilot.dirs.items():
        _, tl = read_csv(d / T.TRAIN_LOG)
        med[m] = float(np.median([float(x["epoch_seconds"]) for x in tl]))
    te = n["time_estimate"]
    assert te["t_epoch_pair_seconds"] == pytest.approx(max(med.values()))
    assert te["E"] == 3 and te["n_folds"] == pilot.cfg["data"]["n_folds"] == 5
    assert [(x["n_seeds"], x["n_conditions"], x["n_pairs"]) for x in te["estimates"]] == [(3, 2, 30)]  # P1, P2 각 15쌍
    for x in te["estimates"]:
        assert x["hours"] == pytest.approx(x["n_pairs"] * 3 * max(med.values()) / 3600)
    assert "T_setup과 T_eval은 넣지 않았다" in te["formula"]
    assert "kaggle" not in json.dumps(n).lower()
    assert n["smoke"]["A"]["status"] == "smoke_done" and n["smoke"]["pair_check_mismatches"] == []
    assert [(s["start_epoch"], s["last_epoch"], s["resume"]) for s in n["sessions"]["B"]] == [(0, 2, False), (2, 3, True)]
    assert "숫자만" in text and "Kaggle" not in text


def test_summarize_sac_minus_log_p(report, pilot):
    """숫자 절에 SAC 하한 log|P|를 뺀 값과 그 비율이 epoch마다 나온다 (판정 항목은 늘지 않는다). 합성 batch는 3화자 x
    3감정이라 모든 anchor의 |P|가 2다. step마다 계산하므로 |P|가 다른 step이 섞이면 log(평균)이 아니라 평균 log다."""
    _, rep, text = report
    lam = pilot.cfg["loss"]["lambda_sac"]
    for r in rep["numbers"]["loss"]["rows"]:
        assert r["B_log_p"] == pytest.approx(np.log(2))
        assert r["B_sac_minus_log_p"] == pytest.approx(r["B_sac"] - np.log(2))
        assert r["B_lambda_sac_minus_log_p_over_ce"] == pytest.approx(lam * (r["B_sac"] - np.log(2)) / r["B_ce"])
    assert "lambda x (SAC - log|P|) / CE 평균" in text and len(rep["judged"]) == 16
    run = SimpleNamespace(step_log=[{"epoch": "1", "sac": "2.0", "mean_positive_count": "5"},
                                    {"epoch": "1", "sac": "1.5", "mean_positive_count": "3"},
                                    {"epoch": "2", "sac": "2.0", "mean_positive_count": ""}])
    got = SP.sac_minus_log_p(run)
    assert got[1] == pytest.approx(((np.log(5) + np.log(3)) / 2, (2.0 - np.log(5) + 1.5 - np.log(3)) / 2))
    assert got[2] == (None, None)


def test_summarize_has_no_val_metric_values_or_recommendations(report, pilot):
    _, rep, text = report
    blob = json.dumps(rep, ensure_ascii=False) + text
    for word in ("macro_f1", "Macro-F1", "val_accuracy", "val_uar", "val_ce", "val_recall", "uar", "accuracy",
                 "권장", "추천", "늘리", "줄이", "우세", "더 좋", "더 낫"):
        assert word not in blob, word
    # 기록된 val 지표 값이 보고서에 들어가지 않는다 (짧은 값은 다른 숫자의 일부와 우연히 겹칠 수 있어 뺀다)
    for d in pilot.dirs.values():
        for x in (json.loads(s) for s in (d / T.VAL_LOG).read_text(encoding="utf-8").splitlines()):
            for k in ("value", "val_ce", "macro_f1", "uar", "accuracy"):
                if len(repr(x[k])) >= 8:
                    assert repr(x[k]) not in blob, (k, x[k])


def _tamper_csv(path, fn):
    fields, rows = read_csv(path)
    rows = fn(rows)
    write_csv(path, fields, rows)


def _set(rows, i, col, v):
    rows[i][col] = v
    return rows


def _meta_edit(path, fn):
    meta = read_json(path)
    fn(meta)
    path.write_text(json.dumps(meta), encoding="utf-8")


def _verify_status(d, status):
    for p in _verify_files(d):
        res = read_json(p)
        res["status"] = status
        p.write_text(json.dumps(res), encoding="utf-8")


def _val_log_edit(path):
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    cm = lines[0]["confusion_matrix"]
    cm[0][0] += 1
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")


TAMPERS = {
    "drop_train_row": ("B", T.TRAIN_LOG, lambda p: _tamper_csv(p, lambda r: r[:-1]), "records_continuous", "fail"),
    "drop_step_row": ("A", T.STEP_LOG, lambda p: _tamper_csv(p, lambda r: r[:2] + r[3:]), "same_batch_plan", "fail"),
    "sac_empty": ("B", T.TRAIN_LOG, lambda p: _tamper_csv(p, lambda r: _set(r, 1, "train_sac_mean", "")),
                  "loss_recorded", "fail"),
    "sac_nan": ("B", T.STEP_LOG, lambda p: _tamper_csv(p, lambda r: _set(r, 3, "sac", "nan")), "loss_recorded", "fail"),
    "anchor_missing": ("B", T.STEP_LOG, lambda p: _tamper_csv(p, lambda r: _set(r, 0, "mean_positive_count", "")),
                       "anchor_recorded", "fail"),
    "anchor_below_one": ("B", T.STEP_LOG, lambda p: _tamper_csv(p, lambda r: _set(r, 0, "valid_anchor_fraction", "0.5")),
                         "sampler_stop", "fail"),
    "grad_nan": ("A", T.TRAIN_LOG, lambda p: _tamper_csv(p, lambda r: _set(r, 2, "grad_norm_backbone_max", "nan")),
                 "grad_norm_recorded", "fail"),
    "val_count": ("A", T.VAL_LOG, _val_log_edit, "validation_works", "fail"),
    "identity": ("B", T.RUN_META, lambda p: _meta_edit(p, lambda m: m["identity"].update(norm_std=9.0)),
                 "pair_check", "fail"),
    "projector_lr": ("B", T.RUN_META, lambda p: _meta_edit(
        p, lambda m: m["optimizer"]["param_groups"][2].update(base_lr=0.5)), "same_optimizer", "fail"),
    "no_projector_init": ("B", T.RUN_META, lambda p: _meta_edit(p, lambda m: m["model"]["init_sha256"].pop("projector")),
                          "same_init", "fail"),
    "failure_file": ("B", T.FAILURE, lambda p: p.write_text("{}", encoding="utf-8"), "records_continuous", "fail"),
    "diag_nan": ("B", T.TRAIN_LOG, lambda p: _tamper_csv(p, lambda r: _set(r, 1, "train_pos_cos_mean", "nan")),
                 "diagnostics_recorded", "fail"),
    "diag_a_value": ("A", T.TRAIN_LOG, lambda p: _tamper_csv(p, lambda r: _set(r, 0, "train_neg_cos_mean", "0.1")),
                     "diagnostics_recorded", "fail"),
    "verify_failed": ("A", None, lambda d: _verify_status(d, "fail"), "checkpoint_verified", "fail"),
    "verify_missing": ("B", None, lambda d: shutil.rmtree(d / VC.VERIFY_DIR), "checkpoint_verified", "not_checked"),
}


@pytest.mark.parametrize("case", sorted(TAMPERS))
def test_summarize_item_fails_on_tamper(pilot, tmp_path, case):
    model, name, fn, item, want = TAMPERS[case]
    dirs = pair_copy(pilot, tmp_path)
    fn(dirs[model] / name if name else dirs[model])
    code, rep, _ = _summarize(pilot, dirs, tmp_path / "out")
    assert _status(rep)[item] == want, next(x for x in rep["judged"] if x["id"] == item)
    assert code == SP.EXIT_NOT_PASSED  # CPU 실행이라 timing_recorded는 언제나 fail


def _set_total(rows, first, last):
    rows[0]["train_total_mean"], rows[-1]["train_total_mean"] = str(first), str(last)
    return rows


@pytest.mark.parametrize("a_last,b_last,want", [(1.0, 1.5, "pass"), (2.0, 1.5, "fail"), (1.0, 2.5, "fail"),
                                                 ("nan", 1.5, "fail")])
def test_summarize_train_loss_decreases(pilot, tmp_path, a_last, b_last, want):
    """train_loss_decreases는 두 실행 모두 마지막 epoch의 train total 평균이 첫 epoch보다 작을 때만 pass다
    (design.md 10절 단계 3). 첫 epoch는 A 2.0, B 2.0으로 둔다."""
    dirs = pair_copy(pilot, tmp_path)
    _tamper_csv(dirs["A"] / T.TRAIN_LOG, lambda r: _set_total(r, 2.0, a_last))
    _tamper_csv(dirs["B"] / T.TRAIN_LOG, lambda r: _set_total(r, 2.0, b_last))
    _, rep, _ = _summarize(pilot, dirs, tmp_path / "out")
    item = next(x for x in rep["judged"] if x["id"] == "train_loss_decreases")
    assert item["status"] == want, item
    assert item["values"]["A"]["first"] == 2.0 and item["values"]["B"]["n_epochs"] == 3


def test_summarize_does_not_overwrite_and_bad_input(pilot, report, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / SP.REPORT_JSON).write_text("{}", encoding="utf-8")
    assert SP.main([str(pilot.dirs["A"]), str(pilot.dirs["B"]), "--config", str(pilot.cfg_path), "--out-dir",
                    str(out)], sources=pilot.sources) == SP.EXIT_INPUT
    assert (out / SP.REPORT_JSON).read_text(encoding="utf-8") == "{}"
    assert SP.main([str(tmp_path / "x"), str(pilot.dirs["B"]), "--config", str(pilot.cfg_path)]) == SP.EXIT_INPUT


# ---------- preflight.py ----------
def _pf_config(pilot, tmp_path, plans=None, **model):
    c = copy.deepcopy(pilot.cfg)
    c["data"]["n_folds"] = 2
    c["sampler"]["batch_plans_dir"] = str(plans or pilot.plans)
    c["model"].update(model)
    p = tmp_path / "pf_config.yaml"
    p.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return p


def _pf(pilot, tmp_path, cfg_path, sources=None, runner=None):
    calls = []

    def ok_runner(config_path, seeds):
        calls.append((Path(config_path), list(seeds)))
        return 0, "PASS fold 0 seed 2026\nPASS fold 1 seed 2026\n"

    out = tmp_path / f"pf_{time.monotonic_ns()}.json"
    code = KP.main(["--config", str(cfg_path), "--runs-dir", str(tmp_path / "runs"), "--out", str(out)],
                   sources=sources or pilot.sources, plan_runner=runner or ok_runner)
    res = read_json(out)
    return code, {x["id"]: x for x in res["items"]}, res, calls


@pytest.fixture
def env_commit(monkeypatch):
    fix_commit(monkeypatch)


def test_preflight_cpu_warns_and_passes(pilot, tmp_path, env_commit, monkeypatch):
    # GPU가 없는 환경을 가정하는 테스트다. GPU가 있는 기계(인스턴스)에서도 같은 결과가 나오도록 CUDA를 없는 것으로 둔다
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    cfg_path = _pf_config(pilot, tmp_path)
    code, items, res, calls = _pf(pilot, tmp_path, cfg_path)
    st = {k: v["status"] for k, v in items.items()}
    assert st == {"environment": "warn", "config": "pass", "runs_dir": "pass", "code_commit": "warn", "data": "pass",
                  "soft_labels": "pass", "cache": "pass", "batch_plans": "pass", "weights": "skip"}
    assert res["format"] == "tone_emotion_v2_preflight_v1"
    assert items["soft_labels"]["values"]["sha256"] == T.sha256_file(pilot.world.soft_labels_path)
    assert code == KP.EXIT_OK and res["exit_code"] == 0
    assert items["environment"]["values"]["n_gpus"] == 0 and "2개 미만" in items["environment"]["detail"]
    assert calls == [(cfg_path, [SEED])]
    assert items["cache"]["values"]["cache_data_sha256"] == read_json(pilot.world.cache_dir / af.META_FILE)["data_sha256"]
    assert items["batch_plans"]["values"]["missing"] == [] and items["batch_plans"]["values"]["extra"] == []
    assert items["runs_dir"]["values"]["free_gb"] > 0
    assert not list((tmp_path / "runs").glob(".preflight_write_test_*"))


@pytest.mark.parametrize("content", [None, b"not the weights"])
def test_preflight_missing_or_wrong_weights_fail_with_path(pilot, tmp_path, env_commit, monkeypatch, content):
    hub = tmp_path / "hub"
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(hub))
    target = hub / "checkpoints" / "resnet18-f37072fd.pth"
    if content is not None:
        target.parent.mkdir(parents=True)
        target.write_bytes(content)
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path, pretrained=True))
    assert code == KP.EXIT_FAIL and items["weights"]["status"] == "fail"
    assert str(target) in items["weights"]["detail"] and "내려받지 않는다" in items["weights"]["detail"]


def test_preflight_weights_pass_when_record_ok(pilot, tmp_path, env_commit, monkeypatch):
    monkeypatch.setattr(T, "pretrained_weights_record", lambda: {"file": "resnet18-f37072fd.pth", "url": "u",
                                                                 "sha256": "f37072fd" + "0" * 56, "prefix": "f37072fd"})
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path, pretrained=True))
    assert items["weights"]["status"] == "pass" and code == KP.EXIT_OK


@pytest.mark.parametrize("case", ["stats_cache_sha", "logmel_bytes"])
def test_preflight_cache_mismatch_fails(pilot, tmp_path, env_commit, case):
    src = pilot.sources
    if case == "stats_cache_sha":
        st = read_json(src.stats_path)
        st["folds"][1]["cache_data_sha256"] = "0" * 64
        p = tmp_path / "norm_stats.json"
        p.write_text(json.dumps(st), encoding="utf-8")
        sources = T.DataSources(**{**vars(src), "stats_path": p})
    else:
        cdir = tmp_path / "cache"
        shutil.copytree(src.cache_dir, cdir)
        data = bytearray((cdir / af.DATA_FILE).read_bytes())
        data[-1] ^= 0xFF
        (cdir / af.DATA_FILE).write_bytes(bytes(data))
        sources = T.DataSources(**{**vars(src), "cache_dir": cdir})
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path), sources=sources)
    assert code == KP.EXIT_FAIL and items["cache"]["status"] == "fail"
    assert "CacheMismatchError" in items["cache"]["detail"]
    assert {k for k, v in items.items() if v["status"] == "fail"} == {"cache"}


@pytest.mark.parametrize("case", ["missing_clip", "bad_sum"])
def test_preflight_soft_labels_fail(pilot, tmp_path, env_commit, case):
    """soft label 파일이 manifest의 clip을 빠뜨리거나 합이 1이 아니면 soft_labels만 fail이다."""
    fields, rows = read_csv(pilot.world.soft_labels_path)
    if case == "missing_clip":
        rows = rows[1:]
    else:
        rows[0][fields[2]] = "0.900000"
    p = tmp_path / "soft_labels.csv"
    write_csv(p, fields, rows)
    sources = T.DataSources(**{**vars(pilot.sources), "soft_labels_path": p})
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path), sources=sources)
    assert code == KP.EXIT_FAIL and {k for k, v in items.items() if v["status"] == "fail"} == {"soft_labels"}
    assert "SoftLabelError" in items["soft_labels"]["detail"]


def test_preflight_dirty_or_unknown_commit_fails(pilot, tmp_path, monkeypatch):
    monkeypatch.setattr(T, "git_commit_info", lambda exclude=(): {
        "commit": "abc", "source": "git", "dirty": True, "status_lines": [" M src/train.py"], "n_status_lines": 1})
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path))
    assert code == KP.EXIT_FAIL and items["code_commit"]["status"] == "fail"
    monkeypatch.setattr(T, "git_commit_info", lambda exclude=(): None)
    monkeypatch.delenv(T.COMMIT_ENV, raising=False)
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path))
    assert code == KP.EXIT_FAIL and items["code_commit"]["status"] == "fail"


def test_preflight_batch_plan_inventory_and_script_failure(pilot, tmp_path, env_commit):
    plans = tmp_path / "plans"
    shutil.copytree(pilot.plans, plans)
    (plans / f"fold1_seed{SEED}.json").unlink()
    (plans / "extra.npy").write_bytes(b"x")
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path, plans=plans))
    v = items["batch_plans"]["values"]
    assert code == KP.EXIT_FAIL and items["batch_plans"]["status"] == "fail"
    assert v["missing"] == [f"fold1_seed{SEED}.json"] and v["extra"] == ["extra.npy"]
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path),
                            runner=lambda c, s: (1, "FAIL fold 0 seed 2026: 다르다\n"))
    assert code == KP.EXIT_FAIL and items["batch_plans"]["status"] == "fail"
    assert items["batch_plans"]["values"]["script_fail_lines"] == 1


def test_preflight_other_seed_plans_allowed(pilot, tmp_path, env_commit):
    """설정 밖 seed의 plan 파일(E3는 v2 plan 폴더에서 seed 2026만 쓴다)은 허용하고 값에 남긴다. 설정 밖 fold는 규칙 밖이다."""
    plans = tmp_path / "plans"
    shutil.copytree(pilot.plans, plans)
    for ext in ("npy", "json"):
        shutil.copyfile(plans / f"fold0_seed{SEED}.{ext}", plans / f"fold0_seed2099.{ext}")
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path, plans=plans))
    v = items["batch_plans"]["values"]
    assert items["batch_plans"]["status"] == "pass" and code == KP.EXIT_OK
    assert v["other_seed_files"] == ["fold0_seed2099.json", "fold0_seed2099.npy"] and v["extra"] == []
    shutil.copyfile(plans / f"fold0_seed{SEED}.npy", plans / f"fold7_seed{SEED}.npy")
    code, items, _, _ = _pf(pilot, tmp_path, _pf_config(pilot, tmp_path, plans=plans))
    assert items["batch_plans"]["status"] == "fail" and items["batch_plans"]["values"]["extra"] == [f"fold7_seed{SEED}.npy"]


def test_preflight_plan_script_command():
    cmd = KP.plan_script_command(Path("configs/v2_p1.yaml"), [2026, 2027])
    assert cmd[1] == str(REPO / "scripts" / "build_batch_plans.py")
    assert cmd[cmd.index("--config") + 1] == str((Path("configs/v2_p1.yaml")).resolve())
    assert cmd[cmd.index("--seeds") + 1:] == ["2026", "2027"] and "--write" not in cmd


# ---------- P2 설정 (input.channel_mode adapter, design.md 3절) ----------
def test_p2_config_train_verify_summarize(pilot, tmp_path, monkeypatch):
    """input.channel_mode만 adapter로 바꾼 설정으로 A와 B를 끝까지 돌린다 (CPU, 3 epoch). 두 실행의 어댑터 초기값이 같고
    run_pair 대조가 비어 있으며, verify_checkpoint.py와 summarize_pilot.py의 same_init이 통과한다. 다른 설정 파일(P1)을 주면
    verify_checkpoint.py가 설정 sha256 불일치로 실패한다."""
    c = copy.deepcopy(pilot.cfg)
    assert c["input"]["channel_mode"] == "replicate"
    c["input"]["channel_mode"] = "adapter"
    cfg2 = tmp_path / "config_p2.yaml"
    cfg2.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    fix_commit(monkeypatch)
    runs = tmp_path / "runs"
    common = ["--fold", "0", "--seed", str(SEED), "--run-group", "pilot_p2", "--config", str(cfg2),
              "--plans-dir", str(pilot.plans), "--runs-dir", str(runs)]
    for m in ("A", "B"):
        assert T.main(["--model", m, "--device", "cpu", *common], sources=pilot.sources) == T.EXIT_OK
    dirs = {m: runs / "pilot_p2" / T.run_name(0, SEED, m) for m in ("A", "B")}
    inits = {m: read_json(d / T.RUN_META)["model"]["init_sha256"] for m, d in dirs.items()}
    assert inits["A"]["adapter"] == inits["B"]["adapter"]
    assert inits["A"]["backbone_classifier"] == inits["B"]["backbone_classifier"]
    p1_init = read_json(pilot.dirs["A"] / T.RUN_META)["model"]["init_sha256"]
    assert p1_init["backbone_classifier"] == inits["A"]["backbone_classifier"] and "adapter" not in p1_init
    assert T.check_pair(dirs["A"], dirs["B"]) == []
    for m, d in dirs.items():
        assert "adapter.weight" in T.load_checkpoint(d / T.CKPT_DIR / T.BEST)["model_state"]
        assert VC.main([str(d), "--config", str(cfg2), "--plans-dir", str(pilot.plans)],
                       sources=pilot.sources) == VC.EXIT_PASS, m
        assert VC.main([str(d), "--config", str(pilot.cfg_path), "--plans-dir", str(pilot.plans),
                        "--out-dir", str(tmp_path / f"v_other_{m}")], sources=pilot.sources) == VC.EXIT_FAIL
    code = SP.main([str(dirs["A"]), str(dirs["B"]), "--config", str(cfg2), "--out-dir", str(tmp_path / "rep")],
                   sources=pilot.sources)
    st = _status(read_json(tmp_path / "rep" / SP.REPORT_JSON))
    assert code == SP.EXIT_NOT_PASSED and {k for k, v in st.items() if v != "pass"} <= {"timing_recorded",
                                                                                         "train_loss_decreases"}
    for k in ("config_current", "same_init", "same_optimizer", "same_batch_plan", "checkpoint_verified"):
        assert st[k] == "pass", (k, st)


# ---------- 공통 ----------
@pytest.mark.parametrize("rel", [f"scripts/{n}.py" for n in SCRIPTS] + ["tests/test_pilot_tools.py"])
def test_python311_syntax(rel):
    src = (REPO / rel).read_text(encoding="utf-8")
    ast.parse(src, filename=rel, feature_version=(3, 11))
    if hasattr(tokenize, "FSTRING_START"):  # 3.12 이상에서만 PEP 701 f-string을 따로 본다 (3.11에서는 ast.parse가 본다)
        assert fstring_311_problems(src) == []
    for parts in (("itertools", ".batched"), ("import ", "batched"), ("typing", ".override"), ("import ", "override"),
                  ("Path", ".walk(")):
        assert "".join(parts) not in src, parts


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_do_not_open_forbidden_inputs(name):
    """스크립트가 test 역할 Dataset, MELD, splits/, outputs/audit/, 원본 WAV 경로를 다루는 코드를 갖지 않는다."""
    src = (REPO / "scripts" / f"{name}.py").read_text(encoding="utf-8")
    for word in ('"test"', "'test'", "MELD", "meld", "splits/", "outputs/audit", "data_root", "wav_of", "load_folds"):
        assert word not in src, word
