"""모델 A와 B 한 쌍을 같은 조건으로 실행하고 두 실행 폴더를 대조한다 (docs/design.md 10절 단계 3 Pilot, 단계 4 본 실행).

기준: docs/design.md 5절 (GPU 0에서 A, GPU 1에서 B를 별도 프로세스로). 입력 조건(P1, P2)은 --config로 고른다.
python -m src.train을 두 번 띄운다. 두 명령은 --model과 --device만 다르고 나머지 인자는 똑같다. A와 B에 다른 값을
줄 방법은 없다. 첫 번째 장치에서 A, 두 번째 장치에서 B를 돌린다. 두 장치가 같으면 A가 끝난 뒤 B를 돌린다
(한 GPU에 두 모델을 동시에 올리지 않는다).

시작 전 검사: 설정(src.train.read_config, check_train_config), 인자(src.train.check_args), 두 실행 폴더의 상태
(src.train.check_out_dir. 새 실행이면 기록이 없어야 하고 --resume이면 last.pt가 있어야 한다). 하나라도 어기면 아무
프로세스도 띄우지 않고 종료 코드 2.

로그 <runs dir>/<run group>/pair_logs/fold{f}_seed{s}/<UTC 시각>_<train|resume|smoke>[_n]/
  A.log, B.log        각 프로세스의 stdout과 stderr (합쳐서 한 파일). 화면에는 줄마다 [A], [B]를 붙여 보여 준다
  pair_result.json    명령, 종료 코드, 상태, 실행 폴더, src.train.check_pair 대조 결과
  폴더는 실행마다 새로 만든다 (이미 있으면 _2, _3을 붙인다). 기존 로그를 덮어쓰지 않는다.
실행 폴더 안에는 아무것도 쓰지 않는다 (src.train이 기록이 있는 폴더를 새 실행으로 받지 않으므로).

한쪽이 0이 아닌 코드로 끝나면 다른 쪽을 SIGTERM으로 끝낸다 (기본. --keep-other-on-failure면 끝까지 둔다). 순서대로 돌
때 A가 실패하면 B를 시작하지 않는다. 체크포인트는 src.train이 임시 파일에 쓴 뒤 바꾸므로 중간에 끝내도 깨지지 않는다.
다만 첫 epoch의 last.pt를 쓰기 전에 끝난 실행 폴더는 resume할 수 없다 (pair_result.json의 resumable, src.train 참고).
--timeout-seconds N을 주면 첫 프로세스를 띄운 때부터 N초가 지났을 때 아직 도는 프로세스를 같은 방식(SIGTERM, 그래도 안
끝나면 SIGKILL)으로 끝내고, 순서대로 돌 때 아직 시작하지 않은 B는 시작하지 않는다. 시간 초과는 pair_result.json의
timeout(seconds, timed_out, at)에 남기고 종료 코드 3으로 끝낸다. 주지 않으면 시간 제한이 없다 (--keep-other-on-failure와
상관없이 시간 제한은 두 프로세스 모두에 적용한다).
둘 다 0으로 끝나면 src.train.check_pair로 두 실행 폴더(--smoke-steps면 두 smoke 폴더)를 대조한다.

종료 코드
  0  두 프로세스 모두 0이고 대조에서 어긋난 항목이 없다
  1  두 프로세스 모두 0이지만 대조에서 어긋난 항목이 있거나 실행 기록을 읽지 못했다
  2  시작 전 검사에서 멈췄다 (설정, 인자, 실행 폴더 상태). 프로세스를 띄우지 않았다. argparse 오류도 2다
  3  학습 프로세스 가운데 하나 이상이 0이 아닌 코드로 끝났거나, 끝내졌거나, 시작하지 않았다 (--timeout-seconds 초과 포함)
  130  Ctrl-C로 멈췄다 (두 프로세스를 끝낸다)

사용법 (저장소 루트에서)
  python scripts/run_pair.py --fold 0 --seed 2026 --config configs/v2_p1.yaml --run-group pilot_p1 --smoke-steps 3
  python scripts/run_pair.py --fold 0 --seed 2026 --config configs/v2_p1.yaml --run-group pilot_p1 --record container_image=IMAGE
  python scripts/run_pair.py --fold 0 --seed 2026 --config configs/v2_p1.yaml --run-group pilot_p1 --resume
  --devices cuda:0 cuda:0  처럼 같은 장치를 주면 A, B 순서로 돈다 (GPU가 하나일 때).

모델 A만 (--models A. 추가 실험 E1, docs/design.md 13.1). 학습 프로세스 하나(A)만 --devices의 장치 하나에서 띄운다. 대조할 짝이
없어 src.train.check_pair를 하지 않고, A가 0으로 끝나면 종료 코드 0이다. 로그 폴더와 pair_result.json의 형식은 같고
pair_result.json에 models가 더 들어간다. 기본(--models AB)의 동작은 위와 같다.
  python scripts/run_pair.py --fold 0 --seed 2026 --config configs/e1_p1.yaml --run-group e1_p1 --models A --devices cuda:0
"""
import argparse
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import src.train as T  # noqa: E402
from src.config import DEFAULT_CONFIG, json_bytes  # noqa: E402

MODELS = ("A", "B")
MODEL_SETS = {"AB": MODELS, "A": ("A",)}  # --models. A만은 추가 실험 E1 (docs/design.md 13.1)
LOG_DIR = "pair_logs"
RESULT_FILE = "pair_result.json"
TERMINATE_GRACE_SECONDS = 30  # SIGTERM 뒤 이만큼 기다렸다가 SIGKILL (프로세스 정리용. 학습 값이 아니다)
POLL_SECONDS = 0.2
EXIT_OK, EXIT_PAIR_MISMATCH, EXIT_PRECHECK, EXIT_PROCESS_FAILED, EXIT_INTERRUPTED = 0, 1, 2, 3, 130


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/run_pair.py",
                                 description="모델 A와 B 한 쌍 실행과 대조 (src.train을 두 번 띄운다)")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--run-group", required=True)
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"], metavar="DEV",
                    help="A와 B의 장치 (기본 cuda:0 cuda:1). 같으면 A가 끝난 뒤 B를 돌린다. --models A면 장치 하나")
    ap.add_argument("--models", choices=tuple(MODEL_SETS), default="AB",
                    help="돌릴 모델 (기본 AB: A와 B 한 쌍. A: 모델 A만, 추가 실험 E1)")
    ap.add_argument("--smoke-steps", type=int, default=None)
    ap.add_argument("--stop-after-epoch", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-commit-change", action="store_true")
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--plans-dir", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--record", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--keep-other-on-failure", action="store_true",
                    help="한쪽이 실패해도 다른 쪽을 끝내지 않는다 (순서대로 돌 때는 A가 실패해도 B를 돌린다)")
    ap.add_argument("--timeout-seconds", type=float, default=None,
                    help="첫 프로세스를 띄운 때부터 이 시간(초)이 지나면 두 프로세스를 끝내고 종료 코드 3 (기본: 제한 없음)")
    return ap


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def new_dir(parent, name):
    """parent/name을 새로 만든다. 이미 있으면 name_2, name_3 ... (기존 폴더를 쓰지 않는다)."""
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, 10000):
        p = parent / (name if i == 1 else f"{name}_{i}")
        try:
            p.mkdir()
            return p
        except FileExistsError:
            continue
    raise RuntimeError(f"{parent}에 새 폴더를 만들지 못했다")


def mode_of(args):
    return "smoke" if args.smoke_steps is not None else ("resume" if args.resume else "train")


def common_args(args, runs_dir):
    """A와 B에 똑같이 넘기는 src.train 인자 (--model, --device 말고 전부)."""
    out = ["--fold", str(args.fold), "--seed", str(args.seed), "--run-group", args.run_group]
    if args.smoke_steps is not None:
        out += ["--smoke-steps", str(args.smoke_steps)]
    if args.stop_after_epoch is not None:
        out += ["--stop-after-epoch", str(args.stop_after_epoch)]
    if args.resume:
        out.append("--resume")
    if args.allow_commit_change:
        out.append("--allow-commit-change")
    if args.num_workers is not None:
        out += ["--num-workers", str(args.num_workers)]
    if args.plans_dir is not None:
        out += ["--plans-dir", str(Path(args.plans_dir).resolve())]
    out += ["--runs-dir", str(runs_dir), "--config", str(Path(args.config).resolve())]
    for r in args.record:
        out += ["--record", r]
    return out


def train_argv(args, runs_dir, model, device):
    """src.train에 넘기는 인자 목록. 모델과 장치만 앞에 붙이고 나머지는 common_args 그대로다."""
    return ["--model", model, "--device", device] + common_args(args, runs_dir)


def default_launcher(argv):
    """실제 학습 명령. 테스트는 main(..., launcher=...)로 가짜 명령을 넣는다 (명령행에는 없다)."""
    return [sys.executable, "-m", "src.train", *argv]


def models_of(args):
    """--models가 고른 모델 (기본 A와 B)."""
    return MODEL_SETS[getattr(args, "models", "AB")]


def run_dirs(args, runs_dir):
    """{모델: 대조할 폴더}. --smoke-steps면 smoke 폴더다."""
    out = {}
    for m in models_of(args):
        d = runs_dir / args.run_group / T.run_name(args.fold, args.seed, m)
        out[m] = d / T.SMOKE_DIR if args.smoke_steps is not None else d
    return out


def precheck(args):
    """시작 전 검사. (설정, runs dir). 어기면 T.RunError."""
    cfg, _ = T.read_config(args.config)
    T.check_train_config(cfg)
    T.check_args(SimpleNamespace(fold=args.fold, seed=args.seed, run_group=args.run_group,
                                 stop_after_epoch=args.stop_after_epoch, smoke_steps=args.smoke_steps,
                                 resume=args.resume, allow_commit_change=args.allow_commit_change,
                                 num_workers=args.num_workers), cfg)
    T.parse_records(args.record)
    models = models_of(args)
    if len(args.devices) != len(models):
        raise T.RunError(f"--devices는 모델 {''.join(models)}마다 하나씩 {len(models)}개다 (받은 값 {args.devices})")
    e1_models = (cfg.get("e1") or {}).get("models")
    if e1_models is not None and set(models) - set(e1_models):
        raise T.RunError(f"설정의 e1.models {e1_models} 밖의 모델은 돌리지 않는다 (--models {args.models})")
    if args.timeout_seconds is not None and not (math.isfinite(args.timeout_seconds) and args.timeout_seconds > 0):
        raise T.RunError(f"--timeout-seconds는 0보다 큰 유한한 수다: {args.timeout_seconds}")
    for d in args.devices:
        T.resolve_device(d)  # cpu 또는 cuda:N이고 그 장치가 있는가 (한쪽만 장치 오류로 먼저 끝나지 않게)
    runs_dir = T.resolve_runs_dir(cfg, args.runs_dir)
    for m, d in run_dirs(args, runs_dir).items():
        try:
            T.check_out_dir(d, args.resume, args.smoke_steps is not None)
        except T.RunError as e:
            raise T.RunError(f"모델 {m}: {e}") from e
    return cfg, runs_dir


class Proc:
    """학습 프로세스 하나와 출력 펌프."""

    def __init__(self, name, cmd, log_path, lock):
        self.name, self.cmd, self.log_path, self.lock = name, cmd, log_path, lock
        self.popen, self.thread, self.terminated = None, None, False
        self.started_at = self.ended_at = None
        self.t0 = self.seconds = None

    def start(self):
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.log = open(self.log_path, "xb")
        self.started_at, self.t0 = _now(), time.monotonic()
        self.popen = subprocess.Popen(self.cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT)
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self):
        for raw in iter(self.popen.stdout.readline, b""):
            self.log.write(raw)
            self.log.flush()
            text = raw.decode("utf-8", "replace").rstrip("\r\n")
            with self.lock:
                print(f"[{self.name}] {text}", flush=True)
        self.popen.stdout.close()
        self.popen.wait()
        self.ended_at, self.seconds = _now(), time.monotonic() - self.t0

    def poll(self):
        return None if self.popen is None else self.popen.poll()

    def running(self):
        return self.popen is not None and self.popen.poll() is None

    def terminate(self):
        if not self.running():
            return
        self.terminated = True
        self.popen.terminate()
        try:
            self.popen.wait(timeout=TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            self.popen.kill()
            self.popen.wait()

    def finish(self):
        if self.popen is None:
            return
        self.popen.wait()
        self.thread.join()
        self.log.close()

    def record(self, run_dir):
        if self.popen is None:
            status = "not_started"
        elif self.terminated:
            status = "terminated"
        else:
            status = "exited"
        d = Path(run_dir)
        return {"status": status, "returncode": None if self.popen is None else self.popen.returncode,
                "command": self.cmd, "log": str(self.log_path) if self.popen is not None else None,
                "started_at": self.started_at, "ended_at": self.ended_at, "seconds": self.seconds,
                "run_dir": str(d), "run_dir_exists": d.is_dir(),
                "resumable": (d / T.CKPT_DIR / T.LAST).is_file() and not (d / T.FAILURE).exists()}


def _past(deadline):
    return deadline is not None and time.monotonic() >= deadline


def _stop_on_timeout(procs, timeout_seconds):
    """시간 제한이 지났다. 아직 도는 프로세스를 실패 처리와 같은 방식(Proc.terminate)으로 끝낸다."""
    for p in procs.values():
        if p.running():
            with p.lock:
                print(f"[run_pair] 시간 제한 {timeout_seconds:g}초가 지나 {p.name}를 끝낸다", flush=True)
            p.terminate()


def _wait_concurrent(procs, kill_other, deadline=None, timeout_seconds=None):
    """모두 끝날 때까지 기다린다. 시간 제한이 지나 끝냈으면 True."""
    while any(p.running() for p in procs.values()):
        if _past(deadline):
            _stop_on_timeout(procs, timeout_seconds)
            return True
        failed = [p for p in procs.values() if p.poll() not in (None, 0)]
        if failed and kill_other:
            for p in procs.values():
                if p.running():
                    with p.lock:
                        print(f"[run_pair] {failed[0].name}가 종료 코드 {failed[0].poll()}로 끝나 {p.name}를 끝낸다",
                              flush=True)
                    p.terminate()
        time.sleep(POLL_SECONDS)
    return False


def run_processes(procs, sequential, kill_other, timeout_seconds=None):
    """프로세스를 돌린다. 순서대로면 A가 실패했을 때(kill_other) B를 시작하지 않는다. timeout_seconds가 있으면 첫
    프로세스를 띄운 때부터 그 시간이 지났을 때 도는 프로세스를 끝내고 시작하지 않은 프로세스는 시작하지 않는다.
    시간 제한으로 멈췄으면 True."""
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
    timed_out = False
    if sequential:
        for p in procs.values():
            if kill_other and any(q.popen is not None and q.popen.returncode != 0 for q in procs.values()):
                break
            if _past(deadline):
                timed_out = True
                print(f"[run_pair] 시간 제한 {timeout_seconds:g}초가 지나 {p.name}를 시작하지 않는다", flush=True)
                break
            p.start()
            if deadline is None:
                p.finish()
            elif _wait_concurrent({p.name: p}, kill_other, deadline, timeout_seconds):
                timed_out = True
                break
    else:
        for p in procs.values():
            p.start()
        timed_out = _wait_concurrent(procs, kill_other, deadline, timeout_seconds)
    for p in procs.values():
        p.finish()
    return timed_out


def compare(dirs):
    """check_pair 결과. 읽지 못하면 error."""
    try:
        mism = T.check_pair(dirs["A"], dirs["B"])
        return {"performed": True, "mismatches": mism, "error": None}
    except Exception as e:  # noqa: BLE001  기록이 없거나 깨졌다
        return {"performed": False, "mismatches": None, "error": f"{type(e).__name__}: {e}"}


def main(argv=None, *, launcher=None):
    """종료 코드를 돌려준다. launcher(src.train 인자 목록) -> 명령 목록은 테스트 전용이다 (명령행에는 없다)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    launch = launcher or default_launcher
    try:
        _, runs_dir = precheck(args)
    except T.RunError as e:
        print(f"오류 (프로세스를 띄우지 않았다): {e}", file=sys.stderr, flush=True)
        return EXIT_PRECHECK
    dirs = run_dirs(args, runs_dir)
    models = models_of(args)
    sequential = len(models) == 2 and args.devices[0] == args.devices[1]
    kill_other = not args.keep_other_on_failure
    log_dir = new_dir(runs_dir / args.run_group / LOG_DIR / f"fold{args.fold}_seed{args.seed}",
                      f"{_stamp()}_{mode_of(args)}")
    lock = threading.Lock()
    procs = {m: Proc(m, launch(train_argv(args, runs_dir, m, dev)), log_dir / f"{m}.log", lock)
             for m, dev in zip(models, args.devices)}
    result = {"format": "tone_emotion_pair_result_v1", "started_at": _now(), "argv": argv, "mode": mode_of(args),
              "fold_id": args.fold, "seed": args.seed, "run_group": args.run_group, "runs_dir": str(runs_dir),
              "devices": {m: d for m, d in zip(models, args.devices)}, "sequential": sequential,
              "kill_other_on_failure": kill_other, "common_args": common_args(args, runs_dir),
              "timeout": {"seconds": args.timeout_seconds, "timed_out": False, "at": None}}
    if models != MODELS:
        result["models"] = list(models)
    how = "모델 A만 돈다" if models != MODELS else ("같은 장치라 A, B 순서로 돈다" if sequential else "A와 B를 함께 돌린다")
    print(f"[run_pair] 로그 {log_dir}. {how}", flush=True)
    interrupted = False
    try:
        if run_processes(procs, sequential, kill_other, args.timeout_seconds):
            result["timeout"].update(timed_out=True, at=_now())
    except KeyboardInterrupt:
        interrupted = True
        for p in procs.values():
            p.terminate()
            p.finish()
    result["processes"] = {m: procs[m].record(dirs[m].parent if args.smoke_steps is not None else dirs[m])
                           for m in models}
    codes = {m: procs[m].popen.returncode if procs[m].popen else None for m in models}
    if interrupted:
        exit_code, pair = EXIT_INTERRUPTED, {"performed": False, "mismatches": None, "error": "Ctrl-C로 멈췄다"}
    elif result["timeout"]["timed_out"]:
        exit_code, pair = EXIT_PROCESS_FAILED, {
            "performed": False, "mismatches": None,
            "error": f"시간 제한(--timeout-seconds {args.timeout_seconds:g}초)이 지나 학습 프로세스를 끝냈거나 시작하지 "
                     "않아 대조하지 않았다"}
    elif all(c == 0 for c in codes.values()) and models != MODELS:
        exit_code, pair = EXIT_OK, {"performed": False, "mismatches": None, "error": None,
                                    "note": "모델 A만 돌려 대조할 짝이 없다 (--models A)"}
    elif all(c == 0 for c in codes.values()):
        pair = compare(dirs)
        exit_code = EXIT_OK if pair["performed"] and not pair["mismatches"] else EXIT_PAIR_MISMATCH
    else:
        exit_code, pair = EXIT_PROCESS_FAILED, {"performed": False, "mismatches": None,
                                                "error": "학습 프로세스가 모두 0으로 끝나지 않아 대조하지 않았다"}
    pair["dirs"] = {m: str(d) for m, d in dirs.items()}
    result.update({"pair_check": pair, "ended_at": _now(), "exit_code": exit_code})
    (log_dir / RESULT_FILE).write_bytes(json_bytes(result))

    print("[run_pair] ---- 결과 ----", flush=True)
    if result["timeout"]["timed_out"]:
        print(f"[run_pair] 시간 제한 {args.timeout_seconds:g}초가 지나 멈췄다 ({result['timeout']['at']})", flush=True)
    for m in models:
        r = result["processes"][m]
        note = ""
        if args.smoke_steps is None and r["returncode"] not in (0, None) and r["run_dir_exists"] \
                and not r["resumable"]:
            note = " (실행 폴더에 last.pt가 없거나 failure.json이 있어 resume할 수 없다. 폴더를 확인한다)"
        print(f"[run_pair] {m}: {r['status']}, 종료 코드 {r['returncode']}, 장치 {result['devices'][m]}{note}",
              flush=True)
    if pair.get("note"):
        print(f"[run_pair] 대조하지 않았다: {pair['note']}", flush=True)
    elif pair["performed"]:
        if pair["mismatches"]:
            print(f"[run_pair] 대조: 어긋난 항목 {len(pair['mismatches'])}개", flush=True)
            for x in pair["mismatches"]:
                print(f"[run_pair]   - {x}", flush=True)
        else:
            print("[run_pair] 대조: 어긋난 항목 없음 (src.train.check_pair)", flush=True)
    else:
        print(f"[run_pair] 대조하지 않았다: {pair['error']}", flush=True)
    print(f"[run_pair] 결과 파일 {log_dir / RESULT_FILE}, 종료 코드 {exit_code}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
