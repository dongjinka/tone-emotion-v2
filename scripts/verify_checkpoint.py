"""실행 폴더 하나의 best 체크포인트가 복구되는지 확인한다 (docs/design.md 10절 단계 3 통과 조건 "체크포인트 재평가 일치").

기준: docs/design.md 6절, 10절. val 지표로 아무것도 고르지 않는다. 기록과 다시 계산한 값을 대조만 한다.

하는 일
  1. checkpoints/best.pt와 last.pt를 src.train.load_checkpoint(weights_only)로 읽는다. best.pt에 src.train.BEST_KEYS가,
     last.pt에 resume 필수 항목(RESUME_REQUIRED_KEYS)이 모두 있는지, 둘과 run_meta.json의 식별 정보가 같은지 본다.
  2. 설정: 실행 폴더의 config.yaml 사본이 --config 파일과 바이트 단위로 같고 그 sha256이 체크포인트의 config_sha256과
     같은지, 체크포인트에 든 설정과 class_mapping이 그 파일에서 읽은 것과 같은지 본다.
  3. 지금 저장소의 데이터(manifest, fold, soft label, 캐시, 통계, batch plan)로 src.train.Data를 만든다 (train과 val만. test 역할
     Dataset은 만들지 않는다). src.train.make_identity로 식별 정보를 다시 만들어 체크포인트의 값과 대조한다.
     pretrained, pretrained_weights_sha256, device_type은 확인할 때의 환경에 따르므로 대조하지 않고 기록만 한다.
  4. 모델을 사전학습 가중치 없이 만든 뒤 best.pt의 가중치를 싣고(strict) src.train.evaluate로 val만 다시 평가한다 (FP32).
  5. 다시 계산한 confusion matrix를 best.pt에 든 그 epoch의 값, val_metrics.jsonl의 그 epoch 줄과 대조한다. 둘 다 같으면
     통과다. 다르면 다른 칸 수와 지표 차이를 적고 실패다. 허용 오차를 두지 않는다 (같은 장치 종류와 자료형이면 같아야
     한다. 학습과 다른 장치 종류에서 확인하면 결과에 그 사실을 적는다).
  6. last.pt의 가중치, optimizer, scheduler 상태를 새로 만든 모델과 optimizer, scheduler에 싣는다 (resume과 같은 방식, CPU).
     scheduler의 지난 step 수가 last.pt의 global_step과 같은지 본다.

산출물 <run dir>/verify/verify_<UTC 시각>[_n].json (--out-dir로 위치를 바꾼다). 기존 파일을 덮어쓰지 않는다.
  best.pt의 sha256을 함께 남긴다. scripts/summarize_pilot.py는 지금 best.pt와 sha256이 같은 결과만 쓴다.
여는 파일: 실행 폴더, 설정 파일, manifests/(manifest, fold, soft label, batch plan), 캐시 폴더, stage1 통계 파일.

종료 코드: 0 통과, 1 대조 실패(위 항목 가운데 하나라도 어긋남, 데이터나 모델을 다시 만들지 못함), 2 확인을 시작하지 못함
(실행 폴더, run_meta.json, 체크포인트가 없거나 읽을 수 없음, 인자 오류).

사용법 (저장소 루트에서)
  python scripts/verify_checkpoint.py <runs dir>/pilot_p1/fold0_seed2026_A --config configs/v2_p1.yaml --device cuda:0
  --device를 주지 않으면 run_meta.json의 마지막 세션에서 학습에 쓴 장치를 쓴다.
"""
import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import src.train as T  # noqa: E402
from src.config import DEFAULT_CONFIG, json_bytes, repo_path, set_cpu_threads, sha256_bytes, sha256_file  # noqa: E402
from src.models import build_model  # noqa: E402

# resume용 체크포인트 필수 항목 (src/train.py의 last.pt)
RESUME_REQUIRED_KEYS = ("fold_id", "seed", "model_type", "epoch", "global_step", "model_state", "optimizer_state",
                        "scheduler_state", "best_val_metric", "best_epoch", "batch_plan_seed", "config", "class_mapping",
                        "rng_state")
# 확인할 때의 환경(장치, 사전학습 가중치 파일)에 따라 달라지는 식별 항목. 대조하지 않고 기록만 한다.
ENV_IDENTITY_KEYS = ("pretrained", "pretrained_weights_sha256", "device_type")
METRIC_KEYS = ("accuracy", "macro_f1", "uar")
VERIFY_DIR = "verify"
EXIT_PASS, EXIT_FAIL, EXIT_NOT_STARTED = 0, 1, 2


class NotStarted(RuntimeError):
    """확인을 시작하지 못했다 (종료 코드 2)."""


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/verify_checkpoint.py",
                                 description="best 체크포인트 복구 확인 (val만 다시 평가해 기록과 대조)")
    ap.add_argument("run_dir", type=Path, help="실행 폴더 <runs dir>/<run group>/fold{f}_seed{s}_{A 또는 B}")
    ap.add_argument("--device", default=None, help="cpu 또는 cuda:N (기본: run_meta.json의 마지막 세션 장치)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help="지금 저장소의 설정 파일. 실행 폴더의 config.yaml 사본과 같아야 한다")
    ap.add_argument("--plans-dir", type=Path, default=None, help="batch plan 위치 (기본: 설정의 sampler.batch_plans_dir)")
    ap.add_argument("--num-workers", type=int, default=0, help="val DataLoader worker 수 (결과에 영향 없음)")
    ap.add_argument("--out-dir", type=Path, default=None, help=f"결과 위치 (기본: <run dir>/{VERIFY_DIR})")
    return ap


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_new(out_dir, stem, data):
    """out_dir/stem.json을 새로 만든다. 있으면 stem_2.json ... (덮어쓰지 않는다)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 10000):
        p = out_dir / (f"{stem}.json" if i == 1 else f"{stem}_{i}.json")
        try:
            with open(p, "xb") as fp:
                fp.write(data)
            return p
        except FileExistsError:
            continue
    raise RuntimeError(f"{out_dir}에 새 파일을 만들지 못했다")


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def cm_diff(a, b):
    """두 confusion matrix의 다른 칸 수. 모양이 다르면 None."""
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b) \
            or any(len(x) != len(y) for x, y in zip(a, b)):
        return None
    return sum(int(x != y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def metric_diffs(new, old):
    """다시 계산한 값 - 기록된 값 (accuracy, macro_f1, uar, val_ce, val_soft_ce). 기록이 없으면 None."""
    out = {}
    for k in METRIC_KEYS + ("val_ce", "val_soft_ce"):
        a, b = new.get(k), old.get(k)
        out[k] = (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
    return out


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name, ok, detail=""):
        self.items.append({"name": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""), flush=True)
        return ok

    @property
    def ok(self):
        return all(x["ok"] for x in self.items)


def load_inputs(run_dir):
    """(run_meta, best, last). 없거나 읽을 수 없으면 NotStarted."""
    run_dir = Path(run_dir)
    if not (run_dir / T.RUN_META).is_file():
        raise NotStarted(f"{run_dir / T.RUN_META}가 없다")
    try:
        meta = json.loads((run_dir / T.RUN_META).read_text(encoding="utf-8"))
    except ValueError as e:
        raise NotStarted(f"{T.RUN_META}를 읽을 수 없다: {e}") from e
    cks = {}
    for name in (T.BEST, T.LAST):
        p = run_dir / T.CKPT_DIR / name
        if not p.is_file():
            raise NotStarted(f"{p}가 없다")
        try:
            cks[name] = T.load_checkpoint(p)
        except Exception as e:  # noqa: BLE001  weights_only로 읽지 못하거나 형식이 다르다
            raise NotStarted(f"{p}를 읽을 수 없다 ({type(e).__name__}: {e})") from e
    return meta, cks[T.BEST], cks[T.LAST]


def check_checkpoints(c, meta, best, last):
    """키, 종류, 식별 정보, best와 last의 관계."""
    missing_best = [k for k in T.BEST_KEYS if k not in best]
    c.add("best.pt 항목 (src.train.BEST_KEYS)", not missing_best and best.get("kind") == "best",
          f"없는 항목 {missing_best}, kind {best.get('kind')}")
    missing_last = [k for k in RESUME_REQUIRED_KEYS if k not in last]
    c.add("last.pt resume 필수 항목", not missing_last and last.get("kind") == "last",
          f"없는 항목 {missing_last}, kind {last.get('kind')}")
    ident = meta.get("identity")
    c.add("best.pt, last.pt, run_meta.json의 식별 정보가 같다",
          ident is not None and best.get("identity") == ident and last.get("identity") == ident)
    same = all(best.get(k) == last.get(k) == meta.get(k) for k in ("fold_id", "seed", "model_type"))
    c.add("fold, seed, model_type이 체크포인트와 run_meta.json에서 같다", same)
    c.add("last.pt의 best epoch, best 값이 best.pt와 같다",
          last.get("best_epoch") == best.get("epoch") and last.get("best_val_metric") == best.get("best_val_metric")
          and best.get("best_epoch") == best.get("epoch"),
          f"last best_epoch {last.get('best_epoch')}, best epoch {best.get('epoch')}")
    c.add("best epoch가 last epoch 이하", isinstance(best.get("epoch"), int) and isinstance(last.get("epoch"), int)
          and 1 <= best["epoch"] <= last["epoch"], f"best {best.get('epoch')}, last {last.get('epoch')}")


def check_config(c, run_dir, config_path, meta, best, last):
    """설정 파일과 사본, 체크포인트의 설정. (cfg, cfg 바이트) 또는 None."""
    copy_path = Path(run_dir) / T.CONFIG_COPY
    if not copy_path.is_file():
        c.add("실행 폴더의 config.yaml 사본", False, "없다")
        return None
    copy_bytes, cfg_bytes = copy_path.read_bytes(), Path(config_path).read_bytes()
    c.add("config.yaml 사본이 --config 파일과 같다", copy_bytes == cfg_bytes, f"--config {config_path}")
    c.add("설정 sha256이 체크포인트의 config_sha256과 같다",
          sha256_bytes(cfg_bytes) == meta.get("identity", {}).get("config_sha256"))
    try:
        cfg, _ = T.read_config(config_path)
    except Exception as e:  # noqa: BLE001
        c.add("설정 파일 읽기", False, f"{type(e).__name__}: {e}")
        return None
    c.add("체크포인트에 든 설정이 설정 파일과 같다", best.get("config") == cfg and last.get("config") == cfg)
    c.add("class_mapping이 설정과 같다", best.get("class_mapping") == T.class_mapping(cfg)
          and last.get("class_mapping") == T.class_mapping(cfg))
    return (cfg, cfg_bytes) if copy_bytes == cfg_bytes else None


def check_last_loads(c, cfg, last, steps_per_epoch):
    """last.pt의 상태를 새 모델, optimizer, scheduler에 싣는다 (CPU, resume과 같은 방식). scheduler의 지난 step 수가
    global_step과 같은지도 본다."""
    try:
        model = build_model(last["model_type"], cfg, last["seed"], pretrained=False)
        model.load_state_dict(last["model_state"])
        opt = T.build_optimizer(model, last["model_type"], cfg)
        opt.load_state_dict(last["optimizer_state"])
        sched = T.build_scheduler(opt, cfg, steps_per_epoch)
        sched.load_state_dict(last["scheduler_state"])
        c.add("last.pt의 가중치, optimizer, scheduler 상태를 새로 만든 객체에 싣는다", True)
        c.add("scheduler의 지난 step 수가 last.pt의 global_step과 같다", sched.last_epoch == last.get("global_step"),
              f"scheduler {sched.last_epoch}, global_step {last.get('global_step')}")
    except Exception as e:  # noqa: BLE001
        c.add("last.pt의 가중치, optimizer, scheduler 상태를 새로 만든 객체에 싣는다", False, f"{type(e).__name__}: {e}")


def verify(args, sources=None):
    """확인 결과 dict. 확인을 시작하지 못하면 NotStarted."""
    run_dir = Path(args.run_dir).resolve()
    meta, best, last = load_inputs(run_dir)
    c = Checks()
    out = {"format": "tone_emotion_checkpoint_verify_v1", "run_dir": str(run_dir), "checked_at": _now(),
           "note": "val만 다시 평가해 기록과 대조했다. val 지표로 아무것도 고르지 않는다",
           "best_sha256": sha256_file(run_dir / T.CKPT_DIR / T.BEST),
           "last_sha256": sha256_file(run_dir / T.CKPT_DIR / T.LAST),
           "fold_id": meta.get("fold_id"), "seed": meta.get("seed"), "model_type": meta.get("model_type"),
           "best_epoch": best.get("epoch"), "last_epoch": last.get("epoch"), "checks": c.items}
    check_checkpoints(c, meta, best, last)
    got = check_config(c, run_dir, args.config, meta, best, last)
    if got is None or not c.ok:
        out["status"] = "fail"
        out["stopped"] = "체크포인트나 설정이 맞지 않아 다시 평가하지 않았다"
        return out
    cfg, cfg_bytes = got

    sessions = meta.get("sessions") or [{}]
    dev_name = args.device or sessions[-1].get("args", {}).get("device") or "cpu"
    try:
        device = T.resolve_device(dev_name)
    except T.RunError as e:
        raise NotStarted(f"{e}. --device로 쓸 수 있는 장치를 준다") from e
    rec = meta["identity"]
    out["device"] = {"verify": T.device_info(device), "train_device_type": rec.get("device_type"),
                     "same_device_type": rec.get("device_type") == device.type}
    if device.type != rec.get("device_type"):
        print(f"참고: 학습 장치 종류 {rec.get('device_type')}와 확인 장치 종류 {device.type}가 다르다. "
              "부동소수점 차이로 결과가 다를 수 있다", flush=True)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    set_cpu_threads(cfg["runtime"]["torch_threads"])
    out["determinism"] = T.set_determinism(cfg)
    plans_dir = Path(args.plans_dir) if args.plans_dir is not None else repo_path(cfg["sampler"]["batch_plans_dir"])
    fold, seed, mtype = best["fold_id"], best["seed"], best["model_type"]
    try:
        data = T.Data(cfg, fold, seed, plans_dir, device, args.num_workers, sources)
    except T.RunError as e:
        c.add("지금 저장소의 데이터로 train과 val을 만든다", False, str(e))
        out["status"] = "fail"
        return out
    c.add("지금 저장소의 데이터로 train과 val을 만든다", True, f"val clip {len(data.val_ds)}개")
    check_last_loads(c, cfg, last, data.plan.steps_per_epoch)
    model = build_model(mtype, cfg, seed, pretrained=False)
    ident = T.make_identity(SimpleNamespace(fold=fold, seed=seed, model=mtype), sha256_bytes(cfg_bytes), cfg, data,
                            model, None, device)
    keys = [k for k in T.IDENTITY_KEYS if k not in ENV_IDENTITY_KEYS]
    bad = [k for k in keys if ident.get(k) != rec.get(k)]
    c.add("체크포인트의 식별 정보가 지금 저장소의 데이터와 같다", not bad, f"다른 항목 {bad}" if bad else
          "manifest, fold, train과 val clip 목록, soft label, 캐시, 통계, batch plan, val 진단 batch, 설정")
    out["recorded_environment_identity"] = {k: rec.get(k) for k in ENV_IDENTITY_KEYS}
    try:
        model.load_state_dict(best["model_state"])
    except Exception as e:  # noqa: BLE001
        c.add("best.pt의 가중치를 싣는다 (strict)", False, f"{type(e).__name__}: {e}")
        out["status"] = "fail"
        return out
    c.add("best.pt의 가중치를 싣는다 (strict)", True)
    model.to(device)
    r = T.Run(cfg, SimpleNamespace(model=mtype, seed=seed, fold=fold), device, data, model, None, None)
    val = T.evaluate(r, best["epoch"])
    m = val["metrics"]
    new = {"val_ce": val["val_ce"], "val_soft_ce": val["val_soft_ce"], **{k: m[k] for k in METRIC_KEYS}, "n": m["n"],
           "confusion_matrix": m["confusion_matrix"]}
    n_meta = meta.get("data", {}).get("n_val_clips")
    c.add("다시 평가한 val 표본 수가 val Dataset과 run_meta.json의 값과 같다",
          m["n"] == len(data.val_ds) == n_meta, f"평가 {m['n']}, Dataset {len(data.val_ds)}, run_meta {n_meta}")

    ck_rec = best.get("val_metrics") or {}
    logs = read_jsonl(run_dir / T.VAL_LOG) if (run_dir / T.VAL_LOG).is_file() else []
    hits = [x for x in logs if x.get("epoch") == best["epoch"]]
    log_rec = hits[0] if len(hits) == 1 else {}
    c.add(f"{T.VAL_LOG}에 best epoch 줄이 하나 있고 is_best와 값이 best.pt와 같다",
          len(hits) == 1 and log_rec.get("is_best") is True and log_rec.get("value") == best.get("best_val_metric")
          and ck_rec.get("epoch") == best["epoch"],
          f"줄 {len(hits)}개")
    comp = {}
    for name, old in (("checkpoint", ck_rec), ("val_log", log_rec)):
        d = cm_diff(new["confusion_matrix"], old.get("confusion_matrix"))
        comp[name] = {"confusion_matrix_equal": d == 0, "cells_different": d,
                      "metric_diff_recomputed_minus_recorded": metric_diffs(new, old)}
        c.add(f"confusion matrix가 {'best.pt' if name == 'checkpoint' else T.VAL_LOG}의 기록과 같다", d == 0,
              "모양이 다르거나 기록이 없다" if d is None else f"다른 칸 {d}개")
    out["comparison"] = comp
    out["status"] = "pass" if c.ok else "fail"
    return out


def main(argv=None, *, sources=None):
    """종료 코드를 돌려준다. sources(src.train.DataSources)는 테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    try:
        out = verify(args, sources)
    except NotStarted as e:
        print(f"오류 (확인을 시작하지 못했다): {e}", file=sys.stderr, flush=True)
        if not run_dir.is_dir():
            return EXIT_NOT_STARTED
        out = {"format": "tone_emotion_checkpoint_verify_v1", "run_dir": str(run_dir.resolve()),
               "checked_at": _now(), "status": "error", "error": str(e)}
    code = {"pass": EXIT_PASS, "fail": EXIT_FAIL}.get(out["status"], EXIT_NOT_STARTED)
    out["exit_code"] = code
    out_dir = Path(args.out_dir) if args.out_dir is not None else run_dir / VERIFY_DIR
    path = write_new(out_dir, f"verify_{_stamp()}", json_bytes(_finite(out)))
    print(f"결과 {out['status']} (종료 코드 {code}). 파일 {path}", flush=True)
    return code


def _finite(o):
    """JSON에 쓸 수 있게 유한하지 않은 float를 문자열로 바꾼다."""
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    return o


if __name__ == "__main__":
    sys.exit(main())
