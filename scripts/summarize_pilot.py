"""Pilot 한 쌍(A 실행 폴더, B 실행 폴더)의 기록을 읽어 보고서를 만든다 (docs/design.md 10절 단계 3).

기준: docs/design.md 10절 단계 3의 통과 조건 (오류 없음, loss 유한, train loss 감소, 체크포인트 재평가 일치, epoch 시간
측정, A와 B의 val 비교 금지), 5절(학습), 7절(진단 기록).

판정 (pass, fail, not_checked. 기계적으로 판정할 수 있는 항목만)
  pair_check            src.train.check_pair가 빈 목록인가
  config_current        두 실행의 config.yaml 사본이 --config 파일과 같은가
  same_init             초기 backbone과 분류 헤드 sha256이 같고, 어댑터(P2)가 있으면 그 초기값도 같고, projection head
                        초기값은 B에만 있는가
  same_optimizer        optimizer 그룹(backbone, classifier)과 scheduler가 같고 학습률과 weight decay가 설정 값인가.
                        projector 그룹은 B에만 있고 학습률이 optimizer.lr_heads인가
  same_batch_plan       batch plan 식별 정보가 같고 두 step_log의 (epoch, step) 집합, batch clip sha256, SpecAugment
                        마스크 sha256, 학습률 배율이 모두 같은가
  pretrained_as_config  두 실행의 pretrained가 설정의 model.pretrained와 같은가
  loss_recorded         soft CE, hard CE, total이 epoch와 step마다 유한한 값으로 기록됐는가 (B는 SAC도. A의 SAC는 빈 값)
  train_loss_decreases  두 실행 모두 마지막 epoch의 train total 평균(A는 soft CE)이 첫 epoch보다 작은가
  anchor_recorded       B의 유효 anchor 비율과 |P|, |N|이 epoch와 step마다 기록됐는가 (A는 빈 값)
  diagnostics_recorded  B의 train 진단(SAC 포화 anchor 비율, positive와 negative 평균 cosine)이 epoch마다 유한하고 val
                        진단이 epoch마다 기록됐는가 (val 진단 batch를 만들 수 없는 fold면 그 사실을 적는다). A는 빈 값
  sampler_stop          batch plan의 중단 기준. 두 실행의 batch plan 판정(run_meta의 batch_plan.stop_criterion.passed)이
                        통과이고 B의 기록된 모든 step에서 유효 anchor 비율이 1인가
  grad_norm_recorded    gradient norm(전체, backbone, 분류 헤드, B의 projection head)이 epoch마다 유한한가
  timing_recorded       epoch, 학습, val 시간과 peak VRAM(allocated, reserved)이 epoch마다 기록됐는가 (CPU 실행은 VRAM이
                        없으므로 fail)
  records_continuous    기록이 last.pt의 epoch까지 빠짐없이 이어지는가 (src.train.check_records), 세션 이력이 이어지는가,
                        failure.json과 failed 세션이 없는가, A와 B의 마지막 epoch가 같은가
  checkpoint_verified   지금 best.pt에 대한 scripts/verify_checkpoint.py 결과가 통과인가 (없으면 not_checked)
  validation_works      epoch마다 val 기록이 있고 값이 유한하며 val 표본 수가 fold의 val clip 수와 같은가
숫자만 (판정하지 않는다. 기준 문서에 기준값이 없다)
  epoch별 loss 표 (A의 soft CE, B의 soft CE, SAC, total, lambda x SAC / CE, 그리고 SAC 하한 log|P|를 뺀 SAC - log|P|와
  lambda x (SAC - log|P|) / CE. anchor 하나의 SAC 최솟값은 log|P(i)|이고 gradient가 없는 상수라 lambda x SAC / CE는 이
  부분만큼 크게 나온다. step_log에는 anchor별 |P|가 없고 step의 유효 anchor 평균 |P|가 있어 step마다 SAC - log(평균 |P|)를
  계산해 epoch 안에서 평균한다. sac_minus_log_p), B의 epoch별 train 진단(포화 비율, positive와 negative 평균 cosine),
  유효 anchor 비율의 평균과 최솟값, 평균 |P|와 |N|, gradient norm의 평균과 최댓값, epoch 시간과 중앙값, peak VRAM,
  전체 학습 시간 추정 (N_pairs x E x t_epoch,pair, 조건 수만큼. setup과 평가 시간은 넣지 않는다), 세션 이력, smoke 기록.
val 지표는 동작 확인(기록이 있는가, 유한한가, 표본 수)에만 쓴다. val 지표 값과 val 진단 값은 보고서에 넣지 않고 A와 B의
val 지표를 비교하지 않는다. 이 보고서로 lambda, temperature, epoch를 고르지 않는다.

산출물: --out-dir(기본 <A 실행 폴더의 부모>/pilot_reports/fold{f}_seed{s}_<UTC 시각>[_n]/)에 pilot_report.json과
pilot_report.txt. 기존 파일을 덮어쓰지 않는다.
여는 파일: 두 실행 폴더, 설정 파일, manifests/의 manifest와 fold 파일.

종료 코드: 0 판정 항목이 모두 pass, 1 fail이나 not_checked가 있다, 2 실행 폴더나 run_meta.json을 읽지 못했다 (인자 오류 포함).

사용법 (저장소 루트에서)
  python scripts/summarize_pilot.py <runs dir>/pilot_p1/fold0_seed2026_A <runs dir>/pilot_p1/fold0_seed2026_B --config configs/v2_p1.yaml
"""
import argparse
import csv
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import src.train as T  # noqa: E402
from src.audio_features import clip_list_sha256  # noqa: E402
from src.config import DEFAULT_CONFIG, json_bytes, sha256_file  # noqa: E402
from src.dataset import load_fold, load_manifest  # noqa: E402

PASS, FAIL, NOT_CHECKED = "pass", "fail", "not_checked"
STATUS_TEXT = {PASS: "PASS", FAIL: "FAIL", NOT_CHECKED: "미확인"}
GROUPS = ("total", "backbone", "classifier", "projector")
VERIFY_DIR = "verify"  # scripts/verify_checkpoint.py의 기본 결과 위치 (<run dir>/verify/)
REPORT_JSON, REPORT_TXT = "pilot_report.json", "pilot_report.txt"
EXIT_PASS, EXIT_NOT_PASSED, EXIT_INPUT = 0, 1, 2
NOTES = ["val 지표는 동작 확인(기록이 있는가, 유한한가, 표본 수)에만 썼다. val 지표 값은 이 보고서에 넣지 않았고 A와 B의 "
         "val 지표를 비교하지 않았다.",
         "이 보고서는 lambda, temperature, epoch를 고르는 근거가 아니다 (design.md 10절). 학습이 불안정하면 값을 "
         "바꾸지 않고 멈춘 뒤 사용자에게 보고한다.",
         "판정은 기계적으로 확인할 수 있는 항목만 한다. loss 크기, 비율, gradient norm, 시간은 기준값이 없어 숫자만 적는다."]


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/summarize_pilot.py", description="Pilot 한 쌍의 보고서")
    ap.add_argument("run_dir_a", type=Path, help="모델 A 실행 폴더")
    ap.add_argument("run_dir_b", type=Path, help="모델 B 실행 폴더")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="지금 저장소의 설정 파일")
    ap.add_argument("--out-dir", type=Path, default=None)
    # 표시용 숫자. 출처: docs/design.md 5절(seed 3개), 10절(조건 P1, P2 두 개)
    ap.add_argument("--seed-counts", type=int, nargs="+", default=[3], help="전체 실행 추정에 쓸 seed 수 (design.md 5절)")
    ap.add_argument("--n-conditions", type=int, default=2, help="전체 실행 추정에 쓸 입력 조건 수 (P1, P2)")
    return ap


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _f(v):
    """csv 값 -> float. 빈 값은 None."""
    if v is None or v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return float("nan")


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _read_csv(path):
    if not Path(path).is_file():
        return None
    with open(path, encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def _read_jsonl(path):
    if not Path(path).is_file():
        return None
    out = []
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except ValueError:
                out.append(None)
    return out


class Run:
    """실행 폴더 하나의 기록."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir).resolve()
        p = self.dir / T.RUN_META
        if not p.is_file():
            raise FileNotFoundError(f"{p}가 없다")
        self.meta = json.loads(p.read_text(encoding="utf-8"))
        self.model = self.meta.get("model_type")
        self.train_log = _read_csv(self.dir / T.TRAIN_LOG)
        self.step_log = _read_csv(self.dir / T.STEP_LOG)
        self.val_log = _read_jsonl(self.dir / T.VAL_LOG)
        self.sessions = self.meta.get("sessions") or []
        self.last_epoch, self.last_error = None, None
        last = self.dir / T.CKPT_DIR / T.LAST
        if last.is_file():
            try:
                self.last_epoch = T.load_checkpoint(last)["epoch"]
            except Exception as e:  # noqa: BLE001
                self.last_error = f"{type(e).__name__}: {e}"
        else:
            self.last_error = f"{last}가 없다"
        best = self.dir / T.CKPT_DIR / T.BEST
        self.best_sha256 = sha256_file(best) if best.is_file() else None
        self.has_failure = (self.dir / T.FAILURE).exists()

    def col(self, name, rows=None):
        rows = self.train_log if rows is None else rows
        return [_f(r.get(name)) for r in (rows or [])]

    def device_type(self):
        return self.meta.get("identity", {}).get("device_type")


class Report:
    def __init__(self):
        self.judged, self.numbers = [], {}

    def judge(self, key, title, status, detail, values=None):
        self.judged.append({"id": key, "title": title, "status": status, "detail": detail, "values": values})


def _all_finite(vals):
    return bool(vals) and all(_finite(v) for v in vals)


def _all_empty(vals):
    return all(v is None for v in vals)


# ---------- 판정 항목 ----------
def judge_pair(rep, a, b):
    try:
        mism = T.check_pair(a.dir, b.dir)
        rep.judge("pair_check", "A와 B 실행 대조 (src.train.check_pair)", PASS if not mism else FAIL,
                  "어긋난 항목 없음" if not mism else f"어긋난 항목 {len(mism)}개", {"mismatches": mism})
    except Exception as e:  # noqa: BLE001
        rep.judge("pair_check", "A와 B 실행 대조 (src.train.check_pair)", FAIL, f"읽지 못했다 {type(e).__name__}: {e}")


def judge_config(rep, a, b, cfg_path):
    want = sha256_file(cfg_path)
    got = {r.model: sha256_file(r.dir / T.CONFIG_COPY) if (r.dir / T.CONFIG_COPY).is_file() else None for r in (a, b)}
    ok = all(v == want for v in got.values())
    rep.judge("config_current", "두 실행의 config.yaml 사본이 지금 설정 파일과 같다", PASS if ok else FAIL,
              f"설정 파일 {cfg_path}", {"config_sha256": want, "copies": got})


def judge_init(rep, a, b):
    ia, ib = a.meta.get("model", {}).get("init_sha256", {}), b.meta.get("model", {}).get("init_sha256", {})
    same = ia.get("backbone_classifier") is not None and ia.get("backbone_classifier") == ib.get("backbone_classifier")
    adapter = ia.get("adapter") == ib.get("adapter")  # P1은 둘 다 없고 P2는 같은 값이어야 한다
    proj = "projector" in ib and "projector" not in ia
    rep.judge("same_init", "초기 backbone, 분류 헤드, 어댑터(P2)가 같고 projection head 초기값은 B에만 있다",
              PASS if same and adapter and proj else FAIL,
              f"backbone과 분류 헤드 {'같음' if same else '다름'}, 어댑터 {'같음' if adapter else '다름'} "
              f"({'있음' if ia.get('adapter') else '없음'}), projection head {'B에만' if proj else '규칙과 다름'}",
              {"A": ia, "B": ib})


def _groups(run):
    return {g.get("name"): g for g in run.meta.get("optimizer", {}).get("param_groups", [])}


def judge_optimizer(rep, a, b, cfg):
    o = cfg["optimizer"]
    ga, gb = _groups(a), _groups(b)
    problems = []
    if set(ga) != {"backbone", "classifier"}:
        problems.append(f"A의 그룹 {sorted(ga)}")
    if set(gb) != {"backbone", "classifier", "projector"}:
        problems.append(f"B의 그룹 {sorted(gb)}")
    for name in ("backbone", "classifier"):
        if name in ga and name in gb and ga[name] != gb[name]:
            diff = sorted(k for k in set(ga[name]) | set(gb[name]) if ga[name].get(k) != gb[name].get(k))
            problems.append(f"{name} 그룹이 다르다 {diff}")
    # run_meta의 lr은 기록 시점의 (warmup 배율이 곱해진) 값이고 base_lr이 설정의 학습률이다 (src/train.py)
    want_lr = {"backbone": o["lr_backbone"], "classifier": o["lr_heads"], "projector": o["lr_heads"]}
    for m, g in (("A", ga), ("B", gb)):
        for name, gr in g.items():
            if name in want_lr and gr.get("base_lr") != want_lr[name]:
                problems.append(f"{m} {name} base_lr {gr.get('base_lr')} != {want_lr[name]}")
            if gr.get("weight_decay") != o["weight_decay"]:
                problems.append(f"{m} {name} weight_decay {gr.get('weight_decay')} != {o['weight_decay']}")
    if "projector" in gb and "classifier" in gb:
        keys = sorted((set(gb["projector"]) | set(gb["classifier"])) - {"name", "n_params"})
        diff = [k for k in keys if gb["projector"].get(k) != gb["classifier"].get(k)]
        if diff:
            problems.append(f"B의 projector 그룹이 분류 헤드 그룹과 다른 설정 {diff}")
    if a.meta.get("scheduler") != b.meta.get("scheduler"):
        problems.append("scheduler가 다르다")
    values = {m: {n: {k: g.get(k) for k in ("base_lr", "lr", "weight_decay", "betas", "eps", "n_params")}
                  for n, g in gr.items()}
              for m, gr in (("A", ga), ("B", gb))}
    values["scheduler"] = {"A": a.meta.get("scheduler"), "B": b.meta.get("scheduler")}
    rep.judge("same_optimizer", "optimizer 그룹과 scheduler가 같고 학습률과 weight decay가 설정 값이다",
              PASS if not problems else FAIL, "규칙과 같다" if not problems else "; ".join(problems), values)


def _step_hashes(run, column="batch_clips_sha256"):
    return {(r.get("epoch"), r.get("step")): r.get(column) for r in (run.step_log or [])}


def judge_plan(rep, a, b):
    keys = ("plan_data_sha256", "plan_meta_sha256", "batch_plan_seed")
    ia, ib = a.meta.get("identity", {}), b.meta.get("identity", {})
    problems = [k for k in keys if ia.get(k) is None or ia.get(k) != ib.get(k)]
    ha, hb = _step_hashes(a), _step_hashes(b)
    if not ha or set(ha) != set(hb):
        problems.append(f"step_log의 (epoch, step) 집합이 다르다 (A {len(ha)}개, B {len(hb)}개)")
    for column, what in (("batch_clips_sha256", "batch clip sha256"), ("specaug_sha256", "SpecAugment 마스크 sha256"),
                         ("lr_scale", "학습률 배율")):
        ca, cb = _step_hashes(a, column), _step_hashes(b, column)
        if any(not v for v in list(ca.values()) + list(cb.values())):
            problems.append(f"{what}이 빈 step이 있다")
        diff = sorted(k for k in set(ca) & set(cb) if ca[k] != cb[k])
        if diff:
            problems.append(f"{what}이 다른 step {len(diff)}개")
    rep.judge("same_batch_plan", "A와 B가 같은 batch plan, 같은 SpecAugment 마스크, 같은 학습률 배율을 같은 순서로 썼다",
              PASS if not problems else FAIL,
              f"step {len(ha)}개 대조" if not problems else "; ".join(problems),
              {k: ia.get(k) for k in keys})


def judge_pretrained(rep, a, b, cfg):
    want = bool(cfg["model"]["pretrained"])
    got = {r.model: r.meta.get("identity", {}).get("pretrained") for r in (a, b)}
    sha = {r.model: r.meta.get("identity", {}).get("pretrained_weights_sha256") for r in (a, b)}
    ok = all(v is want for v in got.values()) and sha["A"] == sha["B"]
    rep.judge("pretrained_as_config", "사전학습 가중치 사용이 설정(model.pretrained)과 같다", PASS if ok else FAIL,
              f"설정 {want}, 실행 {got}", {"pretrained": got, "weights_sha256": sha})


def judge_losses(rep, a, b):
    problems = []
    if not b.train_log or not b.step_log:
        problems.append("B의 train_log나 step_log가 없다")
    else:
        for c in ("train_ce_mean", "train_hard_ce_mean", "train_sac_mean", "train_total_mean"):
            if not _all_finite(b.col(c)):
                problems.append(f"B train_log {c}")
        for c in ("ce", "hard_ce", "sac", "total"):
            if not _all_finite(b.col(c, b.step_log)):
                problems.append(f"B step_log {c}")
    if not a.train_log or not a.step_log:
        problems.append("A의 train_log나 step_log가 없다")
    else:
        for c in ("train_ce_mean", "train_hard_ce_mean", "train_total_mean"):
            if not _all_finite(a.col(c)):
                problems.append(f"A train_log {c}")
        for c in ("ce", "hard_ce", "total"):
            if not _all_finite(a.col(c, a.step_log)):
                problems.append(f"A step_log {c}")
        if not _all_empty(a.col("train_sac_mean")) or not _all_empty(a.col("sac", a.step_log)):
            problems.append("A에 SAC 값이 있다")
    rep.judge("loss_recorded", "soft CE, hard CE, total(B는 SAC도)이 epoch와 step마다 따로 기록됐다",
              PASS if not problems else FAIL, "모두 유한한 값" if not problems else "빠지거나 유한하지 않은 값: "
              + ", ".join(problems))


def judge_loss_decrease(rep, a, b):
    """design.md 10절 단계 3 "train loss 감소". 마지막 epoch의 train total 평균이 첫 epoch보다 작은가 (A의 total은 soft CE)."""
    problems, values = [], {}
    for r in (a, b):
        v = r.col("train_total_mean")
        values[r.model] = {"first": v[0] if v else None, "last": v[-1] if v else None, "n_epochs": len(v)}
        if len(v) < 2 or not _all_finite(v):
            problems.append(f"{r.model}: epoch가 2개 미만이거나 유한하지 않은 값이 있다")
        elif not v[-1] < v[0]:
            problems.append(f"{r.model}: 마지막 epoch {_fmt(v[-1])}가 첫 epoch {_fmt(v[0])}보다 작지 않다")
    rep.judge("train_loss_decreases", "train loss(epoch 평균 total)가 첫 epoch보다 마지막 epoch에서 작다",
              PASS if not problems else FAIL,
              ", ".join(f"{m} {_fmt(x['first'])} -> {_fmt(x['last'])}" for m, x in values.items()) if not problems
              else "; ".join(problems), values)


DIAG_TL = ("train_sac_saturated_fraction", "train_pos_cos_mean", "train_neg_cos_mean")
VAL_DIAG_TL = ("val_diag_sac_mean", "val_diag_saturated_fraction", "val_diag_pos_cos_mean", "val_diag_neg_cos_mean")


def judge_diagnostics(rep, a, b):
    """design.md 7절 진단 기록. 값의 크기는 판정하지 않고 기록 여부만 본다."""
    problems = []
    for c in DIAG_TL + VAL_DIAG_TL:
        if not _all_empty(a.col(c)):
            problems.append(f"A train_log {c}에 값이 있다")
    for c in DIAG_TL:
        if not _all_finite(b.col(c)):
            problems.append(f"B train_log {c}")
    for c in ("sac_saturated_fraction", "pos_cos_mean", "neg_cos_mean"):
        if not _all_finite(b.col(c, b.step_log)):
            problems.append(f"B step_log {c}")
    vd = b.meta.get("val_diagnostic_batches") or {}
    if vd.get("sha256"):
        for c in VAL_DIAG_TL:
            if not _all_finite(b.col(c)):
                problems.append(f"B train_log {c}")
        detail = f"val 진단 batch {vd.get('n_batches')}개"
    else:
        for c in VAL_DIAG_TL:
            if not _all_empty(b.col(c)):
                problems.append(f"B val 진단 batch가 없는데 {c}에 값이 있다")
        detail = f"val 진단 batch를 만들 수 없는 fold라 val 진단은 비었다 ({vd.get('reason')})"
    rep.judge("diagnostics_recorded", "B의 SAC 진단(포화 비율, positive와 negative 평균 cosine)이 train과 val에서 "
              "epoch마다 기록됐다", PASS if not problems else FAIL,
              f"모두 유한한 값, {detail}" if not problems else "; ".join(problems))


ANCHOR_TL = ("valid_anchor_fraction_mean", "valid_anchor_fraction_min", "mean_positive_count", "mean_negative_count")
ANCHOR_SL = ("valid_anchor_fraction", "mean_positive_count", "mean_negative_count")


def judge_anchors(rep, a, b):
    problems = []
    for c in ANCHOR_TL:
        if not _all_finite(b.col(c)):
            problems.append(f"B train_log {c}")
        if not _all_empty(a.col(c)):
            problems.append(f"A train_log {c}에 값이 있다")
    for c in ANCHOR_SL:
        if not _all_finite(b.col(c, b.step_log)):
            problems.append(f"B step_log {c}")
        if not _all_empty(a.col(c, a.step_log)):
            problems.append(f"A step_log {c}에 값이 있다")
    rep.judge("anchor_recorded", "SAC 유효 anchor 비율과 |P|, |N|이 epoch와 step마다 기록됐다",
              PASS if not problems else FAIL, "모두 유한한 값" if not problems else ", ".join(problems))


def judge_sampler_stop(rep, a, b, cfg):
    """batch plan의 중단 기준. 기준은 plan 전체(plan 파일의 epoch 전부)의 batch에 대한 것이라 plan을 만들 때의 판정
    (run_meta의 batch_plan.stop_criterion)을 보고, 실제 학습에서 본 것은 B의 step마다 유효 anchor 비율이 1인가만
    판정한다. 기록된 step만의 batch 크기 비율은 일부 epoch라 판정하지 않고 숫자로 적는다."""
    s = cfg["sampler"]
    lo, frac = s["stop_min_batch_size"], s["stop_min_fraction"]
    problems, values = [], {}
    for r in (a, b):
        sc = (r.meta.get("batch_plan") or {}).get("stop_criterion") or {}
        if sc.get("passed") is not True:
            problems.append(f"{r.model} batch plan의 중단 기준 판정이 통과가 아니다 ({sc.get('passed')})")
        sizes = r.col("batch_size", r.step_log)
        share = (sum(v >= lo for v in sizes) / len(sizes)) if _all_finite(sizes) else None
        values[r.model] = {"plan_stop_criterion": sc, "recorded_steps": len(sizes),
                           "recorded_share_batch_size_ge_min": share}
    vaf = b.col("valid_anchor_fraction", b.step_log)
    all_valid = _all_finite(vaf) and all(v == 1.0 for v in vaf)
    if not all_valid:
        problems.append("B의 기록에 유효 anchor 비율이 1이 아니거나 빈 step이 있다")
    values["B_recorded_steps_all_anchors_valid"] = all_valid
    rep.judge("sampler_stop", f"sampler 중단 기준 (크기 {lo} 이상 batch {frac} 이상, 모든 anchor 유효)",
              PASS if not problems else FAIL,
              "plan 판정 통과, B의 기록된 step 모두 유효 anchor 비율 1" if not problems else "; ".join(problems), values)


def judge_grad_norms(rep, a, b):
    problems = []
    for r in (a, b):
        groups = GROUPS if r.model == "B" else GROUPS[:3]
        for g in groups:
            for stat in ("mean", "max"):
                if not _all_finite(r.col(f"grad_norm_{g}_{stat}")):
                    problems.append(f"{r.model} grad_norm_{g}_{stat}")
        if r.model == "A" and not _all_empty(r.col("grad_norm_projector_mean")):
            problems.append("A에 projection head gradient norm이 있다")
    rep.judge("grad_norm_recorded", "gradient norm(전체, backbone, 분류 헤드, B의 projection head)이 epoch마다 기록됐다",
              PASS if not problems else FAIL, "모두 유한한 값" if not problems else ", ".join(problems))


def judge_timing(rep, a, b):
    problems = []
    for r in (a, b):
        for c in ("epoch_seconds", "train_seconds", "val_seconds"):
            v = r.col(c)
            if not _all_finite(v) or any(x <= 0 for x in v):
                problems.append(f"{r.model} {c}")
        if r.device_type() != "cuda":
            problems.append(f"{r.model}는 {r.device_type()} 실행이라 peak VRAM이 없다")
        else:
            for c in ("peak_vram_mb", "peak_vram_reserved_mb"):
                if not _all_finite(r.col(c)):
                    problems.append(f"{r.model} {c}")
    rep.judge("timing_recorded", "GPU별 epoch 시간과 peak VRAM(allocated, reserved)이 epoch마다 기록됐다",
              PASS if not problems else FAIL, "모두 기록됨" if not problems else "; ".join(problems))


def _session_rows(run):
    out = []
    for s in run.sessions:
        end = s.get("end") or {}
        out.append({"mode": s.get("mode"), "resume": s.get("resume"), "start_epoch": s.get("start_epoch"),
                    "stop_after_epoch": s.get("stop_after_epoch"), "status": end.get("status"),
                    "last_epoch": end.get("last_epoch"), "started_at": s.get("started_at"),
                    "ended_at": end.get("ended_at"), "commit": (s.get("code") or {}).get("commit"),
                    "commit_change": s.get("commit_change"), "device": (s.get("device") or {}).get("name"),
                    "device_index": (s.get("device") or {}).get("index")})
    return out


def _session_problems(run):
    rows, problems = _session_rows(run), []
    if not rows:
        return ["세션 기록이 없다"]
    if rows[0]["start_epoch"] != 0:
        problems.append(f"첫 세션의 시작 epoch {rows[0]['start_epoch']}")
    for prev, cur in zip(rows, rows[1:]):
        if not cur["resume"]:
            problems.append("두 번째 이후 세션이 resume이 아니다")
        if prev["status"] is not None and cur["start_epoch"] != prev["last_epoch"]:
            problems.append(f"세션이 이어지지 않는다 (끝 {prev['last_epoch']}, 다음 시작 {cur['start_epoch']})")
        if prev["status"] is None and cur["start_epoch"] < prev["start_epoch"]:
            problems.append("끊긴 세션 뒤의 시작 epoch가 앞으로 갔다")
    if any(x["status"] == "failed" for x in rows):
        problems.append("failed 세션이 있다")
    if rows[-1]["status"] is None:
        problems.append("마지막 세션의 끝 기록이 없다 (끊긴 뒤 resume하지 않았다)")
    elif rows[-1]["last_epoch"] != run.last_epoch:
        problems.append(f"마지막 세션의 끝 epoch {rows[-1]['last_epoch']}가 last.pt epoch {run.last_epoch}와 다르다")
    return problems


def judge_continuity(rep, a, b):
    problems = []
    for r in (a, b):
        if r.last_epoch is None:
            problems.append(f"{r.model} last.pt: {r.last_error}")
            continue
        try:
            T.check_records(r.dir, r.last_epoch)
        except T.RunError as e:
            problems.append(f"{r.model} {e}")
        if r.has_failure:
            problems.append(f"{r.model}에 {T.FAILURE}가 있다")
        problems += [f"{r.model} {p}" for p in _session_problems(r)]
    if a.last_epoch != b.last_epoch:
        problems.append(f"마지막 epoch가 다르다 (A {a.last_epoch}, B {b.last_epoch})")
    rep.judge("records_continuous", "기록의 epoch가 빠짐없이 이어지고 세션 이력이 이어진다", PASS if not problems else FAIL,
              f"epoch 1~{a.last_epoch}" if not problems else "; ".join(problems),
              {"last_epoch": {"A": a.last_epoch, "B": b.last_epoch}})


def _verify_results(run):
    """(지금 best.pt에 대한 결과 가운데 마지막, 다른 best.pt에 대한 결과 수)."""
    d = run.dir / VERIFY_DIR
    hits, stale = [], 0
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if obj.get("best_sha256") == run.best_sha256 and run.best_sha256:
            hits.append((obj.get("checked_at") or "", p.name, obj))
        else:
            stale += 1
    return (max(hits, key=lambda t: (t[0], t[1]))[2] if hits else None), stale


def judge_checkpoint(rep, a, b):
    states, values = [], {}
    for r in (a, b):
        res, stale = _verify_results(r)
        if r.best_sha256 is None:
            states.append(FAIL)
            values[r.model] = {"result": None, "note": "best.pt가 없다"}
        elif res is None:
            states.append(NOT_CHECKED)
            values[r.model] = {"result": None, "stale_results": stale}
        else:
            states.append(PASS if res.get("status") == "pass" else FAIL)
            cmp_ = res.get("comparison") or {}
            values[r.model] = {"result": res.get("status"), "checked_at": res.get("checked_at"), "stale_results": stale,
                               "same_device_type": (res.get("device") or {}).get("same_device_type"),
                               "cells_different": {k: (v or {}).get("cells_different") for k, v in cmp_.items()}}
    status = FAIL if FAIL in states else (NOT_CHECKED if NOT_CHECKED in states else PASS)
    detail = ", ".join(f"{m} {v['result'] or '결과 없음'}" for m, v in values.items())
    if status == NOT_CHECKED:
        detail += ". scripts/verify_checkpoint.py를 두 실행 폴더에 돌린 뒤 다시 낸다"
    rep.judge("checkpoint_verified", "best 체크포인트 복구 확인 (scripts/verify_checkpoint.py, 지금 best.pt)", status,
              detail, values)


def judge_validation(rep, a, b, cfg, sources):
    problems, values = [], {}
    src = sources or T.DataSources()
    try:
        man = load_manifest(cfg, src.manifest_path, src.verify_meta)
        fold = load_fold(cfg, a.meta.get("fold_id"), man, src.folds_dir, src.verify_meta)
        val_clips = man.clips_of(fold.val)
        n_val, val_sha = len(val_clips), clip_list_sha256(val_clips)
    except Exception as e:  # noqa: BLE001
        rep.judge("validation_works", "validation이 동작했다", FAIL, f"manifest와 fold를 읽지 못했다 {type(e).__name__}: {e}")
        return
    names = ["val_ce", "val_soft_ce", "val_accuracy", "val_macro_f1", "val_uar"] + [f"val_recall_{c}" for c in
                                                                    cfg["labels"]["class_names"]]
    for r in (a, b):
        tl_epochs = [int(x["epoch"]) for x in r.train_log or []]
        vl = r.val_log or []
        if not tl_epochs:
            problems.append(f"{r.model} train_log가 없다")
        if None in vl or [x.get("epoch") for x in vl if x] != tl_epochs:
            problems.append(f"{r.model} {T.VAL_LOG}의 epoch가 train_log와 다르다")
        for c in names:
            if not _all_finite(r.col(c)):
                problems.append(f"{r.model} train_log {c}에 빈 값이나 유한하지 않은 값")
        counts = [sum(map(sum, x.get("confusion_matrix") or [])) for x in vl if x]
        ns = [x.get("n") for x in vl if x]
        if any(c != n_val for c in counts) or any(n != n_val for n in ns):
            problems.append(f"{r.model} val 표본 수 {sorted(set(counts) | set(ns))}가 fold val clip 수 {n_val}와 다르다")
        if r.meta.get("identity", {}).get("val_clip_list_sha256") != val_sha:
            problems.append(f"{r.model} val clip 목록 sha256이 fold의 val clip과 다르다")
        values[r.model] = {"n_epochs": len(vl), "n_val_per_epoch": sorted(set(counts))}
    values["fold_val_clips"] = n_val
    rep.judge("validation_works", "validation이 epoch마다 동작했고 val 표본 수가 fold의 val clip 수와 같다",
              PASS if not problems else FAIL, f"fold val clip {n_val}개" if not problems else "; ".join(problems),
              values)


# ---------- 숫자만 ----------
def _wmean(vals, weights):
    pairs = [(v, w) for v, w in zip(vals, weights) if _finite(v) and w > 0]
    tot = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / tot if tot else None


def _num_max(vals):
    v = [x for x in vals if _finite(x)]
    return max(v) if v else None


def _num_min(vals):
    v = [x for x in vals if _finite(x)]
    return min(v) if v else None


def _num_mean(vals):
    v = [x for x in vals if _finite(x)]
    return sum(v) / len(v) if v else None


def _median(vals):
    v = [x for x in vals if _finite(x)]
    return statistics.median(v) if v else None


def sac_minus_log_p(run):
    """{epoch: (평균 log|P|, 평균 (SAC - log|P|))}. step_log의 step마다 sac와 mean_positive_count(유효 anchor 평균
    |P|)로 계산해 epoch 안에서 평균한다 (train_log의 SAC 평균과 같은 step 평균). 빈 값이나 유한하지 않은 값, 1보다 작은
    |P|가 있는 epoch는 (None, None)이다.

    anchor 하나의 SAC는 log|P(i)| 이상이다 (분모의 logsumexp는 positive만의 logsumexp 이상이고 그것은 positive logit
    평균 + log|P(i)| 이상이다). anchor별 |P|는 기록되지 않으므로 log(평균 |P|)를 뺀다. batch 안 anchor의 |P|가 모두 같으면
    정확한 하한이고, 다르면 log(평균 |P|) >= 평균 log|P|라 SAC - log|P|가 그 차이만큼 작게 나온다.
    """
    by = {}
    for x in run.step_log or []:
        by.setdefault(int(x["epoch"]), []).append((_f(x.get("sac")), _f(x.get("mean_positive_count"))))
    out = {}
    for e, vals in sorted(by.items()):
        if all(_finite(s) and _finite(p) and p >= 1 for s, p in vals):
            logs = [math.log(p) for _, p in vals]
            out[e] = (sum(logs) / len(logs), sum(s - lp for (s, _), lp in zip(vals, logs)) / len(vals))
        else:
            out[e] = (None, None)
    return out


def numbers(rep, a, b, cfg, args):
    epochs = [int(x["epoch"]) for x in b.train_log or []]
    loss_rows = []
    by_a = {int(x["epoch"]): x for x in a.train_log or []}
    lam = cfg["loss"]["lambda_sac"]
    excess = sac_minus_log_p(b)
    for x in b.train_log or []:
        e = int(x["epoch"])
        ce = _f(x["train_ce_mean"])
        log_p, ex = excess.get(e, (None, None))
        loss_rows.append({"epoch": e, "A_ce": _f(by_a.get(e, {}).get("train_ce_mean")), "B_ce": ce,
                          "B_sac": _f(x["train_sac_mean"]), "B_total": _f(x["train_total_mean"]),
                          "B_lambda_sac_over_ce": _f(x["lambda_sac_over_ce"]), "B_log_p": log_p,
                          "B_sac_minus_log_p": ex,
                          "B_lambda_sac_minus_log_p_over_ce": lam * ex / ce if ex is not None and _finite(ce) and ce > 0
                          else None})
    ratio = [r["B_lambda_sac_over_ce"] for r in loss_rows]
    ratio_ex = [r["B_lambda_sac_minus_log_p_over_ce"] for r in loss_rows]
    rep.numbers["loss"] = {"rows": loss_rows, "lambda_sac": lam,
                           "lambda_sac_over_ce_mean": _num_mean(ratio), "lambda_sac_over_ce_max": _num_max(ratio),
                           "lambda_sac_minus_log_p_over_ce_mean": _num_mean(ratio_ex),
                           "lambda_sac_minus_log_p_over_ce_max": _num_max(ratio_ex),
                           "note": "epoch 평균 loss. 비율은 lambda x mean(SAC) / mean(CE) (src.train이 epoch마다 기록)",
                           "note_log_p": "anchor 하나의 SAC 최솟값은 log|P(i)|이고 gradient가 없는 상수다. B_log_p는 step마다 "
                                         "log(유효 anchor 평균 |P|)의 epoch 평균, B_sac_minus_log_p는 step마다 SAC - "
                                         "log(평균 |P|)의 epoch 평균 (step_log에서 계산. anchor별 |P|가 기록되지 않아 batch 안 "
                                         "|P|가 다르면 그 차이만큼 작게 나온다), 비율은 lambda x mean(SAC - log|P|) / mean(CE)"}
    sl = b.step_log or []
    rep.numbers["sac_anchors"] = {
        "valid_anchor_fraction_mean": _num_mean(b.col("valid_anchor_fraction", sl)),
        "valid_anchor_fraction_min": _num_min(b.col("valid_anchor_fraction", sl)),
        "mean_positive_count": _num_mean(b.col("mean_positive_count", sl)),
        "mean_negative_count": _num_mean(b.col("mean_negative_count", sl)), "n_steps": len(sl),
        "note": "B의 step 기록 전체에서 계산"}
    rep.numbers["diagnostics"] = {
        "rows": [{"epoch": int(x["epoch"]), **{c: _f(x.get(c)) for c in DIAG_TL}} for x in b.train_log or []],
        "note": "B의 train 진단 epoch 평균 (design.md 7절, 기록 전용). val 진단 값은 val_metrics.jsonl과 train_log.csv에 있고 "
                "이 보고서에는 넣지 않는다"}
    grad, timing = {}, {}
    for r in (a, b):
        w = [s or 0 for s in r.col("steps")]
        grad[r.model] = {g: {"mean": _wmean(r.col(f"grad_norm_{g}_mean"), w), "max": _num_max(r.col(f"grad_norm_{g}_max"))}
                         for g in (GROUPS if r.model == "B" else GROUPS[:3])}
        tl = r.train_log or []
        sess = r.sessions[-1] if r.sessions else {}
        timing[r.model] = {
            "device": sess.get("device"), "epochs": [int(x["epoch"]) for x in tl],
            "epoch_seconds": r.col("epoch_seconds"), "train_seconds": r.col("train_seconds"),
            "val_seconds": r.col("val_seconds"),
            "median_epoch_seconds": _median(r.col("epoch_seconds")),
            "median_train_seconds": _median(r.col("train_seconds")),
            "median_val_seconds": _median(r.col("val_seconds")),
            "peak_vram_mb": r.col("peak_vram_mb"), "peak_vram_reserved_mb": r.col("peak_vram_reserved_mb"),
            "peak_vram_mb_max": _num_max(r.col("peak_vram_mb")),
            "peak_vram_reserved_mb_max": _num_max(r.col("peak_vram_reserved_mb"))}
    rep.numbers["grad_norm"] = {**grad, "note": "평균은 step 수로 가중한 epoch 평균의 평균, 최댓값은 epoch 최댓값의 최댓값"}
    rep.numbers["timing"] = timing
    meds = [timing[m]["median_epoch_seconds"] for m in ("A", "B")]
    t_pair = max(meds) if all(_finite(x) for x in meds) else None
    E, n_folds = cfg["training"]["epochs"], cfg["data"]["n_folds"]
    est = []
    for k in args.seed_counts:
        n_pairs = n_folds * k * args.n_conditions
        hours = n_pairs * E * t_pair / 3600 if t_pair is not None else None
        est.append({"n_seeds": k, "n_conditions": args.n_conditions, "n_pairs": n_pairs, "hours": hours})
    devices = {m: (timing[m]["device"] or {}).get("index") for m in ("A", "B")}
    rep.numbers["time_estimate"] = {
        "formula": "T_total ~ N_pairs x E x t_epoch,pair (N_pairs = fold x seed x 조건 수). T_setup과 T_eval은 넣지 않았다",
        "t_epoch_pair_seconds": t_pair, "median_epoch_seconds": {"A": meds[0], "B": meds[1]},
        "E": E, "n_folds": n_folds, "estimates": est,
        "devices": {m: timing[m]["device"] for m in ("A", "B")},
        "same_device": devices["A"] == devices["B"] and a.device_type() == b.device_type(),
        "note": "t_epoch,pair는 A와 B의 epoch 시간 중앙값 가운데 큰 쪽. 식은 A와 B를 서로 다른 GPU에서 함께 돌린다고 "
                "가정한다 (design.md 5절, GPU마다 모델 하나). 이 Pilot은 P1 조건이고 P2의 epoch 시간은 어댑터만큼 다를 수 있다"}
    rep.numbers["epochs_recorded"] = epochs
    rep.numbers["sessions"] = {r.model: _session_rows(r) for r in (a, b)}
    smoke = {}
    for r in (a, b):
        p = r.dir / T.SMOKE_DIR / T.RUN_META
        if p.is_file():
            m = json.loads(p.read_text(encoding="utf-8"))
            smoke[r.model] = {"smoke_steps": m.get("smoke_steps"),
                              "status": ((m.get("sessions") or [{}])[-1].get("end") or {}).get("status")}
    if len(smoke) == 2:
        try:
            smoke["pair_check_mismatches"] = T.check_pair(a.dir / T.SMOKE_DIR, b.dir / T.SMOKE_DIR)
        except Exception as e:  # noqa: BLE001
            smoke["pair_check_error"] = f"{type(e).__name__}: {e}"
    rep.numbers["smoke"] = smoke or None


# ---------- 출력 ----------
def _fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}" if math.isfinite(v) else repr(v)
    return str(v)


def text_report(out):
    L = [f"Pilot 보고서 fold {out['fold_id']}, seed {out['seed']} ({out['created_at']})",
         f"A {out['run_dirs']['A']}", f"B {out['run_dirs']['B']}", ""]
    L += [f"* {n}" for n in out["notes"]] + [""]
    s = out["summary"]
    L.append(f"[판정] {s['n_judged']}개 가운데 PASS {s['n_pass']}, FAIL {s['n_fail']}, 미확인 {s['n_not_checked']}")
    for it in out["judged"]:
        L.append(f"  [{STATUS_TEXT[it['status']]}] {it['title']}: {it['detail']}")
        if it["id"] == "pair_check" and it.get("values") and it["values"].get("mismatches"):
            L += [f"      - {x}" for x in it["values"]["mismatches"]]
    n = out["numbers"]
    L += ["", "[숫자만] 판정하지 않는다. 기준 문서에 기준값이 없다", "", "epoch별 학습 loss (epoch 평균)",
          "  epoch    A CE      B CE      B SAC     B total   lambda x SAC / CE  log|P|  SAC - log|P|  "
          "lambda x (SAC - log|P|) / CE"]
    for r in n["loss"]["rows"]:
        L.append(f"  {r['epoch']:>5}  {_fmt(r['A_ce']):>8}  {_fmt(r['B_ce']):>8}  {_fmt(r['B_sac']):>8}  "
                 f"{_fmt(r['B_total']):>8}  {_fmt(r['B_lambda_sac_over_ce']):>18}  {_fmt(r['B_log_p']):>6}  "
                 f"{_fmt(r['B_sac_minus_log_p']):>12}  {_fmt(r['B_lambda_sac_minus_log_p_over_ce'])}")
    L.append(f"  lambda x SAC / CE 평균 {_fmt(n['loss']['lambda_sac_over_ce_mean'])}, 최댓값 "
             f"{_fmt(n['loss']['lambda_sac_over_ce_max'])} (lambda {n['loss']['lambda_sac']})")
    L.append(f"  lambda x (SAC - log|P|) / CE 평균 {_fmt(n['loss']['lambda_sac_minus_log_p_over_ce_mean'])}, 최댓값 "
             f"{_fmt(n['loss']['lambda_sac_minus_log_p_over_ce_max'])}. log|P|는 SAC의 하한(gradient가 없는 상수)이고 "
             "step의 유효 anchor 평균 |P|로 step마다 뺐다")
    sa = n["sac_anchors"]
    L += ["", "B의 train 진단 (epoch 평균, 기록 전용)", "  epoch  포화 비율  positive cos  negative cos"]
    for r in n["diagnostics"]["rows"]:
        L.append(f"  {r['epoch']:>5}  {_fmt(r['train_sac_saturated_fraction']):>9}  {_fmt(r['train_pos_cos_mean']):>12}  "
                 f"{_fmt(r['train_neg_cos_mean']):>12}")
    L += ["", f"SAC (B, step {sa['n_steps']}개): 유효 anchor 비율 평균 {_fmt(sa['valid_anchor_fraction_mean'])}, "
              f"최솟값 {_fmt(sa['valid_anchor_fraction_min'])}, 평균 |P| {_fmt(sa['mean_positive_count'], 3)}, "
              f"평균 |N| {_fmt(sa['mean_negative_count'], 3)}", "", "gradient norm (평균 / 최댓값)"]
    for m in ("A", "B"):
        g = n["grad_norm"][m]
        L.append(f"  {m}: " + ", ".join(f"{k} {_fmt(v['mean'])} / {_fmt(v['max'])}" for k, v in g.items()))
    L += ["", "시간과 VRAM"]
    for m in ("A", "B"):
        t = n["timing"][m]
        dev = t["device"] or {}
        L.append(f"  {m} ({dev.get('type')} {dev.get('index')} {dev.get('name')}): epoch 중앙값 "
                 f"{_fmt(t['median_epoch_seconds'], 1)}초 (학습 {_fmt(t['median_train_seconds'], 1)}, val "
                 f"{_fmt(t['median_val_seconds'], 1)}), peak VRAM allocated {_fmt(t['peak_vram_mb_max'], 0)} MB, "
                 f"reserved {_fmt(t['peak_vram_reserved_mb_max'], 0)} MB")
        L.append("     epoch별 초: " + ", ".join(f"{e}: {_fmt(s, 1)}" for e, s in zip(t["epochs"], t["epoch_seconds"])))
    te = n["time_estimate"]
    L += ["", f"전체 학습 시간 추정: {te['formula']}",
          f"  t_epoch,pair {_fmt(te['t_epoch_pair_seconds'], 1)}초 (A 중앙값 {_fmt(te['median_epoch_seconds']['A'], 1)}, "
          f"B 중앙값 {_fmt(te['median_epoch_seconds']['B'], 1)} 가운데 큰 쪽), E {te['E']}"]
    for x in te["estimates"]:
        L.append(f"  seed {x['n_seeds']}개, 조건 {x['n_conditions']}개: N_pairs {x['n_pairs']} (fold {te['n_folds']} x seed "
                 f"{x['n_seeds']} x 조건 {x['n_conditions']}) -> {_fmt(x['hours'], 2)}시간")
    L.append(f"  {te['note']}" + (". 이번 Pilot은 A와 B가 같은 장치에서 돌았다" if te["same_device"] else ""))
    L += ["", "세션 이력"]
    for m in ("A", "B"):
        for x in n["sessions"][m]:
            L.append(f"  {m}: {x['mode']}, resume {x['resume']}, epoch {x['start_epoch']} -> {x['last_epoch']}, "
                     f"상태 {x['status']}, 커밋 {x['commit']}" + (f", 커밋 변경 {x['commit_change']}" if x["commit_change"]
                                                              else ""))
    sm = n["smoke"]
    if sm:
        L += ["", "smoke (warm-up step) 기록"]
        for m in ("A", "B"):
            if m in sm:
                L.append(f"  {m}: step {sm[m]['smoke_steps']}, 상태 {sm[m]['status']}")
        if "pair_check_mismatches" in sm:
            L.append(f"  smoke 폴더 대조: 어긋난 항목 {len(sm['pair_check_mismatches'])}개")
    return "\n".join(L) + "\n"


def new_dir(parent, name):
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, 10000):
        p = parent / (name if i == 1 else f"{name}_{i}")
        try:
            p.mkdir()
            return p
        except FileExistsError:
            continue
    raise RuntimeError(f"{parent}에 새 폴더를 만들지 못했다")


def _jsonable(o):
    if isinstance(o, float) and not math.isfinite(o):
        return repr(o)
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def summarize(args, sources=None):
    a, b = Run(args.run_dir_a), Run(args.run_dir_b)
    cfg, _ = T.read_config(args.config)
    rep = Report()
    judge_pair(rep, a, b)
    judge_config(rep, a, b, args.config)
    judge_init(rep, a, b)
    judge_optimizer(rep, a, b, cfg)
    judge_plan(rep, a, b)
    judge_pretrained(rep, a, b, cfg)
    judge_losses(rep, a, b)
    judge_loss_decrease(rep, a, b)
    judge_anchors(rep, a, b)
    judge_diagnostics(rep, a, b)
    judge_sampler_stop(rep, a, b, cfg)
    judge_grad_norms(rep, a, b)
    judge_timing(rep, a, b)
    judge_continuity(rep, a, b)
    judge_checkpoint(rep, a, b)
    judge_validation(rep, a, b, cfg, sources)
    numbers(rep, a, b, cfg, args)
    st = [x["status"] for x in rep.judged]
    summary = {"n_judged": len(st), "n_pass": st.count(PASS), "n_fail": st.count(FAIL),
               "n_not_checked": st.count(NOT_CHECKED), "all_pass": all(x == PASS for x in st)}
    return {"format": "tone_emotion_v2_pilot_report_v1", "created_at": _now(), "fold_id": a.meta.get("fold_id"),
            "seed": a.meta.get("seed"), "run_dirs": {"A": str(a.dir), "B": str(b.dir)}, "config": str(args.config),
            "notes": NOTES, "summary": summary, "judged": rep.judged, "numbers": rep.numbers}


def main(argv=None, *, sources=None):
    """종료 코드를 돌려준다. sources(src.train.DataSources)는 테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    try:
        out = summarize(args, sources)
    except (FileNotFoundError, ValueError, T.RunError) as e:
        print(f"오류: {e}", file=sys.stderr, flush=True)
        return EXIT_INPUT
    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
        if any((out_dir / n).exists() for n in (REPORT_JSON, REPORT_TXT)):
            print(f"오류: {out_dir}에 이미 보고서가 있다. 덮어쓰지 않는다", file=sys.stderr, flush=True)
            return EXIT_INPUT
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = new_dir(Path(out["run_dirs"]["A"]).parent / "pilot_reports",
                          f"fold{out['fold_id']}_seed{out['seed']}_{_stamp()}")
    code = EXIT_PASS if out["summary"]["all_pass"] else EXIT_NOT_PASSED
    out["exit_code"] = code
    text = text_report(out)
    with open(out_dir / REPORT_JSON, "xb") as fp:
        fp.write(json_bytes(_jsonable(out)))
    with open(out_dir / REPORT_TXT, "x", encoding="utf-8") as fp:
        fp.write(text)
    print(text, end="", flush=True)
    print(f"보고서 {out_dir / REPORT_TXT}, {out_dir / REPORT_JSON} (종료 코드 {code})", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
