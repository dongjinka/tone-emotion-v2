"""평가 (docs/design.md 10절 단계 5): CREMA-D test OOF 예측, MELD 보조 예측, 지표 계산.

기준: docs/design.md 8절(평가와 판정), 9절(누수 방지). 입력 조건(P1, P2)마다 run group 하나를 따로 평가한다.

규칙
  - test로는 아무것도 고르지 않는다. 체크포인트는 학습 중에 같은 fold의 val Macro-F1로 골라 둔 best.pt만 쓴다.
    best.pt의 epoch가 val_metrics.jsonl에서 val Macro-F1이 처음으로 최대인 epoch와 같은지 확인한다. test나 MELD 점수로
    무엇을 고르는 경로는 없다. 예측 단계는 점수를 계산하거나 출력하지 않는다.
  - 관문 (한 쌍이라도 실패하면 test 평가를 시작하지 않는다). 쌍의 판정과 환경 대조는 다시 구현하지 않고
    scripts/run_final_cv.py의 judge_pair와 environment_check를 그대로 쓴다. 설정의 data.n_folds x training.seeds 쌍
    (조건마다 15쌍, 30개 실행)이 모두 judge_pair에서 complete여야 한다: 실패 기록(실행의 failure.json,
    final_cv_failures/의 기록, 학습 종료 코드 1이나 3의 pair_result.json, 지금 best.pt에 대한 verify fail)이 없고,
    두 실행 모두 마지막 세션이 completed나 nothing_to_do로 training.epochs까지 끝났고 기록이 epoch 1~끝을 덮고,
    config.yaml 사본과 식별 정보의 설정 sha256이 --config 파일과 같고, 지금 best.pt(sha256)에 대한 verify pass가 있고,
    src.train.check_pair가 어긋남이 없다. 그리고 environment_check(그룹의 모든 run_meta)가 통과해야 한다: 30개 실행의
    모든 세션이 한 커밋(unknown과 dirty 없음), 한 패키지 조합, 한 장치 이름(GPU 종류)이고 컨테이너 이미지 기록
    (external.container_image)이 하나이며 설정 sha256과 데이터 식별 정보가 하나이고 계획 밖의 실행 폴더가 없다.
    predict --require-record KEY를 주면 그 external 기록이 모든 세션에 비지 않은 값으로 있어야 한다 (원격 실행 스크립트가
    container_image에 쓴다). final_cv_failures/에 파일이 하나라도 있어도 시작하지 않는다. 하나라도 어긋나면 모델과
    데이터를 열기 전에 멈춘다 (종료 코드 1). 관문을 건너뛰는 인자는 없고 부분 결과를 먼저 보는 경로도 없다.
    평가 장치의 이름은 대조하지 않고 predictions_meta.json의 inference.device에 기록만 한다 (패키지 버전과 같은 취급).
  - 평가 코드의 커밋. predict와 metrics 모두 지금 코드의 커밋(run_final_cv의
    current_environment, 실행 기록 위치는 dirty 검사에서 뺀다)이 학습 기록의 커밋(관문에서 하나임을 확인한 값)과 같고,
    작업 트리가 dirty가 아니고(run_final_cv와 같은 규칙), unknown이 아닐 때만 진행한다. metrics는 predictions_meta.json에
    기록된 예측 때의 커밋과도 같아야 한다. 어긋나면 모델과 데이터를 열기 전에 멈춘다 (종료 코드 1). 우회 인자는 없다.
    패키지 버전은 기록만 한다: 지금 환경의 패키지를 predictions_meta.json과 metrics_meta.json의 eval_environment에 남기고,
    학습 기록(metrics는 예측 때 기록도)과 다르면 멈추지 않고 경고 줄을 출력하고 그 차이를 같은 필드에 남긴다.
  - 예측 전에 모든 실행의 식별 정보를 지금 데이터와 대조한다: 설정 sha256(--config 파일, 실행 폴더의 config.yaml 사본,
    체크포인트), 전처리 설정 해시, manifest sha256, fold 파일 sha256, train과 val clip 목록 sha256, 캐시 데이터 sha256,
    그 fold의 train 정규화 통계(평균, 표준편차, clip 목록 sha256, 캐시 sha256), class_mapping. 하나라도 다르면 아무 예측도
    만들지 않고 멈춘다 (종료 코드 2).
  - 정규화는 모델이 학습한 fold의 train 통계만 쓴다 (CREMA-D test와 MELD 모두). MELD 자체의 통계는 계산하지 않는다.
  - 추론: model.eval(), torch.inference_mode(), autocast 끔, float32. 모델에는 입력 x와 n_real만 넣는다 (Speaker ID 없음).
    예측은 float32 logits의 argmax(같은 값이면 앞 클래스), 확률은 그 logits의 softmax(float64)다.
  - 예측의 모든 행에서 clip의 화자가 그 모델 fold의 test 화자이고 train, val 화자가 아닌지 확인한다 (쓸 때와 읽을 때).
  - 산출물은 덮어쓰지 않는다. 같은 이름의 파일이 하나라도 있으면 아무것도 쓰지 않고 멈춘다 (종료 코드 2).
  - agreement(S1 민감도 분석)는 예측이 끝난 뒤 지표 단계에서만 manifest에서 읽는다.

명령 (저장소 루트에서)
  python -m src.evaluate predict --run-group G --config C --device cuda:0   학습 인스턴스. CREMA-D test OOF와 MELD 예측
  python -m src.evaluate metrics --run-group G --config C                   예측 파일에서 지표, 신뢰구간, paired difference
산출물 <runs dir>/<run group>/<evaluation.dir>/
  predict: oof_predictions.csv, meld_predictions.csv, predictions_meta.json (마지막에 쓴다. 이 파일이 있어야 예측이 끝난 것)
  metrics: metrics_summary.csv, per_speaker_accuracy.csv, confusion_matrices.csv, meld_metrics_by_model.csv,
           failure_cases.csv, metrics_meta.json (마지막에 쓴다)
종료 코드: 0 정상, 1 관문을 통과하지 못해 시작하지 않음 (실행 기록이 덜 끝남, 실패 기록, 환경 불일치, 평가 코드의 커밋), 2 대조 실패,
  기존 산출물, 인자나 입력 오류로 멈춤.
"""
import argparse
import csv
import importlib
import io
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import src.train as T
from src.audio_features import CacheMismatchError, LeakageError, LogMelCache, clip_list_sha256, load_norm_stats
from src.config import DEFAULT_CONFIG, REPO, cache_dir, feature_config_hash, input_kind, json_bytes, repo_path, \
    set_cpu_threads, sha256_bytes, sha256_file
from src.dataset import CremaLogMelDataset, ManifestError, load_folds, load_manifest
from src.eval_stats import (POOLED_METRICS, SPEAKER_STATS, EmptyClusterError, bootstrap_indices, cluster_confusion,
                            cm_metrics, paired, pooled_and_speaker, resample_counts, boot_confusion)
from src.meld import MeldLogMelDataset, check_meld_length, load_meld_list, meld_cache_dir
from src.models import build_model

EVAL_FORMAT = "tone_emotion_eval_v1"
MODELS = ("A", "B")
OOF_FILE, MELD_FILE, PRED_META = "oof_predictions.csv", "meld_predictions.csv", "predictions_meta.json"
PRED_FILES = (OOF_FILE, MELD_FILE, PRED_META)
SUMMARY_FILE, SPEAKER_FILE, CM_FILE, MELD_MODEL_FILE, FAILURE_FILE, METRICS_META = (
    "metrics_summary.csv", "per_speaker_accuracy.csv", "confusion_matrices.csv", "meld_metrics_by_model.csv",
    "failure_cases.csv", "metrics_meta.json")
METRIC_FILES = (SUMMARY_FILE, SPEAKER_FILE, CM_FILE, MELD_MODEL_FILE, FAILURE_FILE, METRICS_META)
MELD_UNITS = ("dialogue_id", "meld_speaker")
EXIT_OK, EXIT_NOT_READY, EXIT_REFUSED = 0, 1, 2
INPUT_ERRORS = (CacheMismatchError, ManifestError, LeakageError, FileNotFoundError, KeyError, ValueError)


class NotReady(RuntimeError):
    """실행 기록이 다 갖춰지지 않았다 (종료 코드 1). 아무 예측도 만들지 않았다."""


class EvalError(RuntimeError):
    """대조 실패, 기존 산출물, 입력 오류 (종료 코드 2). 아무것도 쓰지 않았다."""


@dataclass(frozen=True)
class EvalSources:
    """입력 위치를 바꾼다. 테스트 전용이고 명령행에는 없다. None이면 설정의 고정 경로를 쓴다."""
    manifest_path: Path = None
    folds_dir: Path = None
    cache_dir: Path = None
    stats_path: Path = None
    verify_meta: bool = True
    meld_list: Path = None
    meld_meta: Path = None
    meld_cache_dir: Path = None


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(v) else repr(float(v))
    if isinstance(v, np.integer):
        return str(int(v))
    return str(v)


def _csv_bytes(columns, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for r in rows:
        w.writerow([_fmt(r.get(c)) for c in columns] if isinstance(r, dict) else [_fmt(x) for x in r])
    return buf.getvalue().encode("utf-8")


def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def write_all_new(out_dir, files):
    """files: [(이름, 바이트)] 순서대로 새로 쓴다. 하나라도 이미 있으면 아무것도 쓰지 않고 EvalError."""
    out_dir = Path(out_dir)
    present = [n for n, _ in files if (out_dir / n).exists()]
    if present:
        raise EvalError(f"{out_dir}에 이미 {present}가 있다. 덮어쓰지 않는다")
    out_dir.mkdir(parents=True, exist_ok=True)
    for n, b in files:
        with open(out_dir / n, "xb") as fp:
            fp.write(b)


def _config(path):
    try:
        cfg, raw = T.read_config(path)
    except (OSError, ValueError, KeyError) as e:
        raise EvalError(f"설정 파일 {path}를 읽을 수 없다: {type(e).__name__}: {e}") from e
    return cfg, raw, sha256_bytes(raw)


def expected_runs(cfg):
    """(fold, seed, model) 전부. 순서는 seed, fold, model."""
    return [(f, s, m) for s in cfg["training"]["seeds"] for f in range(cfg["data"]["n_folds"]) for m in MODELS]


# ---------- 실행 기록 관문 ----------
def final_cv_tools():
    """scripts/run_final_cv.py 모듈. 쌍의 판정(judge_pair)과 환경 대조(environment_check)를 다시 구현하지 않고 쓴다."""
    scripts = str(REPO / "scripts")
    if scripts not in sys.path:
        sys.path.append(scripts)
    return importlib.import_module("run_final_cv")


def check_runs_complete(cfg, cfg_bytes, group_dir, required_records=()):
    """관문 (모듈 설명). 모델과 데이터를 열지 않는다 (기록 파일과 best.pt의 sha256만 읽는다). required_records는
    environment_check에 그대로 넘긴다 (모든 세션에 비지 않은 값으로 있어야 하는 external 키).

    돌려주는 값: {"problems": [어긋난 항목] (비었으면 통과), "states": {"fold f seed s": judge_pair 상태},
                  "environment": environment_check의 values (실행 기록의 패키지, 커밋, 설정 sha256 등)}.
    """
    fc = final_cv_tools()
    group_dir = Path(group_dir)
    plan, epochs = fc.build_plan(cfg), cfg["training"]["epochs"]
    problems, states = [], {}
    fdir = group_dir / fc.FAILURE_DIR
    recs = sorted(p.name for p in fdir.iterdir()) if fdir.is_dir() else []
    if recs:
        problems.append(f"{fc.FAILURE_DIR}/에 실패 기록 {len(recs)}개가 있다: {recs[:5]}")
    for f, s in plan:
        j = fc.judge_pair(group_dir, f, s, epochs, cfg_bytes)
        states[f"fold {f} seed {s}"] = j["state"]
        if j["state"] != fc.COMPLETE:
            why = list(j["reasons"][:4]) + [f"모델 {m}: {x}" for m in MODELS
                                            for x in j["runs"][m]["training_problems"][:2]]
            problems.append(f"fold {f} seed {s}: run_final_cv 판정 {j['state']} ({'; '.join(why) or '기록이 없다'})")
    env = fc.environment_check(fc.group_run_metas(group_dir), None, plan, tuple(required_records))
    problems += [f"환경 대조: {p}" for p in env["problems"]]
    return {"problems": problems, "states": states, "environment": env["values"]}


COMMIT_RULE = ("평가는 학습 기록과 같은 커밋에서, 커밋되지 않은 변경이 없는 작업 트리(dirty 아님)에서만 돈다. "
               "패키지 버전은 기록만 한다")


def eval_environment(cfg, cfg_bytes, runs_dir):
    """지금 평가 환경. run_final_cv.current_environment를 그대로 쓴다 (코드 커밋은 src.train.resolve_commit 규칙,
    runs_dir이 저장소 안이면 dirty 검사에서 뺀다). 커밋, 출처, dirty, 바뀐 파일, 패키지 버전."""
    cur = final_cv_tools().current_environment(cfg, cfg_bytes, runs_dir)
    return {k: cur.get(k) for k in ("commit", "commit_source", "dirty", "status_lines", "packages", "platform")}


def commit_problems(current, training_commits, prediction_commit=None, after_predict=False):
    """지금 코드가 학습 기록의 커밋(하나여야 한다)과 같고 unknown이 아니고 작업 트리가 dirty가 아닌지. after_predict이면
    predictions_meta.json의 예측 때 커밋과도 같아야 한다. 어긋난 항목 목록 (비었으면 통과)."""
    out = []
    c = current.get("commit")
    if c in (None, "unknown"):
        out.append("평가 코드: 지금 코드의 커밋을 알 수 없다 (unknown). git 저장소에서 실행한다")
    elif current.get("dirty"):  # run_final_cv의 지금 환경 대조와 같은 규칙 (환경변수 출처는 dirty None이며 막지 않는다)
        out.append("평가 코드: 지금 작업 트리에 커밋되지 않은 변경이 있다 (dirty): "
                   f"{(current.get('status_lines') or [])[:5]}")
    train = list(training_commits or [])
    if len(train) != 1:
        out.append(f"평가 코드: 학습 기록의 코드 커밋이 하나가 아니다 ({train})")
    elif c != train[0]:
        out.append(f"평가 코드: 지금 코드 커밋 {c}가 학습 기록의 커밋 {train[0]}와 다르다")
    if after_predict and c != prediction_commit:
        out.append(f"평가 코드: 지금 코드 커밋 {c}가 예측 때 커밋 {prediction_commit}와 다르다")
    return out


def package_differences(current, recorded):
    """지금 패키지 dict와 기록된 패키지 dict 목록 -> {키: {"current": 값, "recorded": [값]}} (다른 키만).
    E3부터 기록한 키(src.train.LATE_PACKAGE_KEYS)는 기록 가운데 하나라도 그 키가 있을 때만 본다 (v2와 E1 기록과 같은 결과)."""
    out = {}
    for k, v in sorted((current or {}).items()):
        if k in T.LATE_PACKAGE_KEYS and recorded and not any(k in (r or {}) for r in recorded):
            continue
        vals = sorted({json.dumps((r or {}).get(k)) for r in recorded}) if recorded else [json.dumps(None)]
        if vals != [json.dumps(v)]:
            out[k] = {"current": v, "recorded": [json.loads(x) for x in vals]}
    return out


def _warn_packages(diffs):
    """패키지 차이를 눈에 띄게 출력한다 (멈추지 않는다)."""
    lines = [f"{what}: {k} 지금 {d['current']}, 기록 {d['recorded']}" for what, dd in diffs.items() for k, d in dd.items()]
    if lines:
        final_cv_tools().banner("경고: 평가 환경의 패키지 버전이 기록과 다르다. 기록만 하고 멈추지 않는다", lines)


# ---------- 입력 데이터 ----------
class EvalData:
    """평가에 쓰는 고정 입력. manifest, fold 전체, CREMA-D 캐시(데이터 sha256 확인), fold별 train 통계, MELD 목록과 캐시."""

    def __init__(self, cfg, sources=None):
        src = sources or EvalSources()
        try:
            self.manifest = load_manifest(cfg, src.manifest_path, src.verify_meta)
            self.folds = {f.fold_id: f for f in load_folds(cfg, self.manifest, src.folds_dir, src.verify_meta)}
            cdir = Path(src.cache_dir) if src.cache_dir is not None else cache_dir(cfg)
            kind = input_kind(cfg)
            if kind == "waveform":  # E3-W: 파형 캐시 (MELD도), 정규화 통계 없음 (fold마다 None)
                from src.input_waveform import WaveCache
                cache_cls = WaveCache
                self.cache = WaveCache(cdir, cfg, self.manifest.sha256, verify_data=True)
                self.stats_path = self.stats_file_sha256 = None
                self.stats = {f: None for f in self.folds}
            elif kind == "ast_fbank":  # E3-T: AST fbank 캐시 (MELD도, 시험용 캐시 거부), AudioSet 고정 정규화
                from src import input_ast as IA
                cache_cls = IA.open_eval_cache
                self.cache = IA.open_eval_cache(cdir, cfg, self.manifest.sha256)
                self.stats_path = self.stats_file_sha256 = None
                self.stats = IA.fold_norms(cfg, self.folds, self.cache)
            else:
                cache_cls = LogMelCache
                self.cache = LogMelCache(cdir, cfg, self.manifest.sha256, verify_data=True)
                self.stats_path = Path(src.stats_path) if src.stats_path is not None \
                    else repo_path(cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
                self.stats_file_sha256 = sha256_file(self.stats_path)
                self.stats = {f: load_norm_stats(self.stats_path, f) for f in self.folds}
            check_meld_length(cfg)
            self.meld = load_meld_list(cfg, src.meld_list, src.meld_meta)
            mdir = Path(src.meld_cache_dir) if src.meld_cache_dir is not None else meld_cache_dir(cfg)
            self.meld_cache = cache_cls(mdir, cfg, self.meld.sha256, verify_data=True)
        except INPUT_ERRORS as e:
            raise EvalError(f"평가 입력이 규칙과 맞지 않는다. {type(e).__name__}: {e}") from e
        if self.meld_cache.feature_config_sha256 != self.cache.feature_config_sha256:
            raise EvalError("MELD 캐시와 CREMA-D 캐시의 전처리 설정 해시가 다르다")
        self.meld_n_truncated = sum(1 for r in self.meld_cache.rows if r.truncated)


def crema_eval_dataset(cfg, fold, manifest, cache, stats):
    """CREMA-D test 역할 Dataset. input.kind에 따라 log-mel, 파형(E3-W, 통계 없음), AST fbank(E3-T)의 것이다."""
    kind = input_kind(cfg)
    if kind == "waveform":
        from src.input_waveform import CremaWaveDataset
        return CremaWaveDataset(cfg, fold, "test", manifest, cache)
    if kind == "ast_fbank":
        from src.input_ast import CremaAstDataset
        return CremaAstDataset(cfg, fold, "test", manifest, cache, stats)
    return CremaLogMelDataset(cfg, fold, "test", manifest, cache, stats)


def list_eval_dataset(cfg, eval_list, cache, stats, fold_id):
    """MELD 형식 평가 목록(MELD test, RAVDESS)의 Dataset. input.kind에 따라 고른다 (crema_eval_dataset과 같은 규칙)."""
    kind = input_kind(cfg)
    if kind == "waveform":
        from src.input_waveform import MeldWaveDataset
        return MeldWaveDataset(cfg, eval_list, cache)
    if kind == "ast_fbank":
        from src.input_ast import MeldAstDataset
        return MeldAstDataset(cfg, eval_list, cache, stats, fold_id)
    return MeldLogMelDataset(cfg, eval_list, cache, stats, fold_id)


def _first_argmax_epoch(val_rows, metric):
    """val_metrics.jsonl에서 checkpoint_metric 값이 처음으로 최대인 epoch (학습 코드의 best 규칙 value > best)."""
    best_e, best_v = None, -math.inf
    for r in sorted(val_rows, key=lambda r: r["epoch"]):
        if r["value"] > best_v:
            best_e, best_v = r["epoch"], r["value"]
    return best_e, best_v


def verify_run(cfg, cfg_sha, data, run_dir, fold_id, seed, model, best, meta):
    """best.pt와 실행 기록을 지금 데이터와 대조한다. 어긋난 항목 목록 (비었으면 같다)."""
    name = T.run_name(fold_id, seed, model)
    out = []

    def need(cond, what):
        if not cond:
            out.append(f"{name}: {what}")

    missing = [k for k in T.BEST_KEYS if k not in best]
    need(not missing and best.get("kind") == "best", f"best.pt 항목 {missing}, kind {best.get('kind')!r}")
    if missing:
        return out
    need((best["fold_id"], best["seed"], best["model_type"]) == (fold_id, seed, model), "best.pt의 fold, seed, model")
    ident = best["identity"]
    need(ident == meta.get("identity"), "best.pt와 run_meta.json의 식별 정보가 다르다")
    fold, stats = data.folds[fold_id], data.stats[fold_id]
    need(ident["config_sha256"] == cfg_sha, "config_sha256이 --config 파일과 다르다")
    need(sha256_file(Path(run_dir) / T.CONFIG_COPY) == cfg_sha, f"{T.CONFIG_COPY} 사본이 --config 파일과 다르다")
    need(best["config"] == cfg, "체크포인트에 든 설정이 --config 파일과 다르다")
    need(best["class_mapping"] == T.class_mapping(cfg), "class_mapping이 설정과 다르다")
    wave = stats is None  # 파형 입력(E3-W): 캐시는 audio 설정 해시로 열었고 정규화 통계가 없다
    need(ident["feature_config_sha256"] == feature_config_hash(cfg)
         and (wave or feature_config_hash(cfg) == data.cache.feature_config_sha256), "전처리 설정 해시가 다르다")
    need(ident["manifest_sha256"] == data.manifest.sha256, "manifest sha256이 학습 때와 다르다")
    need(ident["fold_file_sha256"] == fold.sha256, "fold 파일 sha256이 학습 때와 다르다")
    need(ident["train_clip_list_sha256"] == clip_list_sha256(data.manifest.clips_of(fold.train)),
         "train clip 목록 sha256이 이 fold의 train과 다르다")
    need(ident["val_clip_list_sha256"] == clip_list_sha256(data.manifest.clips_of(fold.val)),
         "val clip 목록 sha256이 이 fold의 val과 다르다")
    if wave:
        need(ident["cache_data_sha256"] == data.cache.data_sha256, "캐시 데이터 sha256이 다르다")
        need(ident["norm_mean"] is None and ident["norm_std"] is None and ident["norm_stats_clip_list_sha256"] is None,
             "파형 입력인데 학습 기록에 정규화 통계가 있다")
    else:
        need(ident["cache_data_sha256"] == data.cache.data_sha256 == stats.cache_data_sha256, "캐시 데이터 sha256이 다르다")
        need(stats.fold_id == fold_id and stats.complete, f"정규화 통계가 fold {fold_id} train 전체의 것이 아니다")
        need(ident["norm_mean"] == stats.mean and ident["norm_std"] == stats.std
             and ident["norm_stats_clip_list_sha256"] == stats.clip_list_sha256,
             f"정규화 통계(평균, 표준편차, clip 목록)가 학습 때 쓴 fold {fold_id} train 통계와 다르다")
        need(stats.feature_config_sha256 == data.cache.feature_config_sha256
             and stats.manifest_sha256 == data.manifest.sha256, "정규화 통계의 전처리 설정이나 manifest가 다르다")
    metric = cfg["training"]["checkpoint_metric"]
    need(best["checkpoint_metric"] == metric == T.SUPPORTED_CHECKPOINT_METRIC,
         f"checkpoint_metric {best['checkpoint_metric']!r}")
    need(best["epoch"] == best["best_epoch"], "best.pt의 epoch와 best_epoch가 다르다")
    try:
        vrows = [json.loads(x) for x in (Path(run_dir) / T.VAL_LOG).read_text(encoding="utf-8").splitlines() if x.strip()]
        epochs = sorted(r["epoch"] for r in vrows)
        need(epochs == list(range(1, cfg["training"]["epochs"] + 1)), f"{T.VAL_LOG}의 epoch가 1~epochs가 아니다")
        e, v = _first_argmax_epoch(vrows, metric)
        need(e == best["epoch"] and v == best["best_val_metric"],
             f"best.pt(epoch {best['epoch']})가 {T.VAL_LOG}에서 val Macro-F1이 처음 최대인 epoch {e}가 아니다")
    except (OSError, ValueError, KeyError, TypeError) as ex:
        out.append(f"{name}: {T.VAL_LOG}를 읽을 수 없다 ({type(ex).__name__}: {ex})")
    return out


# ---------- 추론 ----------
def infer(model, dataset, device, batch_size, num_workers=0):
    """dataset 전체를 순서대로 예측한다. (float32 logits numpy [N, C], clip_id 목록).

    모델에는 batch["x"]와 batch["n_real"]만 넣는다 (Speaker ID를 넣지 않는다). autocast를 끄고 float32로 계산한다.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    model.eval()
    logits_all, ids = [], []
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for batch in loader:
            x = batch["x"].to(device=device, dtype=torch.float32, non_blocking=True)
            n_real = batch["n_real"].to(device=device, non_blocking=True)
            logits = model.classify(model.forward_features(x, n_real))
            if logits.dtype != torch.float32:
                raise EvalError(f"logits dtype {logits.dtype} (float32여야 한다)")
            logits_all.append(logits.cpu())
            ids.extend(batch["clip_id"])
    return torch.cat(logits_all).numpy(), ids


def check_test_rows(clip_ids, fold, manifest):
    """예측한 clip의 화자가 모두 fold의 test 화자이고 train, val 화자가 아닌지. 어기면 LeakageError."""
    bad = []
    for c in clip_ids:
        spk = manifest.speaker_of(c)
        if spk not in fold.test or spk in fold.train or spk in fold.val:
            bad.append((c, spk, fold.role_of(spk)))
    if bad:
        raise LeakageError(f"fold {fold.fold_id}: test 화자가 아닌 clip {len(bad)}개를 예측했다 (예: {bad[:3]})")


def softmax64(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _load_model(cfg, model, seed, state, device):
    net = build_model(model, cfg, seed, pretrained=False)
    net.load_state_dict(state)  # strict
    net = net.to(device=device, dtype=torch.float32)
    if any(p.dtype != torch.float32 for p in net.parameters()):
        raise EvalError("모델 가중치가 float32가 아니다")
    return net


def predict(cfg_path, group_dir, device_name, num_workers=None, sources=None, required_records=()):
    """관문, 대조, 예측, 쓰기. 산출물 경로 dict. required_records는 관문(check_runs_complete)에 넘긴다."""
    cfg, cfg_bytes, cfg_sha = _config(cfg_path)
    group_dir = Path(group_dir)
    out_dir = group_dir / cfg["evaluation"]["dir"]
    present = [n for n in PRED_FILES if (out_dir / n).exists()]
    if present:
        raise EvalError(f"{out_dir}에 이미 {present}가 있다. 덮어쓰지 않는다")
    try:
        device = T.resolve_device(device_name)
    except T.RunError as e:
        raise EvalError(str(e)) from e
    gate = check_runs_complete(cfg, cfg_bytes, group_dir, required_records)
    cur = eval_environment(cfg, cfg_bytes, group_dir.parent)
    train_commits = gate["environment"].get("code_commit")
    problems = gate["problems"] + commit_problems(cur, train_commits)
    if problems:
        raise NotReady(f"관문: {len(expected_runs(cfg))}개 실행의 쌍이 모두 complete이고 실패 기록이 없고 환경이 하나이고 "
                       f"평가 코드가 학습과 같은 커밋이어야 한다. 어긋난 항목 {len(problems)}건. 아무 예측도 만들지 않았다:\n  "
                       + "\n  ".join(problems))
    train_packages = gate["environment"].get("packages") or []
    pk_diff = {"training": package_differences(cur["packages"], train_packages)}
    _warn_packages(pk_diff)
    set_cpu_threads(cfg["runtime"]["torch_threads"])
    det = T.set_determinism(cfg)
    data = EvalData(cfg, sources)
    runs, problems = [], []
    for f, s, m in expected_runs(cfg):  # 1단계: 대조만 한다 (예측하지 않는다)
        d = group_dir / T.run_name(f, s, m)
        meta = json.loads((d / T.RUN_META).read_text(encoding="utf-8"))
        try:
            best = T.load_checkpoint(d / T.CKPT_DIR / T.BEST)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{d.name}: best.pt를 읽을 수 없다 ({type(e).__name__}: {e})")
            continue
        problems += verify_run(cfg, cfg_sha, data, d, f, s, m, best, meta)
        runs.append({"name": d.name, "fold": f, "seed": s, "model": m, "best_sha256": sha256_file(d / T.CKPT_DIR / T.BEST),
                     "best_epoch": best.get("epoch"), "best_val_macro_f1": best.get("best_val_metric"),
                     "code_commits": [x.get("code", {}).get("commit") for x in meta.get("sessions", [])],
                     "identity": best.get("identity")})
        del best
    if problems:
        raise EvalError(f"식별 정보 대조에서 {len(problems)}건이 어긋났다. 아무 예측도 만들지 않았다:\n  "
                        + "\n  ".join(problems))
    bs = cfg["runtime"]["eval_batch_size"]
    nw = cfg["runtime"]["num_workers"] if num_workers is None else num_workers
    names = list(cfg["labels"]["class_names"])
    oof, meld = {}, {}
    for r in runs:  # 2단계: 예측
        f, s, m = r["fold"], r["seed"], r["model"]
        d = group_dir / r["name"]
        if sha256_file(d / T.CKPT_DIR / T.BEST) != r["best_sha256"]:
            raise EvalError(f"{r['name']}: 대조 뒤 best.pt가 바뀌었다")
        best = T.load_checkpoint(d / T.CKPT_DIR / T.BEST)
        net = _load_model(cfg, m, s, best["model_state"], device)
        del best
        fold, stats = data.folds[f], data.stats[f]
        try:
            test_ds = crema_eval_dataset(cfg, fold, data.manifest, data.cache, stats)
            meld_ds = list_eval_dataset(cfg, data.meld, data.meld_cache, stats, f)
        except INPUT_ERRORS as e:
            raise EvalError(f"{r['name']}: Dataset을 만들 수 없다 ({type(e).__name__}: {e})") from e
        logits, ids = infer(net, test_ds, device, bs, nw)
        check_test_rows(ids, fold, data.manifest)
        if ids != list(test_ds.clip_ids):
            raise EvalError(f"{r['name']}: 예측 순서가 Dataset과 다르다")
        oof[(s, m, f)] = (ids, logits)
        mlogits, mids = infer(net, meld_ds, device, bs, nw)
        if mids != list(data.meld.clip_ids):
            raise EvalError(f"{r['name']}: MELD 예측 순서가 평가 목록과 다르다")
        meld[(s, m, f)] = (mids, mlogits)
        r.update(n_test=len(ids), n_meld=len(mids))
        print(f"[{r['name']}] test {len(ids)}개, MELD {len(mids)}개 예측", flush=True)
        del net
    prob_cols = [f"prob_{c}" for c in names]
    oof_rows, meld_rows = [], []
    for key in sorted(oof):
        s, m, f = key
        ids, logits = oof[key]
        pr, pred = softmax64(logits), logits.argmax(1)
        for i, c in enumerate(ids):
            oof_rows.append([c, data.manifest.speaker_of(c), data.manifest.label_of(c), f, s, m, int(pred[i]),
                             *pr[i].tolist()])
        mids, mlogits = meld[key]
        mpr, mpred = softmax64(mlogits), mlogits.argmax(1)
        for i, c in enumerate(mids):
            meld_rows.append([c, data.meld.label[i], f, s, m, int(mpred[i]), *mpr[i].tolist()])
    oof_bytes = _csv_bytes(["clip_id", "speaker_id", "label_id", "fold", "seed", "model", "pred_label_id", *prob_cols],
                           oof_rows)
    meld_bytes = _csv_bytes(["clip_id", "label_id", "fold", "seed", "model", "pred_label_id", *prob_cols], meld_rows)
    meta = {
        "format": EVAL_FORMAT,
        "note": "src/evaluate.py predict가 쓴다. 예측 단계는 점수를 계산하지 않는다. 이 파일은 마지막에 쓴다",
        "created_at": _now(), "run_group": group_dir.name,
        "config": {"file": str(cfg_path), "sha256": cfg_sha},
        "class_names": names,
        "runs_gate": {"expected_runs": len(expected_runs(cfg)), "n_folds": cfg["data"]["n_folds"],
                      "seeds": list(cfg["training"]["seeds"]), "epochs": cfg["training"]["epochs"],
                      "rule": "scripts/run_final_cv.py judge_pair가 모든 쌍에서 complete, environment_check(실행 기록) "
                              "통과, final_cv_failures/ 비어 있음",
                      "pair_states": gate["states"], "environment": gate["environment"],
                      "required_records": list(required_records)},
        "data": {"manifest_sha256": data.manifest.sha256,
                 "fold_file_sha256": {str(k): v.sha256 for k, v in sorted(data.folds.items())},
                 "cache_data_sha256": data.cache.data_sha256, "feature_config_sha256": data.cache.feature_config_sha256,
                 "norm_stats_file_sha256": data.stats_file_sha256,
                 "meld_list_sha256": data.meld.sha256, "meld_cache_data_sha256": data.meld_cache.data_sha256,
                 "meld_n": len(data.meld), "meld_max_seconds": cfg["evaluation"]["meld_max_seconds"],
                 "meld_n_truncated": data.meld_n_truncated},
        "inference": {"dtype": "float32", "autocast": False, "model_input": "x, n_real (Speaker ID 없음)",
                      "prediction": "float32 logits argmax (같은 값이면 앞 클래스)", "probability": "softmax float64",
                      "normalization": "모델이 학습한 fold의 train 통계" if data.stats_file_sha256 is not None
                      else "없음 (파형 입력, design.md 14.3절)", "batch_size": bs, "num_workers": nw,
                      "device": T.device_info(device), "determinism": det},
        "eval_environment": {**{k: cur[k] for k in ("commit", "commit_source", "dirty", "packages", "platform")},
                             "rule": COMMIT_RULE, "training_code_commit": train_commits[0],
                             "training_packages": train_packages,
                             "packages_same_as_training": not pk_diff["training"],
                             "package_differences": pk_diff},
        "runs": runs,
        "rows": {"oof": len(oof_rows), "meld": len(meld_rows)},
        "outputs_sha256": {OOF_FILE: sha256_bytes(oof_bytes), MELD_FILE: sha256_bytes(meld_bytes)},
    }
    write_all_new(out_dir, [(OOF_FILE, oof_bytes), (MELD_FILE, meld_bytes), (PRED_META, json_bytes(meta))])
    print(f"썼다: {out_dir} (OOF {len(oof_rows)}행, MELD {len(meld_rows)}행)", flush=True)
    return {n: out_dir / n for n in PRED_FILES}


# ---------- 지표 ----------
def _rows_for(dataset, metric, pr, seeds, n_res, primary_key=None, extra=None):
    """paired()의 결과 -> metrics_summary 행. seed별, 평균(신뢰구간), 표준편차."""
    out = []
    for model, d in (("A", pr["A"]), ("B", pr["B"]), ("B_minus_A", pr["B_minus_A"])):
        for s, v in zip(seeds, d["by_seed"]):
            out.append({"dataset": dataset, "metric": metric, "model": model, "seed": s, "value": float(v)})
        has_ci = d["ci_low"] is not None
        out.append({"dataset": dataset, "metric": metric, "model": model, "seed": "mean", "value": d["mean"],
                    "ci_low": d["ci_low"], "ci_high": d["ci_high"],
                    "ci_low_gt_0": d.get("ci_low_gt_0") if model == "B_minus_A" else None,
                    "n_resamples": n_res if has_ci else None,
                    "primary": primary_key == (dataset, metric, model, "mean")})
        out.append({"dataset": dataset, "metric": metric, "model": model, "seed": "std_ddof1", "value": d["std_ddof1"]})
        for k, v in (extra or {}).get(model, {}).items():
            out.append({"dataset": dataset, "metric": metric, "model": model, "seed": k, "value": v})
    for r in out:
        r.setdefault("primary", False)
    return out


SUMMARY_COLUMNS = ("dataset", "metric", "model", "seed", "value", "ci_low", "ci_high", "ci_low_gt_0", "n_resamples",
                   "primary")


def load_predictions(cfg, cfg_sha, group_dir, sources=None):
    """예측 파일과 그 meta를 읽고 지금 입력과 대조한다. (meta, oof 행, meld 행, manifest, folds, meld 목록, agreement).
    meta에는 predictions_meta.json 파일의 sha256(_file_sha256)을 더해 돌려준다."""
    src = sources or EvalSources()
    out_dir = Path(group_dir) / cfg["evaluation"]["dir"]
    if not (out_dir / PRED_META).is_file():
        raise EvalError(f"{out_dir / PRED_META}가 없다. predict가 끝나지 않았다")
    pm = json.loads((out_dir / PRED_META).read_text(encoding="utf-8"))
    pm["_file_sha256"] = sha256_file(out_dir / PRED_META)
    for n in (OOF_FILE, MELD_FILE):
        if not (out_dir / n).is_file() or sha256_file(out_dir / n) != pm["outputs_sha256"].get(n):
            raise EvalError(f"{n}가 없거나 sha256이 {PRED_META}의 값과 다르다")
    if pm["config"]["sha256"] != cfg_sha:
        raise EvalError("--config 파일이 예측 때 설정과 다르다")
    try:
        manifest = load_manifest(cfg, src.manifest_path, src.verify_meta)
        folds = {f.fold_id: f for f in load_folds(cfg, manifest, src.folds_dir, src.verify_meta)}
        meld = load_meld_list(cfg, src.meld_list, src.meld_meta)
    except INPUT_ERRORS as e:
        raise EvalError(f"평가 입력이 규칙과 맞지 않는다. {type(e).__name__}: {e}") from e
    if manifest.sha256 != pm["data"]["manifest_sha256"] or meld.sha256 != pm["data"]["meld_list_sha256"] \
            or {str(k): v.sha256 for k, v in folds.items()} != pm["data"]["fold_file_sha256"]:
        raise EvalError("manifest, fold 파일, MELD 목록 가운데 예측 때와 다른 것이 있다")
    agreement = read_agreement(manifest)  # 평가가 끝난 뒤 지표 단계에서만 읽는다
    return pm, _read_csv(out_dir / OOF_FILE), _read_csv(out_dir / MELD_FILE), manifest, folds, meld, agreement


def read_agreement(manifest):
    """manifest의 agreement {clip_id: float}. 지표 단계(load_predictions)만 부른다 (학습, 예측, 선택 코드는 읽지 않는다)."""
    df = pd.read_csv(manifest.path, usecols=["clip_id", "agreement"], dtype={"clip_id": str})
    return dict(zip(df.clip_id, df.agreement.astype(float)))


def s1_mask(clips, agreement, cfg):
    """S1 민감도 분석 표본: agreement >= evaluation.s1_min_agreement (경계값 포함). [len(clips)] bool."""
    t = cfg["evaluation"]["s1_min_agreement"]
    return np.array([agreement[c] >= t for c in clips], dtype=bool)


def _check_oof(rows, manifest, folds, seeds, n_classes):
    """(seed, model)마다 manifest clip 전체가 한 번씩, 행의 화자가 그 fold의 test 화자, 정답이 manifest와 같은지.
    돌려주는 값: {(seed, model): {clip_id: (pred, probs)}}."""
    out = {(s, m): {} for s in seeds for m in MODELS}
    for r in rows:
        key = (int(r["seed"]), r["model"])
        if key not in out:
            raise EvalError(f"설정에 없는 seed나 모델의 행이 있다: {key}")
        c, f = r["clip_id"], int(r["fold"])
        if f not in folds:
            raise EvalError(f"{c}: fold {f}가 없다")
        check_test_rows([c], folds[f], manifest)
        if r["speaker_id"] != manifest.speaker_of(c) or int(r["label_id"]) != manifest.label_of(c):
            raise EvalError(f"{c}: 화자나 정답이 manifest와 다르다")
        if c in out[key]:
            raise EvalError(f"{c}: seed {key[0]} 모델 {key[1]}에서 두 번 예측했다")
        p = int(r["pred_label_id"])
        if not 0 <= p < n_classes:
            raise EvalError(f"{c}: 예측 {p}가 0~{n_classes - 1} 밖이다")
        out[key][c] = (p, [float(r[k]) for k in r if k.startswith("prob_")])
    for key, d in out.items():
        if set(d) != set(manifest.clip_ids):
            raise EvalError(f"seed {key[0]} 모델 {key[1]}의 OOF가 manifest clip 전체를 한 번씩 덮지 않는다 "
                            f"({len(d)}개, manifest {len(manifest)}개)")
    return out


def _check_meld(rows, meld, cfg):
    """{(fold, seed, model): 예측 [M]}. 모든 모델이 평가 목록 전체를 한 번씩, 목록 순서로."""
    want = {(f, s, m) for f, s, m in expected_runs(cfg)}
    got = {}
    for r in rows:
        got.setdefault((int(r["fold"]), int(r["seed"]), r["model"]), []).append(r)
    if set(got) != want:
        raise EvalError("MELD 예측의 (fold, seed, model) 조합이 설정과 다르다")
    out = {}
    for k, rs in got.items():
        if [r["clip_id"] for r in rs] != list(meld.clip_ids) or [int(r["label_id"]) for r in rs] != list(meld.label):
            raise EvalError(f"{k}: MELD 예측이 평가 목록과 순서나 정답이 다르다")
        out[k] = np.array([int(r["pred_label_id"]) for r in rs], dtype=np.int64)
    return out


def compute_metrics(cfg, pm, oof_rows, meld_rows, manifest, folds, meld, agreement, environment=None):
    """지표 표와 meta. 파일 이름 -> 바이트 목록 (metrics_meta.json이 마지막). environment는 metrics가 넘기는 지금 평가
    환경(커밋과 패키지)이며 meta의 eval_environment에 그대로 남긴다."""
    ev = cfg["evaluation"]
    seeds = list(cfg["training"]["seeds"])
    names = list(cfg["labels"]["class_names"])
    C = len(names)
    level, R, bseed = ev["ci_level"], ev["bootstrap_resamples"], ev["bootstrap_seed"]
    if ev["ci_method"] != "percentile":
        raise EvalError(f"evaluation.ci_method {ev['ci_method']!r}는 지원하지 않는다 (percentile)")
    if ev["primary_metric"] not in POOLED_METRICS:
        raise EvalError(f"evaluation.primary_metric {ev['primary_metric']!r}는 {POOLED_METRICS} 가운데 하나여야 한다")
    primary_key = ("cremad_s0", ev["primary_metric"], "B_minus_A", "mean")
    by = _check_oof(oof_rows, manifest, folds, seeds, C)
    clips = list(manifest.clip_ids)
    y = np.array([manifest.label_of(c) for c in clips], dtype=np.int64)
    speakers = sorted(manifest.speakers, key=lambda s: (len(s), s))
    spk_index = {s: i for i, s in enumerate(speakers)}
    g = np.array([spk_index[manifest.speaker_of(c)] for c in clips], dtype=np.int64)
    K = len(speakers)
    preds = {k: np.array([by[k][c][0] for c in clips], dtype=np.int64) for k in by}
    true_prob = {k: np.array([by[k][c][1][manifest.label_of(c)] for c in clips]) for k in by}
    s1 = s1_mask(clips, agreement, cfg)
    idx = bootstrap_indices(K, R, bseed)
    counts = resample_counts(idx, K)
    res = {}
    for ds, mask in (("cremad_s0", None), ("cremad_s1", s1)):
        try:
            res[ds] = pooled_and_speaker(y, preds, g, K, C, counts, idx, mask=mask)
        except EmptyClusterError as e:
            raise EvalError(f"{ds}: 표본이 없는 화자 {[speakers[i] for i in e.clusters]}가 있어 화자별 Accuracy 요약을 "
                            "계산하지 않는다 (값을 채워 넣지 않는다)") from e
    summary, spk_rows, cm_rows = [], [], []
    metric_names = POOLED_METRICS + tuple(f"speaker_acc_{k}" for k in SPEAKER_STATS)
    for ds, rr in res.items():
        for metric in metric_names:
            pr = paired([rr[(s, "A")]["point"][metric] for s in seeds], [rr[(s, "B")]["point"][metric] for s in seeds],
                        np.stack([rr[(s, "A")]["boot"][metric] for s in seeds]),
                        np.stack([rr[(s, "B")]["boot"][metric] for s in seeds]), level)
            summary += _rows_for(ds, metric, pr, seeds, R, primary_key)
        for ci, cname in enumerate(names):
            pr = paired([rr[(s, "A")]["recall"][ci] for s in seeds], [rr[(s, "B")]["recall"][ci] for s in seeds])
            summary += _rows_for(ds, f"recall_{cname}", pr, seeds, R)
        for s in seeds:
            for m in MODELS:
                x = rr[(s, m)]
                for i, spk in enumerate(speakers):
                    spk_rows.append([ds, spk, s, m, int(x["speaker_n"][i]), int(x["speaker_correct"][i]),
                                     float(x["speaker_acc"][i])])
                for t in range(C):
                    for p in range(C):
                        cm_rows.append([ds, "pooled", s, m, names[t], names[p], int(x["cm"][t, p])])
    # MELD: 모델(fold, seed)마다 지표, seed 값은 fold 평균
    mp = _check_meld(meld_rows, meld, cfg)
    ym = np.array(meld.label, dtype=np.int64)
    unit = ev.get("meld_bootstrap_unit")
    if unit is not None and unit not in MELD_UNITS:
        raise EvalError(f"evaluation.meld_bootstrap_unit {unit!r}는 {MELD_UNITS} 가운데 하나이거나 null이어야 한다")
    if unit is not None:
        vals = getattr(meld, unit)
        levels = {v: i for i, v in enumerate(sorted(set(vals), key=str))}
        gm = np.array([levels[v] for v in vals], dtype=np.int64)
        Km = len(levels)
        counts_m = resample_counts(bootstrap_indices(Km, R, bseed), Km)
    else:
        gm, Km = np.zeros(len(ym), dtype=np.int64), 1
    per_model, model_rows = {}, []
    for (f, s, m), p in sorted(mp.items()):
        cl = cluster_confusion(ym, p, gm, Km, C)
        cm = cl.sum(0)
        mm = cm_metrics(cm)
        boot = cm_metrics(boot_confusion(counts_m, cl)) if unit is not None else None
        per_model[(f, s, m)] = {"point": {k: float(mm[k]) for k in POOLED_METRICS}, "recall": mm["recall"],
                                "boot": {k: boot[k] for k in POOLED_METRICS} if boot is not None else None}
        model_rows.append([f, s, m, int(cm.sum()), *(float(mm[k]) for k in POOLED_METRICS),
                           *(float(v) for v in mm["recall"])])
        for t in range(C):
            for q in range(C):
                cm_rows.append(["meld", f, s, m, names[t], names[q], int(cm[t, q])])
    folds_ids = sorted(folds)

    def seed_level(m, metric, kind="point", ci=None):
        out = []
        for s in seeds:
            if kind == "point":
                v = [per_model[(f, s, m)]["point"][metric] if ci is None else per_model[(f, s, m)]["recall"][ci]
                     for f in folds_ids]
            else:
                v = [per_model[(f, s, m)]["boot"][metric] for f in folds_ids]
            out.append(np.mean(v, axis=0))
        return np.array(out)

    def model_std(metric, ci=None):
        def val(f, s, m):
            x = per_model[(f, s, m)]
            return x["point"][metric] if ci is None else x["recall"][ci]
        vals = {m: [val(f, s, m) for s in seeds for f in folds_ids] for m in MODELS}
        vals["B_minus_A"] = [val(f, s, "B") - val(f, s, "A") for s in seeds for f in folds_ids]
        return {k: {"models_std_ddof1": float(np.std(v, ddof=1)) if len(v) >= 2 else None, "n_models": len(v)}
                for k, v in vals.items()}

    for metric in POOLED_METRICS:
        if unit is not None:
            pr = paired(seed_level("A", metric), seed_level("B", metric), seed_level("A", metric, "boot"),
                        seed_level("B", metric, "boot"), level)
        else:
            pr = paired(seed_level("A", metric), seed_level("B", metric))
        summary += _rows_for("meld", metric, pr, seeds, R, extra=model_std(metric))
    for ci, cname in enumerate(names):
        pr = paired(seed_level("A", None, ci=ci), seed_level("B", None, ci=ci))
        summary += _rows_for("meld", f"recall_{cname}", pr, seeds, R, extra=model_std(None, ci))
    failure = _failure_cases(res["cremad_s0"], seeds, speakers, clips, manifest, preds, true_prob, names)
    files = [
        (SUMMARY_FILE, _csv_bytes(SUMMARY_COLUMNS, summary)),
        (SPEAKER_FILE, _csv_bytes(["dataset", "speaker_id", "seed", "model", "n", "n_correct", "accuracy"], spk_rows)),
        (CM_FILE, _csv_bytes(["dataset", "fold", "seed", "model", "true_label", "pred_label", "count"], cm_rows)),
        (MELD_MODEL_FILE, _csv_bytes(["fold", "seed", "model", "n", *POOLED_METRICS, *(f"recall_{c}" for c in names)],
                                     model_rows)),
        (FAILURE_FILE, _csv_bytes(FAILURE_COLUMNS, failure)),
    ]
    prim = next(r for r in summary if r.get("primary"))
    by_seed = {r["seed"]: r["value"] for r in summary if (r["dataset"], r["metric"], r["model"]) == primary_key[:3]
               and r["seed"] in seeds}
    meta = {
        "format": EVAL_FORMAT,
        "note": "src/evaluate.py metrics가 쓴다. 숫자만 낸다. 판정 문장은 만들지 않는다. 같은 입력이면 바이트 단위로 같다. "
                "이 파일은 마지막에 쓴다",
        "primary": {"definition": "seed별 pooled OOF Macro-F1(CREMA-D S0)의 B - A를 seed 평균한 값. 신뢰구간은 화자 cluster "
                                  "bootstrap에서 뽑힌 화자 집합마다 seed별 B - A를 모두 다시 계산해 평균한 값의 백분위수",
                    "dataset": "cremad_s0", "metric": ev["primary_metric"], "value": prim["value"],
                    "by_seed": by_seed, "ci_low": prim["ci_low"], "ci_high": prim["ci_high"],
                    "ci_low_gt_0": prim["ci_low_gt_0"], "ci_level": level},
        "bootstrap": {"unit": "speaker_id (CREMA-D)", "n_clusters": K, "resamples": R, "seed": bseed,
                      "method": "numpy.random.default_rng(seed).integers(0, K, (resamples, K)) 한 번. S0, S1, 모든 seed와 "
                                "모델에 같은 추출을 쓴다", "ci": f"percentile {ev['ci_method']}, numpy.percentile linear",
                      "level": level},
        "meld_ci": {"unit": unit, "n_clusters": Km if unit is not None else None,
                    "note": None if unit is not None else "evaluation.meld_bootstrap_unit이 null이라 MELD 신뢰구간을 "
                                                          "계산하지 않았다 (단위는 사용자 결정 전)"},
        "definitions": {
            "seed_value": "CREMA-D: seed마다 5 fold의 test 예측을 합친 pooled 값. MELD: seed마다 fold 모델 값의 평균",
            "mean": "seed 값의 평균", "std_ddof1": "seed 값의 표준편차 (ddof 1)",
            "models_std_ddof1": "MELD fold x seed 모델 값의 표준편차 (ddof 1)",
            "B_minus_A": "같은 seed(MELD는 같은 fold와 seed)의 B - A",
            "speaker_acc": "화자별 Accuracy(화자마다 같은 가중치) 요약. src.metrics.speaker_accuracy_summary와 같은 정의",
            "S1": f"S0 가운데 agreement >= {ev['s1_min_agreement']}",
            "ci_low_gt_0": "B_minus_A 평균 행에서 신뢰구간 하한이 0보다 크면 1",
        },
        "counts": {"s0_clips": len(clips), "s1_clips": int(s1.sum()), "speakers": K, "meld_utterances": len(ym),
                   "meld_n_truncated": pm["data"].get("meld_n_truncated"), "seeds": seeds,
                   "n_folds": cfg["data"]["n_folds"]},
        "inputs_sha256": {PRED_META: pm.get("_file_sha256"),
                          OOF_FILE: pm["outputs_sha256"][OOF_FILE], MELD_FILE: pm["outputs_sha256"][MELD_FILE],
                          "manifest": manifest.sha256, "meld_list": meld.sha256, "config": pm["config"]["sha256"]},
        "eval_environment": environment,
        "outputs_sha256": {n: sha256_bytes(b) for n, b in files},
    }
    files.append((METRICS_META, json_bytes(meta)))
    return files


FAILURE_COLUMNS = ("kind", "model", "rank", "speaker_id", "n", "accuracy_seed_mean", "accuracy_by_seed", "clip_id",
                   "true_label", "pred_by_seed", "true_prob_seed_mean")


def _failure_cases(rr, seeds, speakers, clips, manifest, preds, true_prob, names):
    """CREMA-D S0의 실패 사례 (설명용. 어떤 선택에도 쓰지 않는다).

    speaker_bottom25: 모델마다 seed 평균 화자 Accuracy가 낮은 순 k = ceil(화자 수 / 4)명 (같으면 화자 번호 순).
    clip_wrong_all_seeds: 모델마다 모든 seed에서 틀린 clip (정답 확률의 seed 평균이 낮은 순, 같으면 clip_id 순).
    """
    out = []
    k = math.ceil(len(speakers) / 4)
    for m in MODELS:
        acc = np.stack([rr[(s, m)]["speaker_acc"] for s in seeds])
        mean = acc.mean(0)
        order = sorted(range(len(speakers)), key=lambda i: (mean[i], len(speakers[i]), speakers[i]))
        for rank, i in enumerate(order[:k], 1):
            out.append({"kind": "speaker_bottom25", "model": m, "rank": rank, "speaker_id": speakers[i],
                        "n": int(rr[(seeds[0], m)]["speaker_n"][i]), "accuracy_seed_mean": float(mean[i]),
                        "accuracy_by_seed": ";".join(f"{s}:{acc[j, i]!r}" for j, s in enumerate(seeds))})
    y = np.array([manifest.label_of(c) for c in clips])
    for m in MODELS:
        wrong = np.all(np.stack([preds[(s, m)] != y for s in seeds]), axis=0)
        tp = np.stack([true_prob[(s, m)] for s in seeds]).mean(0)
        idx = sorted(np.flatnonzero(wrong).tolist(), key=lambda i: (tp[i], clips[i]))
        for rank, i in enumerate(idx, 1):
            out.append({"kind": "clip_wrong_all_seeds", "model": m, "rank": rank, "speaker_id": manifest.speaker_of(clips[i]),
                        "clip_id": clips[i], "true_label": names[y[i]],
                        "pred_by_seed": ";".join(f"{s}:{names[preds[(s, m)][i]]}" for s in seeds),
                        "true_prob_seed_mean": float(tp[i])})
    return out


def metrics(cfg_path, group_dir, sources=None):
    cfg, cfg_bytes, cfg_sha = _config(cfg_path)
    group_dir = Path(group_dir)
    out_dir = group_dir / cfg["evaluation"]["dir"]
    present = [n for n in METRIC_FILES if (out_dir / n).exists()]
    if present:
        raise EvalError(f"{out_dir}에 이미 {present}가 있다. 덮어쓰지 않는다")
    if not (out_dir / PRED_META).is_file():
        raise EvalError(f"{out_dir / PRED_META}가 없다. predict가 끝나지 않았다")
    try:  # 커밋 대조에 필요한 예측 meta만 먼저 읽는다 (예측 파일과 manifest는 아직 열지 않는다)
        pm0 = json.loads((out_dir / PRED_META).read_text(encoding="utf-8"))
    except ValueError as e:
        raise EvalError(f"{out_dir / PRED_META}를 읽을 수 없다 ({e})") from e
    pred_env = pm0.get("eval_environment") or {}
    train_commits = ((pm0.get("runs_gate") or {}).get("environment") or {}).get("code_commit")
    cur = eval_environment(cfg, cfg_bytes, group_dir.parent)
    problems = commit_problems(cur, train_commits, pred_env.get("commit"), after_predict=True)
    if problems:
        raise NotReady("관문: 지표 계산은 학습 기록, 예측 때와 같은 커밋의 깨끗한 작업 트리에서만 한다. 아무것도 쓰지 않았다:\n  "
                       + "\n  ".join(problems))
    train_packages = ((pm0.get("runs_gate") or {}).get("environment") or {}).get("packages") or []
    pk_diff = {"training": package_differences(cur["packages"], train_packages),
               "prediction": package_differences(cur["packages"], [pred_env.get("packages") or {}])}
    _warn_packages(pk_diff)
    environment = {**{k: cur[k] for k in ("commit", "commit_source", "dirty", "packages", "platform")},
                   "rule": COMMIT_RULE, "training_code_commit": train_commits[0],
                   "prediction_code_commit": pred_env.get("commit"),
                   "packages_same_as_training": not pk_diff["training"],
                   "packages_same_as_prediction": not pk_diff["prediction"], "package_differences": pk_diff}
    pm, oof_rows, meld_rows, manifest, folds, meld, agreement = load_predictions(cfg, cfg_sha, group_dir, sources)
    files = compute_metrics(cfg, pm, oof_rows, meld_rows, manifest, folds, meld, agreement, environment)
    write_all_new(out_dir, files)
    print(f"썼다: {out_dir} ({', '.join(n for n, _ in files)})", flush=True)
    return {n: out_dir / n for n, _ in files}


# ---------- 명령행 ----------
def build_parser():
    ap = argparse.ArgumentParser(prog="python -m src.evaluate", description="평가 (OOF 예측, MELD 예측, 지표)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("predict", "metrics"):
        p = sub.add_parser(name)
        p.add_argument("--run-group", required=True, help="실행 묶음 이름 (<runs dir>/<run group>/)")
        p.add_argument("--runs-dir", type=Path, default=None, help="실행 기록 위치 (기본: RUNS_DIR, 없으면 runs.dir)")
        p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="학습 때와 같은 설정 파일")
        if name == "predict":
            p.add_argument("--device", required=True, help="cpu 또는 cuda:N")
            p.add_argument("--num-workers", type=int, default=None, help="DataLoader worker 수 (결과에 영향 없음)")
            p.add_argument("--require-record", action="append", default=[], metavar="KEY",
                           help="관문: 이 external 기록(예: container_image)이 모든 세션에 비지 않은 값으로 있고 하나여야 "
                                "한다. 여러 번 쓸 수 있다")
    return ap


def main(argv=None, *, sources=None):
    """종료 코드. sources(EvalSources)는 테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    try:
        cfg, _, _ = _config(args.config)
        group_dir = T.resolve_runs_dir(cfg, args.runs_dir) / args.run_group
        if args.cmd == "predict":
            predict(args.config, group_dir, args.device, args.num_workers, sources, args.require_record)
        else:
            metrics(args.config, group_dir, sources)
    except NotReady as e:
        print(f"시작하지 않음: {e}", file=sys.stderr)
        return EXIT_NOT_READY
    except (EvalError, LeakageError) as e:
        print(f"멈춤: {e}", file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


__all__ = ["EvalData", "EvalError", "EvalSources", "NotReady", "check_runs_complete", "check_test_rows",
           "commit_problems", "compute_metrics", "eval_environment", "expected_runs", "final_cv_tools", "infer", "main",
           "metrics", "package_differences", "predict", "read_agreement", "s1_mask", "verify_run", "write_all_new"]

if __name__ == "__main__":
    sys.exit(main())
