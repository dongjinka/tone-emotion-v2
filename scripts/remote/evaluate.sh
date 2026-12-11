#!/usr/bin/env bash
# 평가 (design.md 10절 단계 5): 조건(P1, P2)마다 평가 입력 확인, test 예측(OOF와 MELD), 지표.
#
# 어디서: 인스턴스의 동결 커밋 저장소 폴더 /workspace/repo_<12>/의 루트 (final_cv.sh p1, p2를 돌린 폴더). Mac에서
#   push_meld.sh가 MELD 캐시를 올린 뒤에 tmux 안에서 돌린다 (launch.sh가 tmux 세션 tone_evaluate에서 돌린다).
# 사용법: cd /workspace/repo_<12> && bash scripts/remote/launch.sh evaluate (직접: bash scripts/remote/evaluate.sh)
#   끝나거나 멈추면 이번 실행에서 생긴 failure.json과 pair_result.json을 요약해 출력한다.
# 시작 조건 (하나라도 아니면 아무것도 돌리지 않는다. design.md 9절)
#   조건마다 /workspace/logs/final_<조건>_gate.json이 통과(run_final_cv 종료 코드 0, all_complete true, dry-run 아님)이고
#   그 커밋이 지금 저장소의 HEAD와 같다 (두 조건 모두 30회가 정상 종료됐다). MELD 캐시(/workspace/inputs/meld_logmel)와
#   CREMA-D 캐시의 sha256이 inputs.sha256과 같다.
# 환경: RUNS_DIR=/workspace/runs, LOGMEL_CACHE_DIR=/workspace/inputs/logmel. MELD_LOGMEL_CACHE_DIR은 평가 하위 프로세스에만
#   준다 (이 셸에 export하지 않는다). 출력은 /workspace/logs/evaluate_<UTC>.log에도 쓴다.
# 설정: 조건마다 그 조건의 설정 파일(common.sh의 condition_config)을 설정을 읽는 모든 단계(설정 값 읽기, 평가 입력 확인,
#   predict, metrics)에 --config로 준다. 학습 때와 같은 파일이어야 관문을 지난다.
# 단계 (조건 p1, p2 순서로)
#   평가 입력 확인: src.evaluate.EvalData를 그대로 불러 입력이 읽히는지만 본다 (모델과 실행 기록은 열지 않는다)
#   test 예측: python -m src.evaluate predict --run-group final_<조건> --device cuda:0 --require-record container_image.
#     예측 파일 세 개가 이미 다 있으면 다시 만들지 않는다. 일부만 있거나 예측 없이 지표만 있으면 멈춘다.
#     예측 파일을 /workspace/export/final_<조건>_evaluation_predictions.zip으로 내보낸다
#   지표: python -m src.evaluate metrics --run-group final_<조건>. 지표 파일 여섯 개가 이미 다 있으면 다시 만들지 않고, 일부만
#     있으면 멈춘다. /workspace/export/final_<조건>_evaluation_metrics.zip으로 내보내고 주 지표 요약을 출력만 한다
#     (숫자에 따라 갈라지는 곳이 없다. 이 숫자를 보고 무엇을 다시 돌리거나 고르지 않는다).
#   내보내기 zip이 이미 있으면 그 manifest가 지금 파일과 같을 때만 그대로 두고, 다르면 멈춘다 (덮어쓰지 않는다).
set -euo pipefail
SCRIPT_NAME=evaluate.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CONFIGS=()
for c in $CONDITIONS; do
  CONFIGS+=("$(condition_config "$c")")
done
instance_ready "${CONFIGS[@]}"
for c in $CONDITIONS; do
  g=$(gate_file "$c")
  [ -f "$g" ] || die "${g}가 없다 (final_cv.sh $c가 15쌍을 모두 complete로 끝내지 않았다). 평가하지 않는다 (design.md 9절)"
  gate_check "uv run --frozen python" "$c" "$COMMIT" < "$g" || die "$c 게이트를 통과하지 못했다. 평가하지 않는다 (design.md 9절)"
done
check_dir_sha "$MELD_CACHE_REMOTE" meld_logmel
export RUNS_DIR=$RUNS_FINAL_DIR
mkdir -p "$EXPORT_DIR"
start_log evaluate
failure_summary_at_exit "$RUNS_DIR"
PY=(uv run --frozen python)
EVAL_ENV=(env "$MELD_ENV_NAME=$MELD_CACHE_REMOTE")  # 평가 하위 프로세스에만 붙인다
CFG_READ='import sys; from src.config import load_config; print(load_config(sys.argv[1])["evaluation"][sys.argv[2]])'
PRED_FILES="oof_predictions.csv meld_predictions.csv predictions_meta.json"
METRIC_FILES="metrics_summary.csv per_speaker_accuracy.csv confusion_matrices.csv meld_metrics_by_model.csv failure_cases.csv metrics_meta.json"

count_present() {  # count_present 파일 이름들: EVAL_DIR에 있는 개수
  local n=0 f
  for f in "$@"; do
    if [ -e "$EVAL_DIR/$f" ]; then n=$((n + 1)); fi
  done
  echo "$n"
}

export_evaluation() {  # export_evaluation zip이름 파일 이름들: EVAL_DIR의 파일을 manifest와 함께 묶는다
  local zip=$EXPORT_DIR/$1
  shift
  "${PY[@]}" - "$EVAL_DIR" "$zip" "$RUNS_DIR" "$@" <<'PY'
import hashlib, json, os, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = "evaluation_export_manifest.json"
eval_dir, zip_path, base = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


entries = []
for name in sys.argv[4:]:
    p = eval_dir / name
    if not p.is_file():
        sys.exit(f"{p}가 없다. 평가 산출물을 내보내지 않는다")
    entries.append({"path": p.relative_to(base).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)})
if zip_path.exists():
    try:
        with zipfile.ZipFile(zip_path) as zf:
            old = json.loads(zf.read(MANIFEST).decode("utf-8")).get("files")
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as e:
        sys.exit(f"{zip_path}가 이미 있는데 읽을 수 없다 ({type(e).__name__}). 덮어쓰지 않는다")
    if old != entries:
        sys.exit(f"{zip_path}가 이미 있는데 지금 평가 파일과 내용이 다르다. 덮어쓰지 않는다. 사람이 확인한다")
    print(f"{zip_path}가 이미 있고 지금 평가 파일과 같다")
    sys.exit(0)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
partial = zip_path.with_name(f".{zip_path.name}.{stamp}.{os.getpid()}.partial")
manifest = {"format": "tone_emotion_v2_evaluation_export_v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "files": entries, "note": "scripts/remote/evaluate.sh가 만들었다. 평가 산출물의 사본이다"}
with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for e in entries:
        zf.write(base / e["path"], e["path"])
    zf.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1))
if zip_path.exists():
    sys.exit(f"{zip_path}가 쓰는 도중 생겼다. 덮어쓰지 않는다 ({partial}를 남겼다)")
os.rename(partial, zip_path)
print(f"내보냈다: {zip_path} (파일 {len(entries)}개, {zip_path.stat().st_size:,} bytes, sha256 {sha256_file(zip_path)})")
PY
}

evaluate_condition() {  # evaluate_condition 조건: 그 조건의 평가 입력 확인, test 예측, 지표, 내보내기, 요약
  local cond=$1 cfg group cfg_env n_pred n_metric
  cfg=$(condition_config "$cond")
  group=$(final_run_group "$cond")
  cfg_env=$("${PY[@]}" -c "$CFG_READ" "$cfg" meld_cache_dir_env)
  [ "$cfg_env" = "$MELD_ENV_NAME" ] || die "${cfg}의 evaluation.meld_cache_dir_env($cfg_env)가 common.sh의 ${MELD_ENV_NAME}와 다르다"
  EVAL_DIR=$RUNS_DIR/$group/$("${PY[@]}" -c "$CFG_READ" "$cfg" dir)
  say "조건 $cond: 설정 $cfg, run group $group, 평가 산출물 $EVAL_DIR, (평가 단계에만) $MELD_ENV_NAME=$MELD_CACHE_REMOTE"

  run_step "$cond 평가 입력 확인" "0" "${EVAL_ENV[@]}" "${PY[@]}" - "$cfg" <<'PY'
import sys
import src.train as T
from src.evaluate import EvalData, EvalError
cfg, _ = T.read_config(sys.argv[1])
print(f"설정 {sys.argv[1]}")
try:
    d = EvalData(cfg)
except EvalError as e:
    print(f"평가 입력 확인 실패: {e}", file=sys.stderr)
    sys.exit(2)
print(f"manifest sha256 {d.manifest.sha256} ({len(d.manifest)}개), fold {sorted(d.folds)}")
print(f"CREMA-D 캐시 data_sha256 {d.cache.data_sha256}, 통계 파일 sha256 {d.stats_file_sha256}")
print(f"MELD 평가 목록 sha256 {d.meld.sha256} ({len(d.meld)}개), MELD 캐시 data_sha256 {d.meld_cache.data_sha256}, "
      f"잘린 발화 {d.meld_n_truncated}개")
print("평가 입력이 모두 읽힌다 (모델과 실행 기록은 열지 않았다)")
PY
  require_clean_tree "$cond 평가 입력 확인 뒤"

  # test 예측
  # shellcheck disable=SC2086
  n_pred=$(count_present $PRED_FILES)
  # shellcheck disable=SC2086
  n_metric=$(count_present $METRIC_FILES)
  if [ "$n_pred" -eq 3 ]; then
    say "이미 있음: ${EVAL_DIR}에 예측 파일 세 개가 있다. 다시 만들지 않는다 (지금 커밋, 설정과 맞는지는 지표 단계의 metrics가 확인한다)"
  elif [ "$n_pred" -gt 0 ]; then
    die "${EVAL_DIR}에 예측 파일이 일부만 있다 (${n_pred}개). 지우거나 고치지 않는다. 사람이 원인을 확인한다"
  elif [ "$n_metric" -gt 0 ]; then
    die "${EVAL_DIR}에 예측 파일 없이 지표 파일만 있다 (${n_metric}개). 사람이 원인을 확인한다"
  else
    run_step "$cond test 예측" "0" "${EVAL_ENV[@]}" "${PY[@]}" -m src.evaluate predict --run-group "$group" \
      --device "$DEVICE_A" --require-record "$REQUIRED_RECORD" --config "$cfg"
  fi
  # shellcheck disable=SC2086
  export_evaluation "${group}_evaluation_predictions.zip" $PRED_FILES

  # 지표
  # shellcheck disable=SC2086
  n_metric=$(count_present $METRIC_FILES)
  if [ "$n_metric" -eq 6 ]; then
    say "이미 있음: ${EVAL_DIR}에 지표 파일 여섯 개가 있다. 다시 만들지 않는다"
  elif [ "$n_metric" -gt 0 ]; then
    die "${EVAL_DIR}에 지표 파일이 일부만 있다 (${n_metric}개). 지우거나 고치지 않는다. 사람이 원인을 확인한다"
  else
    run_step "$cond 지표" "0" "${EVAL_ENV[@]}" "${PY[@]}" -m src.evaluate metrics --run-group "$group" --config "$cfg"
  fi
  # shellcheck disable=SC2086
  export_evaluation "${group}_evaluation_metrics.zip" $METRIC_FILES

  # 주 지표 요약 (출력만 한다)
  "${PY[@]}" - "$EVAL_DIR/metrics_meta.json" <<'PY'
import json, sys
meta = json.loads(open(sys.argv[1], encoding="utf-8").read())
p, c, env = meta.get("primary") or {}, meta.get("counts") or {}, meta.get("eval_environment") or {}
print(f"주 지표: {p.get('dataset')} {p.get('metric')}의 B - A, seed 평균 {p.get('value')}")
print(f"  seed별 {p.get('by_seed')}")
print(f"  {p.get('ci_level')} 신뢰구간 [{p.get('ci_low')}, {p.get('ci_high')}], 하한이 0보다 큼 {p.get('ci_low_gt_0')}")
print(f"  표본: S0 {c.get('s0_clips')}개, S1 {c.get('s1_clips')}개, 화자 {c.get('speakers')}명, MELD "
      f"{c.get('meld_utterances')}개 (잘린 발화 {c.get('meld_n_truncated')}개)")
print(f"  평가 커밋 {env.get('commit')} (학습 {env.get('training_code_commit')}, 예측 {env.get('prediction_code_commit')}). "
      f"패키지가 학습과 같음 {env.get('packages_same_as_training')}, 예측과 같음 {env.get('packages_same_as_prediction')}")
PY
}

for c in $CONDITIONS; do
  evaluate_condition "$c"
done
require_clean_tree "평가 뒤"
say "끝. 내보내기 $EXPORT_DIR, 출력 기록 $LOG_FILE. Mac에서 pull_exports.sh나 fetch_results.sh로 가져온다"
