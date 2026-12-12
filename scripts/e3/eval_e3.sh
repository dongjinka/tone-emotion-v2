#!/usr/bin/env bash
# 추가 실험 E3(docs/design.md 14절)의 한 실험 평가: 평가 입력 확인, test 예측(CREMA-D OOF와 MELD), 지표, RAVDESS zero-shot.
#
# 어디서: 인스턴스의 동결 커밋 저장소 폴더 /workspace/repo_<12>/의 루트 (train_e3.sh를 돌린 폴더). Mac에서
#   scripts/e3/push_e3_eval.sh가 그 실험의 평가 캐시를 올린 뒤에 tmux 안에서 돌린다.
# 사용법: cd /workspace/repo_<12> && bash scripts/remote/launch.sh eval_<e3_l|e3_w|e3_t> (세션 tone_eval_<실험>)
#   직접: bash scripts/e3/eval_e3.sh <e3_l|e3_w|e3_t>
#   끝나거나 멈추면 이번 실행에서 생긴 failure.json과 pair_result.json을 요약해 출력한다.
# 시작 조건 (하나라도 아니면 아무것도 돌리지 않는다. design.md 9절)
#   /workspace/logs/<실험>_gate.json이 통과(run_final_cv 종료 코드 0, all_complete true, dry-run 아님)이고 그 커밋이 지금
#   저장소의 HEAD와 같다 (10회가 모두 정상 종료됐다). 그 실험의 학습 캐시와 평가 캐시(MELD, RAVDESS)의 sha256이 sha256
#   목록(inputs.sha256, inputs_e3.sha256)과 같다. 평가 코드가 이 셸이 주는 위치에서 평가 캐시를 연다 (평가 입력 확인).
# 실험별 평가 캐시 (common.sh의 e3_inputs, 위치 환경변수는 평가 하위 프로세스에만 준다. 이 셸에 export하지 않는다)
#   e3_l: /workspace/inputs/meld_logmel (MELD_LOGMEL_CACHE_DIR), /workspace/inputs/ravdess_logmel (RAVDESS_LOGMEL_CACHE_DIR)
#   e3_w: /workspace/inputs/meld_wave (MELD_WAVE_CACHE_DIR), /workspace/inputs/ravdess_wave (RAVDESS_WAVE_CACHE_DIR)
#   e3_t: /workspace/inputs/meld_ast_fbank (MELD_AST_FBANK_CACHE_DIR),
#         /workspace/inputs/ravdess_ast_fbank (RAVDESS_AST_FBANK_CACHE_DIR)
# 환경: RUNS_DIR=/workspace/runs, HF_WEIGHTS_DIR, 그 실험의 학습 캐시 위치 환경변수. 출력은
#   /workspace/logs/eval_<실험>_<UTC>.log에도 쓴다.
# 단계 (설정 configs/<실험>.yaml을 설정을 읽는 모든 단계에 --config로 준다)
#   평가 입력 확인: src.evaluate.EvalData와 scripts/eval_ravdess.py의 RavdessData를 그대로 불러 입력이 읽히고, MELD와
#     RAVDESS 캐시를 이 셸이 준 위치에서 여는지 본다 (모델과 실행 기록은 열지 않는다)
#   test 예측: python -m src.evaluate predict --run-group <실험> --device cuda:0 --require-record container_image. 예측 파일
#     세 개가 이미 다 있으면 다시 만들지 않는다. 일부만 있거나 예측 없이 지표만 있으면 멈춘다.
#     /workspace/export/<실험>_evaluation_predictions.zip으로 내보낸다
#   지표: python -m src.evaluate metrics --run-group <실험>. 지표 파일 여섯 개가 이미 다 있으면 다시 만들지 않고, 일부만 있으면
#     멈춘다. /workspace/export/<실험>_evaluation_metrics.zip으로 내보내고 주 지표 요약을 출력만 한다
#   RAVDESS: python scripts/eval_ravdess.py --runs-dir /workspace/runs --run-group <실험> --device cuda:0
#     --out /workspace/runs/ravdess/ravdess_<실험>.json (예측 뒤에만 돈다. 같은 폴더에 _predictions.csv, _by_model.csv,
#     _summary.csv도 쓴다). 네 파일이 이미 다 있으면 다시 만들지 않고 일부만 있으면 멈춘다.
#     /workspace/export/<실험>_ravdess.zip으로 내보낸다
#   숫자에 따라 갈라지는 곳이 없다. 이 숫자를 보고 무엇을 다시 돌리거나 고르지 않는다.
#   내보내기 zip이 이미 있으면 그 manifest가 지금 파일과 같을 때만 그대로 두고, 다르면 멈춘다 (덮어쓰지 않는다).
set -euo pipefail
SCRIPT_NAME=eval_e3.sh
source "$(dirname "${BASH_SOURCE[0]}")/../remote/common.sh"

[ "$#" -eq 1 ] || die "사용법: bash scripts/e3/eval_e3.sh <e3_l|e3_w|e3_t> (보통 bash scripts/remote/launch.sh eval_<실험>으로 돌린다)"
EXP=$1
e3_inputs "$EXP" || die "실험 ${EXP}를 모른다 ($E3_EXPERIMENTS 가운데 하나)"
instance_ready "$E3_CONFIG"
[ -f "$E3_GATE" ] || die "${E3_GATE}가 없다 (train_e3.sh $EXP가 5쌍을 모두 complete로 끝내지 않았다). 평가하지 않는다 (design.md 9절)"
gate_check "uv run --frozen python" "$EXP" "$COMMIT" < "$E3_GATE" || die "$EXP 게이트를 통과하지 못했다. 평가하지 않는다 (design.md 9절)"
e3_train_cache
MELD_DIR=$INPUTS_DIR/$E3_MELD_PREFIX
RAVDESS_DIR=$INPUTS_DIR/$E3_RAVDESS_PREFIX
check_dir_sha "$MELD_DIR" "$E3_MELD_PREFIX"
check_dir_sha "$RAVDESS_DIR" "$E3_RAVDESS_PREFIX"
export RUNS_DIR=$RUNS_FINAL_DIR
mkdir -p "$EXPORT_DIR"
start_log "$E3_EVAL_JOB_PREFIX$EXP"
failure_summary_at_exit "$RUNS_DIR"
PY=(uv run --frozen python)
EVAL_ENV=(env "$E3_MELD_ENV=$MELD_DIR" "$E3_RAVDESS_ENV=$RAVDESS_DIR")  # 평가 하위 프로세스에만 붙인다
CFG_READ='import sys; from src.config import load_config; print(load_config(sys.argv[1])["evaluation"][sys.argv[2]])'
PRED_FILES="oof_predictions.csv meld_predictions.csv predictions_meta.json"
METRIC_FILES="metrics_summary.csv per_speaker_accuracy.csv confusion_matrices.csv meld_metrics_by_model.csv failure_cases.csv metrics_meta.json"
RAVDESS_OUT_DIR=$RUNS_DIR/ravdess
RAVDESS_FILES="ravdess_$EXP.json ravdess_${EXP}_predictions.csv ravdess_${EXP}_by_model.csv ravdess_${EXP}_summary.csv"
NOTE="scripts/e3/eval_e3.sh가 만들었다. 평가 산출물의 사본이다"
EVAL_DIR=$RUNS_DIR/$EXP/$("${PY[@]}" -c "$CFG_READ" "$E3_CONFIG" dir)
say "실험 $EXP: 설정 $E3_CONFIG, run group $EXP, 평가 산출물 $EVAL_DIR, RAVDESS 산출물 $RAVDESS_OUT_DIR"
say "(평가 단계에만) $E3_MELD_ENV=$MELD_DIR, $E3_RAVDESS_ENV=$RAVDESS_DIR"

count_in() {  # count_in 폴더 파일 이름들: 폴더에 있는 개수
  local d=$1 n=0 f
  shift
  for f in "$@"; do
    if [ -e "$d/$f" ]; then n=$((n + 1)); fi
  done
  echo "$n"
}

run_step "$EXP 평가 입력 확인" "0" "${EVAL_ENV[@]}" "${PY[@]}" - "$E3_CONFIG" "$MELD_DIR" "$RAVDESS_DIR" <<'PY'
import importlib.util
import sys
from pathlib import Path

import src.train as T
from src.evaluate import EvalData, EvalError

cfg_path, meld_dir, ravdess_dir = sys.argv[1:4]
cfg, _ = T.read_config(cfg_path)
print(f"설정 {cfg_path}")
spec = importlib.util.spec_from_file_location("eval_ravdess", "scripts/eval_ravdess.py")
ER = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ER)
try:
    d = EvalData(cfg)
    r = ER.RavdessData(cfg)
except EvalError as e:
    print(f"평가 입력 확인 실패: {e}", file=sys.stderr)
    sys.exit(2)
print(f"manifest sha256 {d.manifest.sha256} ({len(d.manifest)}개), fold {sorted(d.folds)}")
print(f"CREMA-D 캐시 {d.cache.dir} data_sha256 {d.cache.data_sha256}, 통계 파일 sha256 {d.stats_file_sha256}")
print(f"MELD 평가 목록 sha256 {d.meld.sha256} ({len(d.meld)}개), MELD 캐시 {d.meld_cache.dir} data_sha256 "
      f"{d.meld_cache.data_sha256}, 잘린 발화 {d.meld_n_truncated}개")
print(f"RAVDESS 평가 목록 sha256 {r.rlist.sha256} ({len(r.rlist.clip_ids)}개), RAVDESS 캐시 {r.rcache.dir} data_sha256 "
      f"{r.rcache.data_sha256}")
bad = [f"{name} 캐시를 {Path(got)}에서 열었다 (이 셸이 준 위치 {want})"
       for name, got, want in (("MELD", d.meld_cache.dir, meld_dir), ("RAVDESS", r.rcache.dir, ravdess_dir))
       if Path(got).resolve() != Path(want).resolve()]
if bad:
    print("평가 입력 확인 실패: " + "; ".join(bad) + ". 설정의 위치 환경변수와 common.sh의 e3_inputs가 다르다", file=sys.stderr)
    sys.exit(2)
print("평가 입력이 모두 읽힌다 (모델과 실행 기록은 열지 않았다)")
PY
require_clean_tree "$EXP 평가 입력 확인 뒤"

# test 예측
# shellcheck disable=SC2086
n_pred=$(count_in "$EVAL_DIR" $PRED_FILES)
# shellcheck disable=SC2086
n_metric=$(count_in "$EVAL_DIR" $METRIC_FILES)
if [ "$n_pred" -eq 3 ]; then
  say "이미 있음: ${EVAL_DIR}에 예측 파일 세 개가 있다. 다시 만들지 않는다 (지금 커밋, 설정과 맞는지는 지표 단계의 metrics가 확인한다)"
elif [ "$n_pred" -gt 0 ]; then
  die "${EVAL_DIR}에 예측 파일이 일부만 있다 (${n_pred}개). 지우거나 고치지 않는다. 사람이 원인을 확인한다"
elif [ "$n_metric" -gt 0 ]; then
  die "${EVAL_DIR}에 예측 파일 없이 지표 파일만 있다 (${n_metric}개). 사람이 원인을 확인한다"
else
  run_step "$EXP test 예측" "0" "${EVAL_ENV[@]}" "${PY[@]}" -m src.evaluate predict --run-group "$EXP" \
    --device "$DEVICE_A" --require-record "$REQUIRED_RECORD" --config "$E3_CONFIG"
fi
# shellcheck disable=SC2086
export_eval_files "$EVAL_DIR" "${EXP}_evaluation_predictions.zip" "$NOTE" $PRED_FILES

# 지표
# shellcheck disable=SC2086
n_metric=$(count_in "$EVAL_DIR" $METRIC_FILES)
if [ "$n_metric" -eq 6 ]; then
  say "이미 있음: ${EVAL_DIR}에 지표 파일 여섯 개가 있다. 다시 만들지 않는다"
elif [ "$n_metric" -gt 0 ]; then
  die "${EVAL_DIR}에 지표 파일이 일부만 있다 (${n_metric}개). 지우거나 고치지 않는다. 사람이 원인을 확인한다"
else
  run_step "$EXP 지표" "0" "${EVAL_ENV[@]}" "${PY[@]}" -m src.evaluate metrics --run-group "$EXP" --config "$E3_CONFIG"
fi
# shellcheck disable=SC2086
export_eval_files "$EVAL_DIR" "${EXP}_evaluation_metrics.zip" "$NOTE" $METRIC_FILES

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

# RAVDESS zero-shot (예측 뒤)
# shellcheck disable=SC2086
n_rav=$(count_in "$RAVDESS_OUT_DIR" $RAVDESS_FILES)
if [ "$n_rav" -eq 4 ]; then
  say "이미 있음: ${RAVDESS_OUT_DIR}에 RAVDESS 결과 네 개가 있다. 다시 만들지 않는다"
elif [ "$n_rav" -gt 0 ]; then
  die "${RAVDESS_OUT_DIR}에 RAVDESS 결과가 일부만 있다 (${n_rav}개). 지우거나 고치지 않는다. 사람이 원인을 확인한다"
else
  run_step "$EXP RAVDESS" "0" "${EVAL_ENV[@]}" "${PY[@]}" scripts/eval_ravdess.py --runs-dir "$RUNS_DIR" --run-group "$EXP" \
    --config "$E3_CONFIG" --device "$DEVICE_A" --out "$RAVDESS_OUT_DIR/ravdess_$EXP.json"
fi
# shellcheck disable=SC2086
export_eval_files "$RAVDESS_OUT_DIR" "${EXP}_ravdess.zip" "$NOTE" $RAVDESS_FILES

require_clean_tree "평가 뒤"
say "끝: $EXP 평가. 내보내기 $EXPORT_DIR (${EXP}_evaluation_predictions.zip, ${EXP}_evaluation_metrics.zip, ${EXP}_ravdess.zip), 출력 기록 $LOG_FILE. Mac에서 pull_exports.sh나 fetch_results.sh로 가져온다"
