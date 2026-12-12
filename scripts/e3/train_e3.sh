#!/usr/bin/env bash
# 추가 실험 E3(docs/design.md 14절)의 한 실험 5쌍(fold 0~4 x seed 2026, A와 B 10회)을 인스턴스에서 돌리고, 모두 complete로
# 끝나면 그 실험의 게이트 파일을 쓴다.
#
# 어디서: 인스턴스의 동결 커밋 저장소 폴더 /workspace/repo_<12>/의 루트. setup.sh 뒤에 반드시 tmux 안에서 돌린다.
# 사용법: cd /workspace/repo_<12> && bash scripts/remote/launch.sh <e3_l|e3_w|e3_t> (세션 tone_<실험>, 작업 상태 파일
#   /workspace/logs/job_<실험>_<UTC>.json). 직접: bash scripts/e3/train_e3.sh <e3_l|e3_w|e3_t>
#   권장 순서는 e3_l, e3_w, e3_t다 (설계상 순서가 없어 강제하지 않는다). 작업은 한 번에 하나만 돈다 (launch.sh).
#   끝나거나 멈추면 이번 실행에서 생긴 failure.json, pair_result.json, Final CV 실패 기록을 요약해 출력한다.
# 실험 (common.sh의 e3_inputs): 설정 configs/<실험>.yaml, run group <실험>, 게이트 /workspace/logs/<실험>_gate.json.
#   e3_l: log-mel 캐시 /workspace/inputs/logmel (LOGMEL_CACHE_DIR, v2 캐시 그대로)
#   e3_w: 파형 캐시 /workspace/inputs/crema_wave (CREMA_WAVE_CACHE_DIR)
#   e3_t: AST fbank 캐시 /workspace/inputs/ast_fbank (AST_FBANK_CACHE_DIR)
#   학습 캐시는 Mac에서 push_inputs.sh "<ssh 대상>" e3로 올린다. sha256은 inputs.sha256, inputs_e3.sha256과 대조한다.
# 환경: RUNS_DIR=/workspace/runs, HF_WEIGHTS_DIR=/workspace/inputs/hf_weights (setup.sh가 받아 대조한 E3 가중치), 그 실험의
#   학습 캐시 위치 환경변수. 평가 캐시(MELD, RAVDESS)는 쓰지 않는다: /workspace/inputs 아래 평가 캐시 폴더나 그 위치
#   환경변수가 하나라도 있으면 시작하지 않는다 (require_no_eval_inputs). 출력은 /workspace/logs/<실험>_<UTC>.log에도 쓴다.
# 디스크: 시작 전에 그 실험이 끝까지 쓸 공간 어림(실행 10개, 내보내기 5쌍, 나중에 올릴 평가 캐시, 여유 하한)을 출력하고,
#   이미 쓴 공간을 뺀 필요량보다 남은 공간이 작으면 시작하지 않는다 (common.sh의 e3_disk_check).
# 단계
#   1 preflight (--config configs/<실험>.yaml: 캐시, HF 가중치, batch plan)  2 pytest (pytest_step, 뒤에 작업 트리 확인)
#   3 run_final_cv.py --dry-run (종료 코드 0이 아니면 멈춘다)
#   4 run_final_cv.py --run-group <실험> --devices cuda:0 cuda:1 --export-dir /workspace/export --record ...
#     --require-record container_image (종료 코드 0, 2, 3을 받고 상태 파일을 요약한다). 한 쌍의 시간 상한과 쌍 시작 전 여유
#     공간 하한은 설정의 stage4 (e3_l 1800초와 2 GiB, e3_w 3600초와 4 GiB, e3_t 7200초와 4 GiB)
#   5 게이트: 이번 시도의 판정을 /workspace/logs/<실험>_attempt_<UTC>.json에 새로 쓴다. 통과(run_final_cv 종료 코드 0, 상태
#     파일의 all_complete true와 종료 코드 0, dry-run 아님, --require-record container_image)면 /workspace/logs/<실험>_gate.json을
#     한 번 쓴다 (본 실행과 같은 판정 코드 common.sh의 FINAL_GATE_PY, condition은 실험 이름).
# 다시 실행할 때: 그 실험의 게이트 파일이 있으면 아무것도 하지 않고 멈춘다. 없으면 run_final_cv.py의 규칙대로 이어 간다
#   (끝난 쌍은 건너뛰고 끊긴 쌍은 last.pt에서 이어 가며, 실패 기록이 있으면 시작하지 않고 종료 코드 3).
set -euo pipefail
SCRIPT_NAME=train_e3.sh
source "$(dirname "${BASH_SOURCE[0]}")/../remote/common.sh"

[ "$#" -eq 1 ] || die "사용법: bash scripts/e3/train_e3.sh <e3_l|e3_w|e3_t> (보통 bash scripts/remote/launch.sh <실험>으로 돌린다)"
EXP=$1
e3_inputs "$EXP" || die "실험 ${EXP}를 모른다 ($E3_EXPERIMENTS 가운데 하나)"
[ ! -e "$E3_GATE" ] || die "${E3_GATE}가 이미 있다 ($EXP 5쌍이 모두 complete로 끝났다). 다시 돌리지 않는다"
require_no_eval_inputs
instance_ready "$E3_CONFIG"
e3_train_cache
export RUNS_DIR=$RUNS_FINAL_DIR
mkdir -p "$RUNS_DIR" "$EXPORT_DIR"
start_log "$EXP"
failure_summary_at_exit "$RUNS_DIR"
e3_disk_check "$EXP"
build_record_args
say "실험 $EXP, 커밋 $COMMIT, 설정 $E3_CONFIG, run group $EXP, RUNS_DIR $RUNS_DIR, 학습 캐시 $E3_TRAIN_ENV=${!E3_TRAIN_ENV}, HF_WEIGHTS_DIR $HF_WEIGHTS_DIR, 내보내기 $EXPORT_DIR"
say "기록: $(quote_args "${RECORD_ARGS[@]}")"
PY=(uv run --frozen python)

run_step "단계 1 preflight" "0" "${PY[@]}" scripts/preflight.py --config "$E3_CONFIG"
pytest_step

E3_ARGS=(scripts/run_final_cv.py --run-group "$EXP" --devices "$DEVICE_A" "$DEVICE_B" --config "$E3_CONFIG"
         --export-dir "$EXPORT_DIR" "${RECORD_ARGS[@]}" --require-record "$REQUIRED_RECORD")
run_step "단계 3 dry-run" "0" "${PY[@]}" "${E3_ARGS[@]}" --dry-run
run_step "단계 4 Final CV" "0 2 3" "${PY[@]}" "${E3_ARGS[@]}"
FINAL_CV_CODE=$STEP_CODE

# 단계 5. 상태 요약과 게이트
STATUS_FILE=$RUNS_DIR/$EXP/final_cv_status.json
ATTEMPT_FILE=$LOG_DIR/${EXP}_attempt_$(utc_stamp).json
GATE_CODE=0
write_final_gate "$STATUS_FILE" "$FINAL_CV_CODE" "$COMMIT" "$ATTEMPT_FILE" "$E3_GATE" "$GATE_FORMAT" "$LOG_FILE" \
  "$REQUIRED_RECORD" "$EXP" "$E3_CONFIG" "$EXP" "design.md 14절 E3: 5쌍 10회 모두 정상 종료" || GATE_CODE=$?
if [ "$GATE_CODE" -ne 0 ] || [ "$FINAL_CV_CODE" -ne 0 ]; then
  die "$EXP 5쌍이 모두 complete로 끝나지 않았다 (run_final_cv 종료 코드 $FINAL_CV_CODE). 게이트 파일을 쓰지 않았다. 평가하지 않는다. 위의 멈춘 이유를 확인한다. 쌍 실패나 시간 상한(종료 코드 3)이면 다시 돌리지 않는다"
fi
for z in "$EXPORT_DIR"/final_cv_"$EXP"_*.zip; do  # 이 실험에서 내보낸 zip (이름, 크기, sha256)
  [ -e "$z" ] || continue
  printf '  %s: %s bytes sha256 %s\n' "$(basename "$z")" "$(wc -c < "$z" | tr -d ' ')" "$(sha256_of "$z")"
done
say "끝: $EXP 5쌍이 모두 complete다. 게이트 $E3_GATE. 다음: 남은 E3 실험을 학습한다 ($E3_EXPERIMENTS). 세 실험을 모두 학습한 뒤 Mac에서 scripts/e3/push_e3_eval.sh, 인스턴스에서 launch.sh ${E3_EVAL_JOB_PREFIX}<실험>"
