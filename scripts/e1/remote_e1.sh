#!/usr/bin/env bash
# 추가 실험 E1(docs/design.md 13.1)의 학습 15회(모델 A, 5 fold x 3 seed, configs/e1_p1.yaml)를 인스턴스의 GPU 2개에서 한 장에
# 한 회씩 함께 돌리고, 15회가 모두 complete로 끝나면 E1 게이트 파일을 쓴다.
#
# 어디서: 인스턴스의 동결 커밋 저장소 폴더 /workspace/repo_<12>/의 루트. setup.sh 뒤에 반드시 tmux 안에서 돌린다.
# 사용법: cd /workspace/repo_<12> && bash scripts/remote/launch.sh e1 (세션 tone_e1, 작업 상태 파일 /workspace/logs/job_e1_<UTC>.json)
#   (직접: bash scripts/e1/remote_e1.sh). scripts/remote/의 파일 목록과 작업 목록(JOBS)은 테스트로 고정되어 있어 이 스크립트는
#   scripts/e1/에 두고 common.sh의 EXTRA_JOBS와 job_command로 launch.sh에 붙였다.
# 환경: RUNS_DIR=/workspace/runs (run group e1_p1), LOGMEL_CACHE_DIR=/workspace/inputs/logmel. MELD와 RAVDESS는 쓰지 않는다
#   (MELD 캐시 폴더나 환경변수가 있으면 시작하지 않는다). 출력은 /workspace/logs/e1_<UTC>.log, 조각별 출력은
#   /workspace/logs/e1_<UTC>_shard1.log, _shard2.log에도 쓴다.
# 입력: E1 batch plan(manifests/batch_plans_e1/)과 E1 정규화 통계(outputs/stage1/e1/)는 커밋에 들어 있다. preflight가 plan을
#   다시 계산해 바이트 단위로 대조하고 통계와 캐시를 대조한다.
# 단계
#   1 preflight (--config configs/e1_p1.yaml)  2 pytest (pytest_step, 뒤에 작업 트리 확인)
#   3 run_final_cv.py --models A --dry-run (15회 전체 계획, 종료 코드 0이 아니면 멈춘다)
#   4 조각 두 개를 함께: run_final_cv.py --models A --shard 1/2 --devices cuda:0, --shard 2/2 --devices cuda:1.
#     조각마다 계획의 단위를 번갈아 맡는다 (8회, 7회). 끝난 단위는 건너뛰고 끊긴 단위는 last.pt에서 이어 간다. 다른 조각의
#     단위에 실패 기록이 생기면 다음 단위를 시작하지 않는다. 두 조각의 종료 코드는 0, 2, 3 가운데 하나여야 한다.
#     멈추기: tmux attach -t tone_e1 뒤 Ctrl-C. 이 스크립트가 두 조각의 프로세스 그룹에 SIGINT를 넘기고 끝나기를 기다린다.
#   5 합치기: 두 조각이 모두 0이면 조각 없이 run_final_cv.py --models A --devices cuda:0을 한 번 더 돌린다. 15회가 모두
#     complete면 아무것도 학습하지 않고 final_cv_status.json을 쓴다 (종료 코드 0).
#   6 게이트: 이번 시도의 판정을 /workspace/logs/e1_p1_attempt_<UTC>.json에 새로 쓴다. 통과(합치기 종료 코드 0, 상태 파일의
#     all_complete true와 종료 코드 0, dry-run 아님, 모델 A만, 조각 없음, --require-record container_image)면
#     /workspace/logs/e1_p1_gate.json을 한 번 쓴다 (형식은 본 실행 게이트와 같고 condition은 e1).
# 다시 실행할 때: 게이트 파일이 있으면 아무것도 하지 않고 멈춘다. 없으면 run_final_cv.py의 규칙대로 이어 간다.
set -euo pipefail
SCRIPT_NAME=remote_e1.sh
source "$(dirname "${BASH_SOURCE[0]}")/../remote/common.sh"

[ "$#" -eq 0 ] || die "사용법: bash scripts/e1/remote_e1.sh (보통 bash scripts/remote/launch.sh e1로 돌린다)"
[ ! -e "$E1_GATE" ] || die "${E1_GATE}가 이미 있다 (E1 15회가 모두 complete로 끝났다). 다시 돌리지 않는다"
require_no_meld
instance_ready "$E1_CONFIG"
export RUNS_DIR=$RUNS_FINAL_DIR
mkdir -p "$RUNS_DIR" "$EXPORT_DIR"
start_log e1
failure_summary_at_exit "$RUNS_DIR"
build_record_args
say "커밋 $COMMIT, 설정 $E1_CONFIG, run group $E1_RUN_GROUP, RUNS_DIR $RUNS_DIR, LOGMEL_CACHE_DIR $LOGMEL_CACHE_DIR, 내보내기 $EXPORT_DIR"
say "기록: $(quote_args "${RECORD_ARGS[@]}")"
PY=(uv run --frozen python)

run_step "단계 1 preflight" "0" "${PY[@]}" scripts/preflight.py --config "$E1_CONFIG"
pytest_step

E1_ARGS=(scripts/run_final_cv.py --run-group "$E1_RUN_GROUP" --models A --config "$E1_CONFIG"
         --export-dir "$EXPORT_DIR" "${RECORD_ARGS[@]}" --require-record "$REQUIRED_RECORD")
run_step "단계 3 dry-run" "0" "${PY[@]}" "${E1_ARGS[@]}" --devices "$DEVICE_A" --dry-run

# 단계 4. 조각 두 개를 GPU마다 하나씩 함께 돌린다
SHARD_LOG_1=${LOG_FILE%.log}_shard1.log
SHARD_LOG_2=${LOG_FILE%.log}_shard2.log
(set -C; : > "$SHARD_LOG_1"; : > "$SHARD_LOG_2") 2>/dev/null || die "조각 로그 파일이 이미 있다 ($SHARD_LOG_1)"
printf '===== 단계 4 조각 1/2 (%s), 2/2 (%s) =====\n' "$DEVICE_A" "$DEVICE_B"
printf '$ %s --devices %s --shard 1/2\n$ %s --devices %s --shard 2/2\n' "$(quote_args "${PY[@]}" "${E1_ARGS[@]}")" \
  "$DEVICE_A" "$(quote_args "${PY[@]}" "${E1_ARGS[@]}")" "$DEVICE_B"
say "조각 출력: $SHARD_LOG_1, $SHARD_LOG_2 (보기: tail -f)"
PID_1=""
PID_2=""
stop_shards() {  # INT, TERM을 받으면 두 조각의 프로세스 그룹에 SIGINT를 넘긴다 (run_final_cv.py가 받아 정리하고 끝난다)
  say "신호를 받았다. 두 조각에 SIGINT를 넘기고 끝나기를 기다린다"
  local pid
  for pid in "$PID_1" "$PID_2"; do
    [ -z "$pid" ] || kill -INT -- "-$pid" 2>/dev/null || true
  done
}
wait_shard() {  # wait_shard pid: 신호로 wait가 끊겨도 그 조각이 끝날 때까지 기다린다. 종료 코드를 WAIT_CODE에 둔다
  local c=0
  wait "$1" || c=$?
  while kill -0 "$1" 2>/dev/null; do
    c=0
    wait "$1" || c=$?
  done
  WAIT_CODE=$c
}
trap stop_shards INT TERM
T4=$SECONDS
set -m  # 조각마다 프로세스 그룹을 따로 둔다. job control이 꺼진 셸의 백그라운드 명령은 SIGINT를 무시해 Ctrl-C로 멈출 수 없다
"${PY[@]}" "${E1_ARGS[@]}" --devices "$DEVICE_A" --shard 1/2 < /dev/null >> "$SHARD_LOG_1" 2>&1 &
PID_1=$!
"${PY[@]}" "${E1_ARGS[@]}" --devices "$DEVICE_B" --shard 2/2 < /dev/null >> "$SHARD_LOG_2" 2>&1 &
PID_2=$!
set +m
wait_shard "$PID_1"
CODE_1=$WAIT_CODE
wait_shard "$PID_2"
CODE_2=$WAIT_CODE
trap - INT TERM
for k in 1 2; do
  log_var=SHARD_LOG_$k
  code_var=CODE_$k
  printf -- '----- 단계 4 조각 %s/2: 종료 코드 %s, %s초. 출력 끝 5줄 -----\n' "$k" "${!code_var}" "$((SECONDS - T4))"
  tail -n 5 "${!log_var}"
  printf '%s\t%s\t%s\n' "$(utc_now)" "단계 4 조각 $k/2" "${!code_var}" >> "$STEPS_FILE"
done
for c in "$CODE_1" "$CODE_2"; do
  case " 0 2 3 " in
    *" $c "*) ;;
    *) die "단계 4: 조각 종료 코드 $CODE_1, $CODE_2 (기대 0, 2, 3). 조각 출력에서 원인을 확인한다. 뒤 단계는 돌지 않는다" ;;
  esac
done
[ "$CODE_1" -eq 0 ] && [ "$CODE_2" -eq 0 ] \
  || die "단계 4: 조각 종료 코드 $CODE_1, $CODE_2. 15회가 모두 complete로 끝나지 않았다. 게이트 파일을 쓰지 않았다. 조각 출력과 상태 파일 $RUNS_DIR/$E1_RUN_GROUP/final_cv_status_shard<K>of2.json의 멈춘 이유를 확인한다. 실패(종료 코드 3)면 다시 돌리지 않는다"

run_step "단계 5 합치기" "0 2 3" "${PY[@]}" "${E1_ARGS[@]}" --devices "$DEVICE_A"
MERGE_CODE=$STEP_CODE

# 단계 6. 상태 요약과 게이트
STATUS_FILE=$RUNS_DIR/$E1_RUN_GROUP/final_cv_status.json
ATTEMPT_FILE=$LOG_DIR/${E1_RUN_GROUP}_attempt_$(utc_stamp).json
GATE_CODE=0
"${PY[@]}" - "$STATUS_FILE" "$MERGE_CODE" "$COMMIT" "$ATTEMPT_FILE" "$E1_GATE" "$GATE_FORMAT" "$LOG_FILE" \
  "$REQUIRED_RECORD" "$E1_CONFIG" "$E1_RUN_GROUP" <<'PY' || GATE_CODE=$?
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

status_path, code, commit, attempt_path, gate_path, fmt, log_file, required, config, group = sys.argv[1:11]
code = int(code)
status = json.loads(Path(status_path).read_text(encoding="utf-8")) if Path(status_path).is_file() else {}
inv = status.get("invocation") or {}
check = (status.get("environment") or {}).get("check") or {}
print(f"상태 파일 {status_path}")
print("  단위별 상태: " + ", ".join(f"{k} {v}" for k, v in (status.get("counts") or {}).items() if v))
print(f"  all_complete {status.get('all_complete')}, 종료 코드 {inv.get('exit_code')}, 모델 {inv.get('models')}, "
      f"조각 {inv.get('shard')}")
print(f"  환경 대조: {'모두 같다' if check.get('ok') else '다르다'}")
for line in check.get("problems") or []:
    print(f"    - {line}")
if inv.get("stop"):
    s = inv["stop"]
    print(f"  멈춘 이유: {s.get('reason')} (단위 {s.get('pair')}) {s.get('detail') or ''}")
passed = (code == 0 and status.get("all_complete") is True and inv.get("exit_code") == 0
          and inv.get("dry_run") is False and inv.get("required_records") == [required]
          and inv.get("models") == ["A"] and "shard" not in inv)
obj = {"format": fmt, "condition": "e1", "config": config, "run_group": group, "passed": passed,
       "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "commit": commit, "run_final_cv_exit_code": code, "all_complete": status.get("all_complete"),
       "invocation_exit_code": inv.get("exit_code"), "dry_run": inv.get("dry_run"), "models": inv.get("models"),
       "required_records": inv.get("required_records"), "counts": status.get("counts"),
       "environment_values": check.get("values"), "status_file": status_path,
       "status_sha256": hashlib.sha256(Path(status_path).read_bytes()).hexdigest() if Path(status_path).is_file() else None,
       "log_file": log_file,
       "rule": "합치기 run_final_cv 종료 코드 0, 상태 파일 all_complete true, 그 실행의 종료 코드 0, dry-run 아님, 모델 A만, "
               "조각 없음, --require-record container_image (design.md 13.1: E1 15회 모두 정상 종료). 통과일 때만 게이트 "
               "파일을 한 번 쓴다"}
data = json.dumps(obj, ensure_ascii=False, indent=1) + "\n"
with open(attempt_path, "x", encoding="utf-8") as fp:
    fp.write(data)
print(f"이번 시도의 판정 {attempt_path}: {'통과' if passed else '통과 아님'}")
if not passed:
    sys.exit(1)
with open(gate_path, "x", encoding="utf-8") as fp:
    fp.write(data)
print(f"게이트 파일 {gate_path}")
PY
if [ "$GATE_CODE" -ne 0 ] || [ "$MERGE_CODE" -ne 0 ]; then
  die "E1 15회가 모두 complete로 끝나지 않았다 (합치기 종료 코드 $MERGE_CODE). 게이트 파일을 쓰지 않았다. 위의 멈춘 이유를 확인한다"
fi
for z in "$EXPORT_DIR"/final_cv_"$E1_RUN_GROUP"_*.zip; do  # E1에서 내보낸 zip (이름, 크기, sha256)
  [ -e "$z" ] || continue
  printf '  %s: %s bytes sha256 %s\n' "$(basename "$z")" "$(wc -c < "$z" | tr -d ' ')" "$(sha256_of "$z")"
done
say "끝: E1 15회가 모두 complete다. 게이트 $E1_GATE. 다음: scripts/eval_e1.py로 평가한다 (인스턴스 또는 fetch_results.sh 뒤 Mac, docs/runbook.md)"
