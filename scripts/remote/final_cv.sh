#!/usr/bin/env bash
# 본 실행(design.md 10절 단계 4)의 한 조건 15쌍(5 fold x 3 seed, A와 B 30회)을 인스턴스에서 돌리고, 모두 complete로 끝나면
# 그 조건의 게이트 파일을 쓴다.
#
# 어디서: 인스턴스의 동결 커밋 저장소 폴더 /workspace/repo_<12>/의 루트. setup.sh 뒤에 반드시 tmux 안에서 돌린다
#   (15쌍은 오래 걸린다. launch.sh가 tmux 세션 tone_final_p1, tone_final_p2에서 돌리고 종료 코드를 작업 상태 파일에 남긴다).
# 사용법: cd /workspace/repo_<12> && bash scripts/remote/launch.sh final_p1 (끝난 뒤 final_p2)
#   (직접: bash scripts/remote/final_cv.sh p1 또는 p2)
#   끝나거나 멈추면 이번 실행에서 생긴 failure.json, pair_result.json, Final CV 실패 기록을 요약해 출력한다.
# 조건: p1(configs/v2_p1.yaml, run group final_p1), p2(configs/v2_p2.yaml, run group final_p2). common.sh의 condition_config.
#   순서는 P1 30회, 이어서 P2 30회다 (design.md 10절): p2는 P1 게이트(/workspace/logs/final_p1_gate.json)가 통과이고 그
#   커밋이 지금 HEAD와 같을 때만 시작한다.
# 환경: RUNS_DIR=/workspace/runs, LOGMEL_CACHE_DIR=/workspace/inputs/logmel. MELD 캐시는 넘기지 않는다
#   (/workspace/inputs/meld_logmel이 있으면 시작하지 않는다). 출력은 /workspace/logs/final_<조건>_<UTC>.log에도 쓴다.
# 설정: preflight와 run_final_cv.py(dry-run 포함)에 그 조건의 설정 파일을 --config로 준다. run_final_cv.py가 run_pair.py와
#   verify_checkpoint.py에 같은 파일을 넘긴다.
# 단계
#   1 preflight  2 pytest(-o faulthandler_timeout=300, test_cuda* 통과, 뒤에 작업 트리 확인)
#   3 run_final_cv.py --dry-run (종료 코드 0이 아니면 멈춘다)
#   4 run_final_cv.py --run-group final_<조건> --export-dir /workspace/export --record ... --require-record container_image
#     (종료 코드 0, 2, 3을 받고 상태 파일을 요약한다)
#   5 게이트: 이번 시도의 판정을 /workspace/logs/final_<조건>_attempt_<UTC>.json에 새로 쓴다. 통과(run_final_cv 종료 코드 0,
#     상태 파일의 all_complete true와 종료 코드 0, dry-run 아님)면 /workspace/logs/final_<조건>_gate.json을 쓴다.
# 다시 실행할 때 (세션이 끊긴 뒤 등)
#   그 조건의 게이트 파일이 이미 있으면(이미 15쌍이 끝났다) 아무것도 하지 않고 멈춘다. 게이트 파일은 통과일 때 한 번만 쓰고
#   덮어쓰지 않는다. 게이트 파일이 없으면 run_final_cv.py의 규칙대로 이어 간다 (끝난 쌍은 건너뛰고 끊긴 쌍은 last.pt에서
#   이어 가며, 실패 기록이 있으면 시작하지 않고 종료 코드 3). 통과하지 못한 시도는 시도 기록만 남고 게이트 파일은 생기지 않는다.
set -euo pipefail
SCRIPT_NAME=final_cv.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ "$#" -eq 1 ] || die "사용법: bash scripts/remote/final_cv.sh <p1|p2> (보통 launch.sh final_p1, final_p2로 돌린다)"
COND=$1
TRAIN_CONFIG=$(condition_config "$COND") || die "조건 ${COND}를 모른다 ($CONDITIONS 가운데 하나)"
RUN_GROUP=$(final_run_group "$COND")
GATE_FILE=$(gate_file "$COND")
[ ! -e "$GATE_FILE" ] || die "${GATE_FILE}가 이미 있다 ($COND 15쌍이 모두 complete로 끝났다). 다시 돌리지 않는다"
require_no_meld
instance_ready "$TRAIN_CONFIG"
if [ "$COND" = p2 ]; then  # P1 30회 뒤에 P2 (design.md 10절 단계 4)
  P1_GATE=$(gate_file p1)
  [ -f "$P1_GATE" ] || die "${P1_GATE}가 없다. P2는 P1 15쌍이 모두 complete로 끝난 뒤에 돌린다 (launch.sh final_p1 먼저)"
  gate_check "uv run --frozen python" p1 "$COMMIT" < "$P1_GATE" || die "P1 게이트를 통과하지 못했다. P2를 시작하지 않는다"
fi
export RUNS_DIR=$RUNS_FINAL_DIR
mkdir -p "$RUNS_DIR" "$EXPORT_DIR"
start_log "$RUN_GROUP"
failure_summary_at_exit "$RUNS_DIR"
build_record_args
say "조건 $COND, 커밋 $COMMIT, 설정 $TRAIN_CONFIG, run group $RUN_GROUP, RUNS_DIR $RUNS_DIR, LOGMEL_CACHE_DIR $LOGMEL_CACHE_DIR, 내보내기 $EXPORT_DIR"
say "기록: $(quote_args "${RECORD_ARGS[@]}")"
PY=(uv run --frozen python)

run_step "단계 1 preflight" "0" "${PY[@]}" scripts/preflight.py --config "$TRAIN_CONFIG"
pytest_step

FINAL_CV_ARGS=(scripts/run_final_cv.py --run-group "$RUN_GROUP" --devices "$DEVICE_A" "$DEVICE_B"
               --config "$TRAIN_CONFIG" --export-dir "$EXPORT_DIR" "${RECORD_ARGS[@]}"
               --require-record "$REQUIRED_RECORD")
run_step "단계 3 dry-run" "0" "${PY[@]}" "${FINAL_CV_ARGS[@]}" --dry-run
run_step "단계 4 Final CV" "0 2 3" "${PY[@]}" "${FINAL_CV_ARGS[@]}"
FINAL_CV_CODE=$STEP_CODE

# 단계 5. 상태 요약과 게이트
STATUS_FILE=$RUNS_DIR/$RUN_GROUP/final_cv_status.json
ATTEMPT_FILE=$LOG_DIR/${RUN_GROUP}_attempt_$(utc_stamp).json
GATE_CODE=0
"${PY[@]}" - "$STATUS_FILE" "$FINAL_CV_CODE" "$COMMIT" "$ATTEMPT_FILE" "$GATE_FILE" "$GATE_FORMAT" "$LOG_FILE" \
  "$REQUIRED_RECORD" "$COND" "$TRAIN_CONFIG" "$RUN_GROUP" <<'PY' || GATE_CODE=$?
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

status_path, code, commit, attempt_path, gate_path, fmt, log_file, required, cond, config, group = sys.argv[1:12]
code = int(code)
status = json.loads(Path(status_path).read_text(encoding="utf-8")) if Path(status_path).is_file() else {}
inv = status.get("invocation") or {}
check = (status.get("environment") or {}).get("check") or {}
print(f"상태 파일 {status_path}")
print("  쌍별 상태: " + ", ".join(f"{k} {v}" for k, v in (status.get("counts") or {}).items() if v))
print(f"  all_complete {status.get('all_complete')}, 종료 코드 {inv.get('exit_code')}, 한 쌍의 시간 상한 "
      f"{(status.get('config') or {}).get('pair_timeout_seconds')}초 (설정)")
print(f"  환경 대조: {'모두 같다' if check.get('ok') else '다르다'}")
for line in check.get("problems") or []:
    print(f"    - {line}")
if inv.get("stop"):
    s = inv["stop"]
    print(f"  멈춘 이유: {s.get('reason')} (쌍 {s.get('pair')}) {s.get('detail') or ''}")
passed = (code == 0 and status.get("all_complete") is True and inv.get("exit_code") == 0
          and inv.get("dry_run") is False and inv.get("required_records") == [required])
obj = {"format": fmt, "condition": cond, "config": config, "run_group": group, "passed": passed, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
       "commit": commit, "run_final_cv_exit_code": code, "all_complete": status.get("all_complete"),
       "invocation_exit_code": inv.get("exit_code"), "dry_run": inv.get("dry_run"),
       "required_records": inv.get("required_records"), "counts": status.get("counts"),
       "environment_values": check.get("values"), "status_file": status_path,
       "status_sha256": hashlib.sha256(Path(status_path).read_bytes()).hexdigest() if Path(status_path).is_file() else None,
       "log_file": log_file,
       "rule": "run_final_cv 종료 코드 0, 상태 파일 all_complete true, 그 실행의 종료 코드 0, dry-run 아님, 그리고 그 "
               "실행이 --require-record container_image로 돌았다 (design.md 10절 단계 4: 30회 모두 정상 종료). 통과일 때만 "
               "게이트 파일을 한 번 쓴다"}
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
if [ "$GATE_CODE" -ne 0 ] || [ "$FINAL_CV_CODE" -ne 0 ]; then
  die "$COND 15쌍이 모두 complete로 끝나지 않았다 (run_final_cv 종료 코드 $FINAL_CV_CODE). 게이트 파일을 쓰지 않았다. 평가하지 않는다 (design.md 10절). 위의 멈춘 이유를 확인한다. 쌍 실패나 시간 상한(종료 코드 3)이면 다시 돌리지 않는다"
fi
for z in "$EXPORT_DIR"/final_cv_"$RUN_GROUP"_*.zip; do  # 이 조건에서 내보낸 zip (이름, 크기, sha256)
  [ -e "$z" ] || continue
  printf '  %s: %s bytes sha256 %s\n' "$(basename "$z")" "$(wc -c < "$z" | tr -d ' ')" "$(sha256_of "$z")"
done
if [ "$COND" = p1 ]; then
  say "끝: P1 15쌍이 모두 complete다. 게이트 $GATE_FILE. 다음: 인스턴스에서 launch.sh final_p2"
else
  say "끝: P2 15쌍이 모두 complete다. 게이트 $GATE_FILE. 다음: Mac에서 push_meld.sh, 인스턴스에서 launch.sh evaluate"
fi
