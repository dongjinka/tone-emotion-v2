#!/usr/bin/env bash
# GPU Pilot (design.md 10절 단계 3)을 인스턴스에서 돌린다: fold 0, seed 2026, P1의 A와 B를 설정의 epoch(20) 끝까지.
#
# 어디서: 인스턴스의 Pilot 커밋 저장소 폴더 /workspace/repo_<12>/의 루트. setup.sh 뒤에 tmux 안에서 돌린다
#   (ssh가 끊겨도 계속 돈다. launch.sh가 tmux 세션 tone_pilot에서 돌리고 종료 코드를 작업 상태 파일에 남긴다).
# 사용법: cd /workspace/repo_<12> && bash scripts/remote/launch.sh pilot (직접: bash scripts/remote/pilot.sh)
# 환경: RUNS_DIR=/workspace/runs_pilot, LOGMEL_CACHE_DIR=/workspace/inputs/logmel. MELD 캐시는 넘기지 않는다
#   (/workspace/inputs/meld_logmel이 있으면 시작하지 않는다). 출력은 /workspace/logs/pilot_<UTC>.log에도 쓴다.
# 설정: 설정을 읽는 모든 단계(preflight, run_pair.py, verify_checkpoint.py, summarize_pilot.py)에 P1 설정
#   (common.sh의 condition_config p1, configs/v2_p1.yaml)을 --config로 준다. run group은 pilot_p1이다.
# 단계
#   1 preflight  2 pytest(-o faulthandler_timeout=300, test_cuda* 통과, 뒤에 작업 트리 확인)
#   3 Pilot: run_pair.py로 GPU 0에서 A, GPU 1에서 B를 설정의 epoch 끝까지 (--stop-after-epoch 없음)
#   4 best 체크포인트 재평가 (A, B)  5 Pilot 보고서 (종료 코드 0과 1을 받는다. 통과 판정은 사람이 보고서로 한다)
#   6 RUNS_DIR을 /workspace/export/runs_pilot_<UTC>.zip으로 묶는다
# 통과 조건(design.md 10절): 오류 없음, 손실 유한, train 손실 감소, 체크포인트 재평가 일치, epoch 시간 측정.
#   A와 B의 val 점수는 비교하지 않는다 (summarize_pilot.py도 비교하지 않는다).
# 모든 학습 명령(run_pair.py)에 --record container_image=...와 드라이버, 인스턴스 기록을 붙인다.
# 단계마다 종료 코드를 /workspace/logs/pilot_<UTC>_steps.tsv에 남기고, 기대와 다르면 멈춘다. 아무것도 지우지 않는다.
# 끝나거나 멈추면 이번 실행에서 생긴 failure.json과 pair_result.json을 요약해 출력한다 (common.sh의 실패 요약).
# 단계 6의 zip은 임시 이름(.<이름>.partial)에 다 쓴 뒤 이름을 바꾼다 (pull_exports.sh가 쓰는 중인 zip을 가져가지 않는다).
set -euo pipefail
SCRIPT_NAME=pilot.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

PILOT_CONFIG=$(condition_config "$PILOT_CONDITION") || die "Pilot 조건 ${PILOT_CONDITION}의 설정 파일을 모른다"
require_no_meld
instance_ready "$PILOT_CONFIG"
export RUNS_DIR=$RUNS_PILOT_DIR
mkdir -p "$RUNS_DIR" "$EXPORT_DIR"
start_log pilot
failure_summary_at_exit "$RUNS_DIR"
build_record_args
say "커밋 $COMMIT, 설정 $PILOT_CONFIG, RUNS_DIR $RUNS_DIR, LOGMEL_CACHE_DIR $LOGMEL_CACHE_DIR"
say "기록: $(quote_args "${RECORD_ARGS[@]}")"
PY=(uv run --frozen python)

run_dir() { printf '%s/%s/fold%s_seed%s_%s' "$RUNS_DIR" "$RUN_GROUP_PILOT" "$PILOT_FOLD" "$PILOT_SEED" "$1"; }

stop_if_records_exist() {  # 폴더...: 새로 시작하는 실행의 폴더에 기록이 있으면 멈춘다 (src.train은 기록을 덮어쓰지 않는다)
  local d found=""
  for d in "$@"; do
    if [ -d "$d" ] && [ -n "$(ls -A "$d")" ]; then found="$found $d"; fi
  done
  [ -z "$found" ] || die "이미 기록이 있는 실행 폴더:$found. src.train은 기록을 덮어쓰지 않으므로 시작하지 않았다. 이 스크립트는 폴더를 지우지 않는다"
}

# 단계 1, 2
run_step "단계 1 preflight" "0" "${PY[@]}" scripts/preflight.py --config "$PILOT_CONFIG"
pytest_step

# 단계 3. A와 B를 함께 (GPU 0에서 A, GPU 1에서 B), 설정의 epoch 끝까지
PILOT_A=$(run_dir A)
PILOT_B=$(run_dir B)
stop_if_records_exist "$PILOT_A" "$PILOT_B"
run_step "단계 3 Pilot" "0" "${PY[@]}" scripts/run_pair.py --fold "$PILOT_FOLD" --seed "$PILOT_SEED" \
  --run-group "$RUN_GROUP_PILOT" --devices "$DEVICE_A" "$DEVICE_B" --config "$PILOT_CONFIG" "${RECORD_ARGS[@]}"

# 단계 4. best 체크포인트 재평가
run_step "단계 4 체크포인트 확인 A" "0" "${PY[@]}" scripts/verify_checkpoint.py "$PILOT_A" --config "$PILOT_CONFIG"
run_step "단계 4 체크포인트 확인 B" "0" "${PY[@]}" scripts/verify_checkpoint.py "$PILOT_B" --config "$PILOT_CONFIG"

# 단계 5. Pilot 보고서 (종료 코드 1은 멈추지 않는다)
REPORT_DIR=$RUNS_DIR/$RUN_GROUP_PILOT/pilot_reports/fold${PILOT_FOLD}_seed${PILOT_SEED}_$(utc_stamp)
run_step "단계 5 Pilot 보고서" "0 1" "${PY[@]}" scripts/summarize_pilot.py "$PILOT_A" "$PILOT_B" --config "$PILOT_CONFIG" \
  --out-dir "$REPORT_DIR"
SUMMARY_CODE=$STEP_CODE
"${PY[@]}" - "$REPORT_DIR/pilot_report.json" "$SUMMARY_CODE" <<'PY'
import json, sys
report = json.loads(open(sys.argv[1], encoding="utf-8").read())
not_passed = [x for x in report["judged"] if x["status"] != "pass"]
if sys.argv[2] == "1":
    print("종료 코드 1: FAIL이나 미확인 항목이 있다. 멈추지 않고 다음 단계로 간다. pass가 아닌 판정:")
    for x in not_passed:
        print(f"  [{x['status']}] {x['id']}: {x['title']}. {x['detail']}")
else:
    print("판정 항목이 모두 pass다")
PY
say "보고서 $REPORT_DIR/pilot_report.txt"

# 단계 6. RUNS_DIR 묶기 (.pt는 압축하지 않고 넣는다)
ZIP_PATH=$EXPORT_DIR/runs_pilot_$(utc_stamp).zip
"${PY[@]}" - "$RUNS_DIR" "$ZIP_PATH" <<'PY'
import hashlib, os, sys, zipfile
from pathlib import Path
runs, zip_path = Path(sys.argv[1]), Path(sys.argv[2])
if zip_path.exists():
    sys.exit(f"{zip_path}가 이미 있다. 덮어쓰지 않는다")
partial = zip_path.with_name(f".{zip_path.name}.{os.getpid()}.partial")
n = 0
with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for p in sorted(runs.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(runs.parent).as_posix(),
                     compress_type=zipfile.ZIP_STORED if p.suffix == ".pt" else zipfile.ZIP_DEFLATED)
            n += 1
if zip_path.exists():
    sys.exit(f"{zip_path}가 쓰는 도중 생겼다. 덮어쓰지 않는다 ({partial}를 남겼다)")
os.rename(partial, zip_path)
h = hashlib.sha256()
with open(zip_path, "rb") as fp:
    for block in iter(lambda: fp.read(1 << 22), b""):
        h.update(block)
print(f"{zip_path}: 파일 {n}개, {zip_path.stat().st_size:,} bytes, sha256 {h.hexdigest()}")
PY
printf '%s\t%s\t%s\n' "$(utc_now)" "단계 6 묶기" 0 >> "$STEPS_FILE"

say "끝. 결과 zip $ZIP_PATH, 출력 기록 $LOG_FILE. Mac에서 pull_exports.sh나 fetch_results.sh로 가져온다"
