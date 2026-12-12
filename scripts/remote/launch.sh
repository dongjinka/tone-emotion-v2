#!/usr/bin/env bash
# 인스턴스 쪽 작업(pilot.sh, final_cv.sh p1, final_cv.sh p2, evaluate.sh, 추가 실험 scripts/e1/remote_e1.sh,
# scripts/e3/train_e3.sh, scripts/e3/eval_e3.sh)을 이름이 정해진 tmux 세션에서 돌리고 작업 상태 파일을 남긴다.
#
# 어디서: 인스턴스의 그 작업을 돌릴 커밋 폴더 /workspace/repo_<12>/의 루트 (setup.sh 뒤). Mac에서 ssh 한 줄로 불러도 된다:
#   ssh -p PORT root@HOST 'cd /workspace/repo_<12> && bash scripts/remote/launch.sh pilot'. ssh는 바로 끝나고 작업은 tmux에서
#   돈다 (ssh가 끊겨도 작업은 계속 돈다). 상태는 Mac에서 scripts/remote/status.sh로 본다.
# 사용법: bash scripts/remote/launch.sh <pilot|final_p1|final_p2|evaluate|e1|e3_l|e3_w|e3_t|eval_e3_l|eval_e3_w|eval_e3_t>
#   작업과 스크립트 (common.sh의 job_command): pilot은 pilot.sh, final_p1은 final_cv.sh p1, final_p2는 final_cv.sh p2,
#   evaluate는 evaluate.sh. 순서는 pilot, final_p1, final_p2, (Mac에서 push_meld.sh), evaluate다 (design.md 10절).
#   추가 실험 작업(common.sh의 EXTRA_JOBS): e1은 scripts/e1/remote_e1.sh (design.md 13.1, 세션 tone_e1). E3(design.md 14절)
#   e3_l, e3_w, e3_t는 scripts/e3/train_e3.sh <실험> (세션 tone_<실험>), eval_e3_l, eval_e3_w, eval_e3_t는
#   scripts/e3/eval_e3.sh <실험> (세션 tone_eval_<실험>). 같은 규칙으로 돈다.
#   세션 이름은 tone_<작업> (tone_pilot, tone_final_p1, tone_final_p2, tone_evaluate). 다시 붙기: tmux attach -t tone_<작업>
#   작업 스크립트의 출력은 지금처럼 /workspace/logs/<작업>_<UTC>.log와 단계 기록 <작업>_<UTC>_steps.tsv에도 남는다.
# 시작하지 않는 경우 (상태 파일도 쓰지 않는다)
#   작업 이름이 위 가운데 하나가 아니다, 저장소 루트(/workspace/repo_<HEAD 12자리>)가 아니다, tmux가 없다,
#   작업 세션(tone_<작업>) 가운데 하나라도 이미 있다 (작업은 한 번에 하나만 돈다),
#   학습, 평가, 작업 스크립트 프로세스가 돌고 있다 (src.train, src.evaluate, run_pair.py, run_final_cv.py, eval_ravdess.py,
#   scripts/remote/의 setup.sh, pilot.sh, final_cv.sh, evaluate.sh, scripts/e1/remote_e1.sh, scripts/e3/train_e3.sh,
#   scripts/e3/eval_e3.sh. ps 없이 /proc를 읽는다).
# 작업 상태 파일 /workspace/logs/job_<작업>_<UTC>.json (형식 tone_emotion_remote_job_v1, 한 줄에 키 하나)
#   시작할 때 새 파일로 쓴다: job, script(스크립트와 인자), commit(HEAD), repo, tmux_session, state_file,
#   status "running", started_at.
#   작업 스크립트가 끝나면(멈춤 포함) tmux 안의 실행기가 status "finished", exit_code(작업 스크립트의 종료 코드), ended_at,
#   signal(실행기가 받은 신호 HUP, INT, TERM. 없으면 null)을 담아 임시 파일에 쓴 뒤 mv로 바꾼다 (원자적 갱신).
#   tmux 세션을 띄우지 못하면 status "launch_failed". 상태가 running인데 세션이 없으면 실행기가 기록 없이 끝난 것이다
#   (인스턴스 재시작, 세션 강제 종료 등). status.sh가 그렇게 알려 준다.
#   세션 안에서 sleep으로 버티지 않는다: 작업이 끝나면 세션이 닫히고, 종료 코드는 상태 파일에 남는다.
# 멈추기: tmux attach -t tone_<작업> 뒤 Ctrl-C (작업 스크립트와 학습 프로세스가 함께 INT를 받고, 실행기는 기다렸다가
#   종료 코드와 신호 INT를 남긴다). tmux kill-session은 실행기에 HUP을 보내지만 작업 프로세스는 계속 돌 수 있다
#   (이 Mac의 tmux에서 확인했다). 그때 실행기는 작업이 실제로 끝날 때까지 기다렸다가 기록한다.
# 내부용: tmux 안에서는 launch.sh가 스스로 "__run <작업> <상태 파일>"로 불린다 (실행기). 직접 부르지 않는다.
# 이 스크립트는 학습과 평가의 인자, 환경변수, 판정을 바꾸지 않는다. 작업 스크립트를 job_command의 인자로 bash로 부른다.
set -euo pipefail
SCRIPT_NAME=launch.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

USAGE="사용법: bash scripts/remote/launch.sh <$(printf '%s' "$JOBS $EXTRA_JOBS" | tr ' ' '|')>"

valid_job() {
  case " $JOBS $EXTRA_JOBS " in
    *" $1 "*) job_command "$1" && return 0 ;;
  esac
  return 1
}

# ---------- 실행기 (tmux 안) ----------
if [ "${1:-}" = __run ]; then
  [ "$#" -eq 3 ] || die "내부용 __run의 인자가 다르다"
  JOB=$2
  STATE=$3
  valid_job "$JOB" || die "작업 이름 ${JOB}를 모른다"
  JOB_SCRIPT=${JOB_CMD[*]}
  [ -n "${TMUX:-}" ] || die "__run은 launch.sh가 tmux 안에서 부른다. 직접 돌리지 않는다"
  require_repo_root
  SESSION=$JOB_SESSION_PREFIX$JOB
  [ -f "$STATE" ] || die "상태 파일 ${STATE}가 없다"
  [ "$(job_field "$STATE" job)" = "$JOB" ] && [ "$(job_field "$STATE" status)" = running ] \
    && [ "$(job_field "$STATE" commit)" = "$COMMIT" ] && [ "$(job_field "$STATE" state_file)" = "$STATE" ] \
    || die "상태 파일 ${STATE}가 이 커밋의 $JOB running 기록이 아니다"
  STARTED_AT=$(job_field "$STATE" started_at)
  SIGNAL=""
  trap 'SIGNAL=HUP' HUP   # 신호를 받아도 작업 스크립트가 끝날 때까지 기다렸다가 종료 코드를 남긴다
  trap 'SIGNAL=INT' INT
  trap 'SIGNAL=TERM' TERM
  CODE=0
  bash "${JOB_CMD[@]}" || CODE=$?
  if ! write_job_state finished "$CODE" "$SIGNAL" "$(utc_now)"; then
    printf '[%s] 멈춤: 상태 파일 %s을 갱신하지 못했다 (작업 종료 코드 %s)\n' "$SCRIPT_NAME" "$STATE" "$CODE" >&2 || true
    exit 1
  fi
  # 세션이 닫혔으면(HUP) 화면에 쓰지 못할 수 있다. 상태 파일은 이미 썼다
  say "끝: $JOB 종료 코드 $CODE${SIGNAL:+ (신호 $SIGNAL)}. 상태 파일 $STATE. 이 세션은 닫힌다" || true
  exit "$CODE"
fi

# ---------- 시작 ----------
[ "$#" -eq 1 ] || die "$USAGE"
JOB=$1
valid_job "$JOB" || die "작업 이름 ${JOB}를 모른다. $USAGE"
JOB_SCRIPT=${JOB_CMD[*]}
require_repo_root
command -v tmux >/dev/null 2>&1 || die "tmux가 없다 (setup.sh가 apt로 설치한다)"
SESSION=$JOB_SESSION_PREFIX$JOB
for j in $JOBS $EXTRA_JOBS; do
  if tmux has-session -t "=$JOB_SESSION_PREFIX$j" 2>/dev/null; then
    die "tmux 세션 $JOB_SESSION_PREFIX${j}가 이미 있다. 작업은 한 번에 하나만 돌린다. 시작하지 않았다 (보기: tmux attach -t $JOB_SESSION_PREFIX$j)"
  fi
done
PROCS=$(list_job_procs "$PROC_DIR") || die "${PROC_DIR}를 읽지 못해 돌고 있는 작업을 확인할 수 없다. 시작하지 않았다"
[ -z "$PROCS" ] || die "학습, 평가, 작업 스크립트 프로세스가 돌고 있다. 시작하지 않았다:
$PROCS"

mkdir -p "$LOG_DIR"
PREV=$(latest_match "$LOG_DIR"/job_"$JOB"_*.json)
if [ -n "$PREV" ] && [ "$(job_field "$PREV" status)" = running ]; then
  warn "이전 상태 파일 ${PREV}는 running인데 세션이 없다 (실행기가 기록 없이 끝났다). 그대로 두고 새로 시작한다"
fi
STAMP=$(utc_stamp)
STATE=$LOG_DIR/job_${JOB}_$STAMP.json
n=1
while [ -e "$STATE" ]; do  # 같은 초에 두 번 시작했으면 _2, _3 (기존 파일을 쓰지 않는다)
  n=$((n + 1))
  STATE=$LOG_DIR/job_${JOB}_${STAMP}_$n.json
done
STARTED_AT=$(utc_now)
write_job_state running "" "" "" || die "상태 파일 ${STATE}를 쓰지 못했다"
CMD=$(quote_args bash "$REPO_ROOT/scripts/remote/launch.sh" __run "$JOB" "$STATE")
if ! tmux new-session -d -s "$SESSION" -c "$REPO_ROOT" "$CMD"; then
  write_job_state launch_failed "" "" "$(utc_now)" || true
  die "tmux 세션 ${SESSION}를 띄우지 못했다. 상태 파일 $STATE (launch_failed)"
fi
say "시작했다: $JOB ($JOB_SCRIPT), 커밋 $COMMIT, tmux 세션 $SESSION"
say "상태 파일 $STATE"
if tmux has-session -t "=$SESSION" 2>/dev/null; then
  say "돌고 있다. 다시 붙기: tmux attach -t $SESSION (떼기: Ctrl-b d). Mac에서 보기: scripts/remote/status.sh \"<ssh 대상>\""
else
  say "세션이 이미 끝났다: 상태 $(job_field "$STATE" status), 종료 코드 $(job_field "$STATE" exit_code). 출력은 $LOG_DIR/${JOB}_<UTC>.log"
fi
