#!/usr/bin/env bash
# 인스턴스의 /workspace/export에서 다 쓴 zip만 Mac으로 가져온다. 학습 도중에 여러 번 돌려도 된다. 인스턴스의 파일은 지우지 않는다.
#
# 어디서: Mac. Pilot이나 본 실행(P1, P2)이 도는 동안이나 끝난 뒤 (fetch_results.sh는 인스턴스를 지우기 전에 한 번 전체를
#   가져온다).
# 사용법: scripts/remote/pull_exports.sh "<ssh 대상>" <로컬 폴더> [--watch 초]
#   로컬 폴더: 저장소 밖 (저장소 안이면 .gitignore가 빼는 위치만. fetch_results.sh와 같은 검사). 없으면 만든다.
#   이미 가져온 파일이 있는 같은 폴더를 다시 줘도 된다.
# 하는 일 (ssh 한 번으로 목록을 읽고, 새 파일만 rsync로 가져온다)
#   1. 인스턴스에서 /workspace/export/*.zip 가운데 이름이 영문, 숫자, ".", "_", "-"이고 점으로 시작하지 않는 일반 파일만
#      골라 sha256과 크기를 계산한다. 쓰는 중인 임시 파일(.<이름>.<UTC>.<pid>.partial)은 이름이 점으로 시작하고 .zip으로
#      끝나지 않아 빠진다 (run_final_cv.py, pilot.sh, evaluate.sh는 다 쓴 뒤 이름을 바꾼다. 같은 이름을 다시 쓰지 않는다).
#   2. 로컬에 같은 이름이 있으면: sha256이 같으면 건너뛰고, 다르면 덮어쓰지 않고 멈춘다 (종료 코드 1).
#      없으면 rsync --ignore-existing으로 가져와 로컬 sha256을 인스턴스 값과 대조한다. 다르면 멈춘다 (파일은 그대로 둔다).
#   3. 대조를 통과한 파일은 <로컬 폴더>/pulled_exports.sha256(sha256sum 형식)에 한 줄씩 덧붙인다 (이미 있는 줄은 다시 쓰지
#      않는다). 확인: cd <로컬 폴더> && shasum -a 256 -c pulled_exports.sha256
# --watch 초: 그 간격으로 되풀이한다. 본 실행 작업(final_p1, final_p2와 E3 학습 e3_l, e3_w, e3_t)의 최신 상태 파일
#   (launch.sh가 쓴 job_<작업>_<UTC>.json) 가운데 running이 없고, 게이트 파일(/workspace/logs/<작업>_gate.json)이 있거나
#   상태가 finished(또는 launch_failed)인 것이 하나라도 있으면 한 번 더 가져오고 끝낸다. 그래서 본 실행 작업을 시작한 뒤에
#   돌린다 (final_p1이 끝나면 끝난다. final_p2를 시작한 뒤 다시 돌린다. E3도 실험마다 같다).
#   ssh나 rsync가 실패한 주기는 알리고 다음 주기에 다시 시도한다 (멈추지 않는다). 끝내려면 Ctrl-C.
# ssh: 묻지 않고 실패하는 옵션과 시간 상한을 붙인다 (common.sh의 SSH_POLL_OPTS).
# 종료 코드
#   0   가져오기를 마쳤다 (--watch는 끝 조건을 본 뒤 한 번 더 가져왔다)
#   1   사용법 오류, 로컬 폴더 문제, 로컬 파일과 인스턴스 파일의 sha256이 다르다 (덮어쓰지 않았다)
#   75  --watch 없이 돌렸는데 ssh나 rsync가 실패했다 (원격 상태 미확인. 원격 작업과는 상관없다. 다시 돌린다)
set -euo pipefail
SCRIPT_NAME=pull_exports.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

USAGE='사용법: scripts/remote/pull_exports.sh "<ssh 대상>" <로컬 폴더> [--watch 초]'
WATCH=""
if [ "$#" -eq 4 ] && [ "$3" = --watch ]; then
  case "$4" in
    ''|*[!0-9]*) die "--watch 값은 양의 정수(초)다: $4" ;;
  esac
  [ "$4" -gt 0 ] || die "--watch 값은 양의 정수(초)다: $4"
  WATCH=$4
elif [ "$#" -ne 2 ]; then
  die "$USAGE"
fi
parse_ssh_target "$1"
use_poll_ssh
resolve_local_dest "$2"
DEST=$LOCAL_DEST
[ ! -e "$DEST" ] || [ -d "$DEST" ] || die "${DEST}가 폴더가 아니다"
mkdir -p "$DEST"
LEDGER=$DEST/$PULL_LEDGER
NL=$'\n'

remote_list() {  # 원격에서 도는 스크립트: 조건별 게이트, 본 실행 작업 상태, 다 쓴 zip의 sha256과 크기. 읽기만 한다
  declare -f latest_match job_field
  cat <<'EOF'
set -uo pipefail
export LC_COLLATE=C
export_dir=$1 logs=$2 end_mark=$3 groups=$4
for g in $groups; do
  if [ -f "$logs/${g}_gate.json" ]; then printf 'gate\t%s\tpresent\n' "$g"; else printf 'gate\t%s\tabsent\n' "$g"; fi
  f=$(latest_match "$logs"/job_"$g"_*.json)
  if [ -n "$f" ]; then
    printf 'final_job\t%s\t%s\t%s\n' "$g" "$(job_field "$f" status)" "${f##*/}"
  else
    printf 'final_job\t%s\tnone\t-\n' "$g"
  fi
done
if [ -d "$export_dir" ]; then
  for z in "$export_dir"/*.zip; do
    [ -f "$z" ] && [ ! -L "$z" ] || continue
    n=${z##*/}
    case "$n" in
      .*|*[!A-Za-z0-9._-]*) continue ;;
    esac
    s=$(sha256sum "$z" | awk '{print $1}')
    b=$(wc -c < "$z" | tr -d ' ')
    if [ -n "$s" ] && [ -n "$b" ]; then
      printf 'zip\t%s\t%s\t%s\n' "$s" "$b" "$n"
    else
      printf 'unreadable\t%s\n' "$n"
    fi
  done
fi
printf '%s\n' "$end_mark"
EOF
}

ledger_add() {  # ledger_add sha256 이름: 장부에 없으면 덧붙인다 (sha256sum 형식)
  if [ -f "$LEDGER" ] && grep -qxF "$1  $2" "$LEDGER"; then
    return 0
  fi
  printf '%s  %s\n' "$1" "$2" >> "$LEDGER"
}

pull_zip() {  # pull_zip sha256 크기 이름: 0 가져왔거나 같은 파일이 있다, 75 rsync 실패. 내용이 다르면 멈춘다 (die)
  local sha=$1 size=$2 name=$3 loc=$DEST/$3 got
  if [ -e "$loc" ]; then
    got=$(sha256_of "$loc")
    [ "$got" = "$sha" ] || die "로컬 ${loc}가 이미 있고 sha256이 인스턴스의 파일과 다르다 (로컬 $got, 인스턴스 $sha). 덮어쓰지 않았다. 직접 확인한다"
    ledger_add "$sha" "$name"
    N_SAME=$((N_SAME + 1))
    return 0
  fi
  say "가져온다: $EXPORT_DIR/$name ($size bytes)"
  if ! rsync -t --ignore-existing -e "$RSYNC_RSH" "$SSH_DEST:$EXPORT_DIR/$name" "$DEST/"; then
    warn "rsync가 실패했다: $name"
    return "$EXIT_REMOTE_UNKNOWN"
  fi
  [ -f "$loc" ] || die "rsync가 성공했는데 ${loc}가 없다"
  got=$(sha256_of "$loc")
  [ "$got" = "$sha" ] || die "가져온 ${loc}의 sha256이 인스턴스의 값과 다르다 (로컬 $got, 인스턴스 $sha). 파일을 그대로 두고 멈춘다"
  ledger_add "$sha" "$name"
  N_NEW=$((N_NEW + 1))
}

final_groups() {  # 본 실행 run group (작업 이름과 같다): final_p1 final_p2와 E3 학습 e3_l e3_w e3_t
  local c out=""
  for c in $CONDITIONS; do out="$out $(final_run_group "$c")"; done
  printf '%s' "${out# } $E3_EXPERIMENTS"
}

pull_once() {  # 한 주기: 0 끝까지 했다, 75 ssh나 rsync 실패. FINAL_RUNNING, FINAL_DONE, FINAL_DESC를 남긴다
  local out rc=0 kind a b c
  FINAL_RUNNING=0 FINAL_DONE=0 FINAL_DESC="" N_NEW=0 N_SAME=0 N_ZIP=0
  out=$(remote_list | remote_bash "$EXPORT_DIR" "$LOG_DIR" "$REMOTE_END_MARK" "$(final_groups)") || rc=$?
  if [ "$rc" -ne 0 ] || [ "${out##*"$NL"}" != "$REMOTE_END_MARK" ]; then
    if [ "$rc" -eq 255 ]; then
      warn "원격 상태 미확인: ssh가 종료 코드 255로 끝났다 (연결 실패나 끊김). 원격 작업이 죽었다는 뜻이 아니다"
    else
      warn "원격 상태 미확인: ssh 종료 코드 ${rc}, 목록이 끝까지 오지 않았다. 원격 작업이 죽었다는 뜻이 아니다"
    fi
    return "$EXIT_REMOTE_UNKNOWN"
  fi
  while IFS=$'\t' read -r kind a b c; do
    case "$kind" in
      gate)
        if [ "$b" = present ]; then FINAL_DONE=1; FINAL_DESC="$FINAL_DESC, $a 게이트 있음"; else FINAL_DESC="$FINAL_DESC, $a 게이트 없음"; fi
        ;;
      final_job)
        case "$b" in
          running) FINAL_RUNNING=1 ;;
          finished|launch_failed) FINAL_DONE=1 ;;
        esac
        FINAL_DESC="$FINAL_DESC, $a 작업 $b"
        ;;
      zip)
        printf '%s' "$a" | grep -Eqx '[0-9a-f]{64}' || die "인스턴스가 준 sha256이 이상하다: $a ($c)"
        printf '%s' "$c" | grep -Eqx '[A-Za-z0-9][A-Za-z0-9._-]*\.zip' || die "인스턴스가 준 파일 이름이 이상하다: $c"
        N_ZIP=$((N_ZIP + 1))
        pull_zip "$a" "$b" "$c" || return "$EXIT_REMOTE_UNKNOWN"
        ;;
      unreadable) warn "인스턴스에서 읽지 못한 zip: $a (다음에 다시 본다)" ;;
    esac
  done <<< "${out%"$NL$REMOTE_END_MARK"}"
  say "zip ${N_ZIP}개: 새로 가져옴 ${N_NEW}개, 이미 같은 파일 ${N_SAME}개. 장부 $LEDGER${FINAL_DESC} ($(utc_now))"
}

if [ -z "$WATCH" ]; then
  RC=0
  pull_once || RC=$?
  if [ "$RC" -ne 0 ]; then
    printf '[%s] 원격 상태 미확인: 이번에는 가져오기를 끝내지 못했다. 가져온 파일은 그대로 두었다. 다시 돌린다 (종료 코드 %s)\n' \
      "$SCRIPT_NAME" "$EXIT_REMOTE_UNKNOWN" >&2
    exit "$EXIT_REMOTE_UNKNOWN"
  fi
  say "끝: $DEST. 인스턴스의 파일은 지우지 않았다"
  exit 0
fi

say "${WATCH}초마다 가져온다. 도는 본 실행 작업이 없고 끝난 작업이나 게이트가 있으면 한 번 더 가져오고 끝낸다 (Ctrl-C로 멈춘다)"
LAST=0
while :; do
  RC=0
  pull_once || RC=$?
  if [ "$RC" -eq 0 ]; then
    if [ "$LAST" = 1 ]; then
      say "끝: 마지막으로 한 번 더 가져왔다 ($DEST). 인스턴스의 파일은 지우지 않았다"
      exit 0
    fi
    if [ "$FINAL_RUNNING" = 0 ] && [ "$FINAL_DONE" = 1 ]; then
      say "끝 조건을 보았다 (${FINAL_DESC#, }). 한 번 더 가져온다"
      LAST=1
      continue
    fi
  else
    warn "이번 주기는 끝내지 못했다. ${WATCH}초 뒤에 다시 시도한다"
  fi
  sleep "$WATCH"
done
