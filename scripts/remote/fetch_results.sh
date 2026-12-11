#!/usr/bin/env bash
# 인스턴스의 실행 기록, 내보내기, 로그를 Mac으로 가져온다. 인스턴스의 파일은 지우지 않는다.
#
# 어디서: Mac. 인스턴스를 지우기 전에 돌린다.
# 사용법: scripts/remote/fetch_results.sh "<ssh 대상>" <로컬 폴더>
#   로컬 폴더: 없거나 비어 있어야 한다. 저장소 밖이 좋다. 저장소 안이면 .gitignore가 빼는 위치(예: outputs/checkpoints/
#   아래)만 받는다 (저장소에 파일이 생기면 작업 트리가 dirty가 된다).
# 하는 일
#   1. 인스턴스의 /workspace/{runs_pilot,runs,export,logs} 가운데 있는 폴더의 파일 목록과 sha256을 인스턴스에서 계산한다.
#   2. rsync로 <로컬 폴더>/{runs_pilot,runs,export,logs}/에 가져온다.
#   3. 가져온 파일의 sha256을 로컬에서 계산해 인스턴스의 목록과 대조한다. 두 목록을 <로컬 폴더>/에 남긴다
#      (remote_sha256_<UTC>.txt, local_sha256_<UTC>.txt. sha256sum 형식, 경로는 <로컬 폴더> 기준).
set -euo pipefail
SCRIPT_NAME=fetch_results.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ "$#" -eq 2 ] || die "사용법: scripts/remote/fetch_results.sh \"<ssh 대상>\" <로컬 폴더>"
parse_ssh_target "$1"
DEST=$2
if [ -e "$DEST" ]; then
  [ -d "$DEST" ] || die "${DEST}가 폴더가 아니다"
  [ -z "$(ls -A "$DEST")" ] || die "${DEST}가 비어 있지 않다. 덮어쓰지 않는다. 새 폴더를 준다"
fi
resolve_local_dest "$DEST"  # 부모 폴더가 있어야 하고, 저장소 안이면 .gitignore가 빼는 위치만 (common.sh)
DEST=$LOCAL_DEST
mkdir -p "$DEST"

STAMP=$(utc_stamp)
REMOTE_LIST=$DEST/remote_sha256_$STAMP.txt
LOCAL_LIST=$DEST/local_sha256_$STAMP.txt
say "인스턴스에서 sha256 목록을 만든다 (/workspace 아래 $FETCH_DIRS)"
remote_bash "$WS" $FETCH_DIRS > "$REMOTE_LIST" <<'EOF'
set -euo pipefail
ws=$1
shift
cd "$ws"
for d in "$@"; do
  if [ -d "$d" ]; then
    find "$d" -type f -exec sha256sum {} + | LC_ALL=C sort -k 2
  else
    echo "[인스턴스] $ws/${d}가 없다 (건너뛴다)" >&2
  fi
done
EOF
present=""
for d in $FETCH_DIRS; do
  if grep -q "^[0-9a-f]\{64\}  $d/" "$REMOTE_LIST"; then
    present="$present $d"
  fi
done
[ -n "$present" ] || die "가져올 파일이 없다 (/workspace 아래$FETCH_DIRS)"
for d in $present; do
  say "가져온다: $WS/$d -> $DEST/$d"
  rsync -a -e "$RSYNC_RSH" "$SSH_DEST:$WS/$d" "$DEST/"
done
say "가져온 파일의 sha256을 계산한다"
(cd "$DEST" && for d in $present; do
  find "$d" -type f -exec $(sha256_tool) {} + | LC_ALL=C sort -k 2
done) > "$LOCAL_LIST"
if ! diff -u "$REMOTE_LIST" "$LOCAL_LIST" > /dev/null; then
  diff -u "$REMOTE_LIST" "$LOCAL_LIST" | head -n 40 >&2 || true
  die "가져온 파일이 인스턴스의 목록과 다르다 ($REMOTE_LIST, $LOCAL_LIST)"
fi
say "끝: 파일 $(grep -c . "$LOCAL_LIST")개, sha256 목록이 인스턴스와 같다 ($LOCAL_LIST). 인스턴스의 파일은 지우지 않았다"
