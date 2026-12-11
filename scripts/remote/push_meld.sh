#!/usr/bin/env bash
# MELD log-mel 캐시 세 파일을 인스턴스의 /workspace/inputs/meld_logmel/에 올린다. P1과 P2 본 실행 게이트를 모두 통과했을
# 때만 올린다 (design.md 9절: 본 실행이 모두 끝난 뒤에만 MELD 캐시를 올린다).
#
# 어디서: Mac. 인스턴스에서 final_cv.sh p1, p2가 각각 15쌍을 모두 complete로 끝내고 게이트 파일을 쓴 뒤에 돌린다.
# 사용법: scripts/remote/push_meld.sh "<ssh 대상>"
#   로컬 캐시 위치: 환경변수 MELD_LOGMEL_CACHE_DIR, 없으면 <저장소>/outputs/cache/meld_logmel
# 하는 일 (이 순서로. 앞 단계에서 멈추면 아무것도 올리지 않는다)
#   1. 조건마다 인스턴스의 /workspace/logs/final_<조건>_gate.json을 읽어 통과인지 본다: run_final_cv 종료 코드 0, 상태
#      파일의 all_complete true와 종료 코드 0, dry-run 아님. 파일이 없거나 하나라도 통과가 아니면 멈춘다.
#   2. 로컬 세 파일의 sha256을 inputs.sha256의 meld_logmel 줄과 대조한다.
#   3. 인스턴스에 없는 파일만 rsync로 올린다 (이미 있으면 sha256이 같아야 한다. 덮어쓰지 않는다).
#   4. 인스턴스에서 세 파일의 sha256을 다시 대조한다.
# 다음 단계: 인스턴스에서 cd /workspace/repo_<동결 커밋 12자리> 뒤 bash scripts/remote/launch.sh evaluate
set -euo pipefail
SCRIPT_NAME=push_meld.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ "$#" -eq 1 ] || die "사용법: scripts/remote/push_meld.sh \"<ssh 대상>\""
parse_ssh_target "$1"

# 1. 게이트 (먼저 본다. 조건마다)
for c in $CONDITIONS; do
  GATE=$(gate_file "$c")
  say "게이트 파일 확인 ($c): $GATE"
  GATE_JSON=$(remote_bash "$GATE" <<'EOF'
set -euo pipefail
if [ ! -f "$1" ]; then
  echo "[인스턴스] 게이트 파일 $1이 없다 (final_cv.sh가 그 조건의 15쌍을 모두 complete로 끝내지 않았다)" >&2
  exit 1
fi
cat "$1"
EOF
  ) || die "게이트 파일 ${GATE}를 읽지 못했다. 아무것도 올리지 않았다"
  printf '%s' "$GATE_JSON" | gate_check python3 "$c" || die "$c 게이트를 통과하지 못했다. 아무것도 올리지 않았다"
done

# 2. 로컬 캐시
REPO=$(local_repo_root)
LOCAL_DIR=${MELD_LOGMEL_CACHE_DIR:-$REPO/outputs/cache/meld_logmel}
check_dir_sha "$LOCAL_DIR" meld_logmel

# 3, 4. 올리기와 인스턴스에서 다시 대조
push_dir_files "$LOCAL_DIR" "$MELD_CACHE_REMOTE" meld_logmel
say "끝: $MELD_CACHE_REMOTE. 다음: 인스턴스의 동결 커밋 폴더에서 bash scripts/remote/launch.sh evaluate"
