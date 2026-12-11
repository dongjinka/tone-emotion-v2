#!/usr/bin/env bash
# CREMA-D log-mel 캐시 세 파일(logmel.npy, index.csv, meta.json)을 인스턴스의 /workspace/inputs/logmel/에 올린다.
#
# 어디서: Mac. push_code.sh 뒤에 돌린다 (인스턴스에 rsync가 있어야 한다). MELD 캐시는 올리지 않는다 (push_meld.sh).
# 사용법: scripts/remote/push_inputs.sh "<ssh 대상>"
#   로컬 캐시 위치: 환경변수 LOGMEL_CACHE_DIR, 없으면 <저장소>/outputs/cache/logmel
# 하는 일
#   1. 로컬 세 파일의 sha256을 inputs.sha256의 logmel 줄과 대조한다. 다르면 아무것도 올리지 않는다.
#   2. 인스턴스에 이미 있는 파일은 sha256이 같아야 한다 (다르면 멈춘다. 덮어쓰지 않는다). 없는 파일만 rsync로 올린다
#      (rsync는 임시 이름에 받은 뒤 이름을 바꾼다).
#   3. 인스턴스에서 세 파일의 sha256을 다시 대조한다.
set -euo pipefail
SCRIPT_NAME=push_inputs.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ "$#" -eq 1 ] || die "사용법: scripts/remote/push_inputs.sh \"<ssh 대상>\""
parse_ssh_target "$1"
REPO=$(local_repo_root)
LOCAL_DIR=${LOGMEL_CACHE_DIR:-$REPO/outputs/cache/logmel}
check_dir_sha "$LOCAL_DIR" logmel
push_dir_files "$LOCAL_DIR" "$CACHE_REMOTE" logmel
say "끝: $CACHE_REMOTE"
