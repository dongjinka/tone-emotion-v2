#!/usr/bin/env bash
# CREMA-D log-mel 캐시 세 파일(logmel.npy, index.csv, meta.json)을 인스턴스의 /workspace/inputs/logmel/에 올린다. 두 번째
# 인자 e3를 주면 E3(design.md 14절)의 학습 캐시 두 개(파형 crema_wave, AST fbank ast_fbank)도 올린다.
#
# 어디서: Mac. push_code.sh 뒤에 돌린다 (인스턴스에 rsync가 있어야 한다). MELD와 RAVDESS 캐시는 올리지 않는다
#   (push_meld.sh, scripts/e3/push_e3_eval.sh가 게이트를 확인한 뒤 올린다).
# 사용법: scripts/remote/push_inputs.sh "<ssh 대상>" [e3]
#   로컬 캐시 위치: 환경변수 LOGMEL_CACHE_DIR, 없으면 <저장소>/outputs/cache/logmel.
#   e3: 환경변수 CREMA_WAVE_CACHE_DIR, AST_FBANK_CACHE_DIR (설정 e3_w, e3_t의 cache.dir_env), 없으면
#   <저장소>/outputs/cache/crema_wave, <저장소>/outputs/cache/ast_fbank. 인스턴스에는 /workspace/inputs/<접두어>/에 둔다.
# 하는 일
#   1. 올릴 캐시마다 로컬 세 파일의 sha256을 sha256 목록(inputs.sha256의 logmel, inputs_e3.sha256의 crema_wave와 ast_fbank)과
#      대조한다. 하나라도 다르면 아무것도 올리지 않는다.
#   2. 인스턴스에 이미 있는 파일은 sha256이 같아야 한다 (다르면 멈춘다. 덮어쓰지 않는다). 없는 파일만 rsync로 올린다
#      (rsync는 임시 이름에 받은 뒤 이름을 바꾼다).
#   3. 인스턴스에서 세 파일의 sha256을 다시 대조한다.
set -euo pipefail
SCRIPT_NAME=push_inputs.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

USAGE="사용법: scripts/remote/push_inputs.sh \"<ssh 대상>\" [e3]"
[ "$#" -eq 1 ] || { [ "$#" -eq 2 ] && [ "$2" = e3 ]; } || die "$USAGE"
parse_ssh_target "$1"
REPO=$(local_repo_root)
PREFIXES=(logmel)  # 올릴 캐시의 접두어와 로컬 폴더
DIRS=("${LOGMEL_CACHE_DIR:-$REPO/outputs/cache/logmel}")
if [ "$#" -eq 2 ]; then
  PREFIXES+=(crema_wave ast_fbank)
  DIRS+=("${CREMA_WAVE_CACHE_DIR:-$REPO/outputs/cache/crema_wave}" "${AST_FBANK_CACHE_DIR:-$REPO/outputs/cache/ast_fbank}")
fi
for i in "${!PREFIXES[@]}"; do  # 1. 모두 먼저 대조한다
  check_dir_sha "${DIRS[$i]}" "${PREFIXES[$i]}"
done
for i in "${!PREFIXES[@]}"; do  # 2, 3
  push_dir_files "${DIRS[$i]}" "$INPUTS_DIR/${PREFIXES[$i]}" "${PREFIXES[$i]}"
  say "끝: $INPUTS_DIR/${PREFIXES[$i]}"
done
