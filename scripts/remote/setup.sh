#!/usr/bin/env bash
# 인스턴스 환경 준비: apt 패키지, uv(버전과 sha256 고정), Python, 프로젝트 의존성(uv.lock), 사전학습 가중치, 입력과 GPU 확인.
#
# 어디서: 인스턴스의 저장소 폴더 /workspace/repo_<커밋 12자리>/ (push_code.sh가 만든 폴더)의 루트. push_inputs.sh 뒤에 돌린다.
# 사용법: cd /workspace/repo_<12> && bash scripts/remote/setup.sh
#   인스턴스를 만들 때 환경변수 TONE_CONTAINER_IMAGE에 이미지 참조(digest 포함, common.sh의 CONTAINER_IMAGE_EXPECTED)를
#   넣어 둔다. 없거나 다르면 멈춘다.
# 하는 일
#   1. 저장소 루트와 HEAD, 작업 트리를 확인한다. /workspace/inputs/meld_logmel이 있으면 멈춘다 (학습 전에는 MELD를 두지 않는다).
#   2. apt로 git, tmux, rsync, curl, ca-certificates만 설치하고 버전을 기록한다.
#   3. uv를 GitHub 릴리스 tarball로 받아 같은 릴리스의 .sha256 파일(그리고 common.sh의 UV_SHA256이 있으면 그 값)과 대조한 뒤
#      /workspace/tools/uv-<버전>/에 둔다. 이미 있으면 버전만 확인한다. 원격 설치 스크립트를 셸로 넘기지 않는다.
#   4. uv로 Python 3.12.14를 설치하고 uv sync --frozen (uv.lock 그대로)으로 의존성을 설치한다.
#   5. 사전학습 가중치를 download.pytorch.org에서 받아 전체 sha256을 대조한 뒤 torch hub 캐시에 둔다. 이미 있으면 대조만 한다.
#      E3 가중치(design.md 14.3절, 14.4절)는 scripts/fetch_weights.py가 HF_WEIGHTS_DIR=/workspace/inputs/hf_weights에 없는
#      파일만 받고 모든 파일의 크기와 sha256을 src/pretrained_hf.py의 고정 값과 대조한다. 이미 있으면 대조만 한다.
#   6. CREMA-D 캐시(/workspace/inputs/logmel) sha256, GPU 2개와 이름, 드라이버, CUDA 버전, torch의 CUDA를 확인한다.
#   7. /workspace/logs/env_<UTC>.json에 환경을 기록한다 (이미지 참조, 드라이버, GPU, apt 패키지 버전, uv와 Python 버전,
#      E3 가중치 파일마다 크기와 sha256, vast.ai 인스턴스 정보 가운데 VAST_CONTAINERLABEL과 CONTAINER_ID만).
set -euo pipefail
SCRIPT_NAME=setup.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

require_repo_root
require_clean_tree "시작 전"
require_no_meld
IMAGE=$(container_image)
[ "$(uname -m)" = x86_64 ] || die "x86_64가 아니다 ($(uname -m)). uv tarball은 ${UV_TARGET}이다"
start_log setup
say "저장소 $REPO_ROOT, 커밋 $COMMIT, 이미지 $IMAGE"

# 2. apt
export DEBIAN_FRONTEND=noninteractive
run_step "apt-get update" "0" apt-get update
# shellcheck disable=SC2086
run_step "apt 설치 ($APT_PACKAGES)" "0" apt-get install -y --no-install-recommends $APT_PACKAGES
# shellcheck disable=SC2086
APT_VERSIONS=$(dpkg-query -W -f='${Package} ${Version}\n' $APT_PACKAGES)
printf '%s\n' "$APT_VERSIONS"

# 3. uv
UV_TARBALL_SHA256=""
if [ -e "$UV_DIR" ]; then
  say "${UV_DIR}가 이미 있다. 내려받지 않고 버전만 확인한다"
else
  mkdir -p "$TOOLS_DIR"
  TMP=$(mktemp -d "$TOOLS_DIR/.uv_download.XXXXXX")
  run_step "uv $UV_VERSION 내려받기" "0" curl -fsSL --proto '=https' --tlsv1.2 -o "$TMP/$UV_TARGET.tar.gz" "$UV_URL"
  run_step "uv sha256 파일 내려받기" "0" curl -fsSL --proto '=https' --tlsv1.2 -o "$TMP/$UV_TARGET.tar.gz.sha256" "$UV_SHA256_URL"
  UV_TARBALL_SHA256=$(sha256_of "$TMP/$UV_TARGET.tar.gz")
  RELEASE_SHA=$(awk '{print $1; exit}' "$TMP/$UV_TARGET.tar.gz.sha256")
  [ "$UV_TARBALL_SHA256" = "$RELEASE_SHA" ] || die "uv tarball sha256 ${UV_TARBALL_SHA256}이 릴리스의 sha256 ${RELEASE_SHA}와 다르다"
  if [ -n "$UV_SHA256" ]; then
    [ "$UV_TARBALL_SHA256" = "$UV_SHA256" ] || die "uv tarball sha256 ${UV_TARBALL_SHA256}이 common.sh의 UV_SHA256과 다르다"
  else
    say "common.sh의 UV_SHA256이 비어 있어 릴리스의 sha256 파일로만 대조했다: $UV_TARBALL_SHA256"
  fi
  tar -xzf "$TMP/$UV_TARGET.tar.gz" -C "$TMP"
  [ -x "$TMP/$UV_TARGET/uv" ] || die "tarball에 $UV_TARGET/uv가 없다"
  [ ! -e "$UV_DIR" ] || die "${UV_DIR}가 쓰는 도중 생겼다"
  mv "$TMP/$UV_TARGET" "$UV_DIR"
fi
use_uv
UV_VERSION_LINE=$(uv --version)
say "$UV_VERSION_LINE ($UV_DIR)"

# 4. Python과 의존성
run_step "Python $PYTHON_VERSION 설치" "0" uv python install "$PYTHON_VERSION"
run_step "uv sync --frozen" "0" uv sync --frozen --python "$PYTHON_VERSION"
PY_VERSION=$(uv run --frozen python -c 'import platform; print(platform.python_version())')
[ "$PY_VERSION" = "$PYTHON_VERSION" ] || die "Python ${PY_VERSION}이 ${PYTHON_VERSION}이 아니다"
require_clean_tree "uv sync 뒤"

# 5. 사전학습 가중치
HUB=$(uv run --frozen python -c 'import torch; print(torch.hub.get_dir())')
WEIGHTS=$HUB/$WEIGHTS_REL
if [ -e "$WEIGHTS" ]; then
  say "${WEIGHTS}가 이미 있다. 내려받지 않고 sha256만 대조한다"
else
  mkdir -p "$(dirname "$WEIGHTS")"
  PART=$WEIGHTS.partial.$(utc_stamp).$$
  run_step "가중치 내려받기" "0" curl -fsSL --proto '=https' --tlsv1.2 -o "$PART" "$WEIGHTS_URL"
  WANT=$(expected_lines checkpoints | awk '{print $1}')
  GOT=$(sha256_of "$PART")
  [ "$GOT" = "$WANT" ] || die "내려받은 가중치의 sha256 ${GOT}가 ${WANT}와 다르다 (${PART}를 남겼다)"
  [ ! -e "$WEIGHTS" ] || die "${WEIGHTS}가 쓰는 도중 생겼다 (${PART}를 남겼다)"
  mv "$PART" "$WEIGHTS"
fi
check_dir_sha "$HUB/checkpoints" checkpoints
# E3 가중치: 받기와 대조(첫 오류에서 멈춘다), 그다음 대조만 다시 해 파일마다 크기와 sha256을 JSON 한 줄로 받는다 (7에 넣는다)
export HF_WEIGHTS_DIR=$HF_WEIGHTS_REMOTE
run_step "E3 가중치 내려받기와 대조" "0" uv run --frozen python scripts/fetch_weights.py
HF_WEIGHTS_RECORD=$(uv run --frozen python scripts/fetch_weights.py --check --json) \
  || die "E3 가중치 대조가 실패했다 (${HF_WEIGHTS_REMOTE})"

# 6. 입력과 GPU
check_dir_sha "$CACHE_REMOTE" logmel
require_two_gpus
GPUS=$(gpu_lines)
printf '%s\n' "$GPUS"
DRIVER=$(driver_version)
CUDA_DRIVER=$(cuda_driver_version)
say "드라이버 $DRIVER, 드라이버의 CUDA $CUDA_DRIVER"
[ "${CUDA_DRIVER%%.*}" -ge 13 ] 2>/dev/null || die "드라이버의 CUDA 버전($CUDA_DRIVER)이 13 미만이다 (uv.lock의 torch는 CUDA 13 빌드)"
TORCH_CUDA=$(uv run --frozen python -c '
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available()가 False"
print(torch.__version__, torch.version.cuda, torch.cuda.device_count(),
      "; ".join(torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())))
') || die "torch가 CUDA를 쓰지 못한다"
say "torch $TORCH_CUDA"
[ "$(printf '%s' "$TORCH_CUDA" | awk '{print $3}')" = 2 ] || die "torch가 보는 GPU가 2개가 아니다: $TORCH_CUDA"

# 7. 환경 기록
ENV_JSON=$LOG_DIR/env_$(utc_stamp).json
ENVREC_IMAGE=$IMAGE ENVREC_COMMIT=$COMMIT ENVREC_GPUS=$GPUS ENVREC_DRIVER=$DRIVER ENVREC_CUDA_DRIVER=$CUDA_DRIVER \
ENVREC_APT=$APT_VERSIONS ENVREC_UV=$UV_VERSION_LINE ENVREC_UV_SHA=$UV_TARBALL_SHA256 ENVREC_PY=$PY_VERSION \
ENVREC_TORCH=$TORCH_CUDA ENVREC_WEIGHTS=$WEIGHTS ENVREC_HF_WEIGHTS=$HF_WEIGHTS_RECORD ENVREC_LOG=$LOG_FILE \
ENVREC_VAST_CONTAINERLABEL=$(instance_env VAST_CONTAINERLABEL) ENVREC_CONTAINER_ID=$(instance_env CONTAINER_ID) \
  uv run --frozen python - "$ENV_JSON" <<'PY'
import json
import os
import platform
import sys
from datetime import datetime, timezone

e = os.environ.get
obj = {
    "format": "tone_emotion_remote_env_v1",
    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "container_image": e("ENVREC_IMAGE"), "commit": e("ENVREC_COMMIT"),
    "gpus": [ln for ln in e("ENVREC_GPUS", "").splitlines() if ln.strip()],
    "nvidia_driver": e("ENVREC_DRIVER"), "cuda_driver": e("ENVREC_CUDA_DRIVER"),
    "apt_packages": dict(ln.split(" ", 1) for ln in e("ENVREC_APT", "").splitlines() if ln.strip()),
    "uv": e("ENVREC_UV"),
    "uv_tarball_sha256": e("ENVREC_UV_SHA") or None,  # 이번 실행에서 내려받았을 때만 있다
    "python": e("ENVREC_PY"), "platform": platform.platform(), "torch_cuda": e("ENVREC_TORCH"),
    "weights": e("ENVREC_WEIGHTS"),
    "hf_weights": json.loads(e("ENVREC_HF_WEIGHTS")),  # scripts/fetch_weights.py --check --json (파일마다 크기와 sha256)
    "instance": {"VAST_CONTAINERLABEL": e("ENVREC_VAST_CONTAINERLABEL") or None,
                 "CONTAINER_ID": e("ENVREC_CONTAINER_ID") or None},
    "log": e("ENVREC_LOG"),
}
with open(sys.argv[1], "x", encoding="utf-8") as fp:
    json.dump(obj, fp, ensure_ascii=False, indent=1)
    fp.write("\n")
print(f"환경 기록 {sys.argv[1]}")
PY
require_clean_tree "준비 끝"
say "끝. 다음: tmux 안에서 bash scripts/remote/pilot.sh (Pilot 커밋) 또는 bash scripts/remote/final_cv.sh (동결 커밋)"
