#!/usr/bin/env bash
# 코드 커밋 하나를 인스턴스에 올려 /workspace/repo_<커밋 앞 12자리>/에 clone한다 (detached HEAD).
#
# 어디서: Mac (저장소 안 어디서든). 토큰을 쓰지 않는다 (GitHub를 거치지 않고 git bundle을 ssh로 올린다).
# 사용법: scripts/remote/push_code.sh "<ssh 대상>" <커밋>
#   ssh 대상: vast.ai가 준 접속 명령에서 포트 포워딩(-L)을 뺀 것. 예: "ssh -p 12345 root@1.2.3.4" 또는 root@1.2.3.4
#   처음 접속하는 인스턴스는 먼저 ssh로 한 번 접속해 호스트 키를 확인한다.
# 하는 일
#   1. 로컬 저장소에 커밋되지 않은 변경이나 새 파일이 없고 커밋이 있는지 확인한다.
#   2. 그 커밋을 담은 git bundle을 만든다 (커밋을 담은 브랜치 하나. 임시 폴더에 쓴다).
#   3. 인스턴스에 git, tmux, rsync, curl, ca-certificates가 없으면 apt로 설치한다 (setup.sh와 같은 목록).
#   4. bundle을 /workspace/inputs/bundles/에 새 이름으로 올리고 sha256을 대조한다.
#   5. /workspace/repo_<12>/가 이미 있으면 멈춘다. 없으면 clone하고 커밋을 checkout한 뒤 HEAD가 그 커밋이고 작업 트리가
#      깨끗한지 확인한다. 인스턴스의 파일을 지우거나 덮어쓰지 않는다.
# 다음 단계: 인스턴스에서 cd /workspace/repo_<12> 뒤 bash scripts/remote/setup.sh (push_inputs.sh를 먼저 끝낸다)
set -euo pipefail
SCRIPT_NAME=push_code.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ "$#" -eq 2 ] || die "사용법: scripts/remote/push_code.sh \"<ssh 대상>\" <커밋>"
parse_ssh_target "$1"
REPO=$(local_repo_root)
dirty=$(git -C "$REPO" status --porcelain --untracked-files=all)
[ -z "$dirty" ] || die "로컬 저장소($REPO)에 커밋되지 않은 변경이나 새 파일이 있다:
$dirty"
FULL=$(git -C "$REPO" rev-parse --verify --quiet "$2^{commit}") || die "커밋 $2가 로컬 저장소에 없다"
SHORT=${FULL:0:12}
REPO_DIR=$REPO_PREFIX$SHORT
REF=$(git -C "$REPO" for-each-ref --contains "$FULL" --format='%(refname)' refs/heads | awk 'NR == 1')
if [ -z "$REF" ] && git -C "$REPO" merge-base --is-ancestor "$FULL" HEAD; then
  REF=HEAD
fi
[ -n "$REF" ] || die "커밋 ${FULL}을 담은 로컬 브랜치가 없다 (bundle에 넣을 수 없다)"
say "커밋 $FULL (bundle에 넣는 ref $REF), 인스턴스 폴더 $REPO_DIR"

TMP=$(mktemp -d "${TMPDIR:-/tmp}/tone_bundle.XXXXXX")
BUNDLE=$TMP/tone_$SHORT.bundle
git -C "$REPO" bundle create "$BUNDLE" "$REF" 2>&1 | sed 's/^/  /'
[ -s "$BUNDLE" ] || die "bundle을 만들지 못했다"
SHA=$(sha256_of "$BUNDLE")
REMOTE_BUNDLE=$BUNDLE_DIR/tone_${SHORT}_$(utc_stamp).bundle
say "bundle $BUNDLE ($(wc -c < "$BUNDLE" | tr -d ' ') bytes, sha256 $SHA) -> $REMOTE_BUNDLE"

# 인스턴스 준비: 폴더가 없어야 하고, git이 없으면 apt로 설치한다
remote_bash "$REPO_DIR" "$BUNDLE_DIR" "$APT_PACKAGES" <<'EOF'
set -euo pipefail
repo_dir=$1 bundle_dir=$2 packages=$3
if [ -e "$repo_dir" ]; then
  echo "[인스턴스] 멈춤: ${repo_dir}가 이미 있다. 덮어쓰지 않는다" >&2
  exit 1
fi
missing=""
for c in git tmux rsync curl; do
  command -v "$c" >/dev/null 2>&1 || missing="$missing $c"
done
if [ -n "$missing" ]; then
  echo "[인스턴스] 없는 명령:$missing. apt로 설치한다: $packages"
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  # shellcheck disable=SC2086
  apt-get install -y --no-install-recommends $packages
fi
mkdir -p "$bundle_dir"
EOF

# bundle 올리기: 임시 이름에 쓰고 sha256을 대조한 뒤 이름을 바꾼다 (같은 이름이 있으면 쓰지 않는다)
"${SSH_CMD[@]}" "bash -c $(quote_args 'set -euo pipefail; set -C; cat > "$1"') _ $(quote_args "$REMOTE_BUNDLE.partial")" < "$BUNDLE"

remote_bash "$REMOTE_BUNDLE" "$SHA" "$REPO_DIR" "$FULL" <<'EOF'
set -euo pipefail
bundle=$1 sha=$2 repo_dir=$3 full=$4
got=$(sha256sum "$bundle.partial" | awk '{print $1}')
if [ "$got" != "$sha" ]; then
  echo "[인스턴스] 멈춤: 올린 bundle의 sha256 ${got}가 로컬 ${sha}와 다르다 ($bundle.partial을 남겼다)" >&2
  exit 1
fi
[ ! -e "$bundle" ] || { echo "[인스턴스] 멈춤: ${bundle}가 이미 있다" >&2; exit 1; }
mv "$bundle.partial" "$bundle"
[ ! -e "$repo_dir" ] || { echo "[인스턴스] 멈춤: ${repo_dir}가 이미 있다. 덮어쓰지 않는다" >&2; exit 1; }
tmp="$repo_dir.cloning.$(date -u +%Y%m%dT%H%M%SZ).$$"
git clone --quiet --no-checkout "$bundle" "$tmp"
git -C "$tmp" -c advice.detachedHead=false checkout --quiet --detach "$full"
head=$(git -C "$tmp" rev-parse HEAD)
if [ "$head" != "$full" ]; then
  echo "[인스턴스] 멈춤: checkout한 HEAD ${head}가 ${full}이 아니다 (${tmp}를 남겼다)" >&2
  exit 1
fi
status=$(git -C "$tmp" status --porcelain --untracked-files=all)
if [ -n "$status" ]; then
  echo "[인스턴스] 멈춤: clone한 작업 트리가 깨끗하지 않다 (${tmp}를 남겼다): $status" >&2
  exit 1
fi
[ ! -e "$repo_dir" ] || { echo "[인스턴스] 멈춤: ${repo_dir}가 쓰는 도중 생겼다 (${tmp}를 남겼다)" >&2; exit 1; }
mv "$tmp" "$repo_dir"
echo "[인스턴스] $repo_dir: HEAD $(git -C "$repo_dir" rev-parse HEAD), 작업 트리 깨끗함, bundle $bundle"
EOF
say "끝. 다음: push_inputs.sh로 CREMA-D 캐시를 올리고, 인스턴스에서 cd $REPO_DIR && bash scripts/remote/setup.sh"
say "로컬 임시 bundle ${BUNDLE}는 지우지 않았다"
