# 원격 실행(vast.ai) 공통 값과 함수. 다른 스크립트가 source한다 (직접 실행하지 않는다).
#
# 어디서: Mac 쪽 스크립트(push_code.sh, push_inputs.sh, push_meld.sh, fetch_results.sh, status.sh, pull_exports.sh)와 인스턴스
#   쪽 스크립트(setup.sh, launch.sh, pilot.sh, final_cv.sh, evaluate.sh, 추가 실험 scripts/e1/remote_e1.sh,
#   scripts/e3/train_e3.sh, scripts/e3/eval_e3.sh)와 Mac 쪽 scripts/e3/push_e3_eval.sh가 함께 쓴다. Mac 쪽에서 쓰는 함수와
#   원격으로 보내는 함수(declare -f)는 macOS의 bash 3.2에서도 돌게 쓴다.
# 값: 경로, 이미지, 도구 버전, 내려받을 주소, 조건별 설정 파일과 run group은 모두 이 파일에 둔다. 입력 파일의 sha256은
#   inputs.sha256에 있다 (v1 캐시 그대로. tests/test_remote_scripts.py가 통계 파일, MELD 목록 meta와 맞는지 확인한다).
#   E3(design.md 14절)에 새로 올리는 캐시의 sha256은 inputs_e3.sha256에 있다 (같은 테스트가 캐시 meta.json, 고정 목록과
#   맞는지 확인한다). 두 목록은 접두어가 겹치지 않고 expected_lines가 함께 읽는다.
# 기준: docs/design.md 5절(학습), 9절(누수 방지), 10절(단계와 관문). 설계 값(설정 파일)은 바꾸지 않는다.

REMOTE_SCRIPTS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
INPUTS_SHA256_FILE=$REMOTE_SCRIPTS_DIR/inputs.sha256
INPUTS_E3_SHA256_FILE=$REMOTE_SCRIPTS_DIR/inputs_e3.sha256

# ---------- 인스턴스 경로 (모두 저장소 밖) ----------
WS=/workspace
INPUTS_DIR=$WS/inputs
CACHE_REMOTE=$INPUTS_DIR/logmel              # CREMA-D 캐시 세 파일
MELD_CACHE_REMOTE=$INPUTS_DIR/meld_logmel    # MELD 캐시 세 파일. P1과 P2 본 실행 게이트를 모두 통과한 뒤에만 올린다
HF_WEIGHTS_REMOTE=$INPUTS_DIR/hf_weights     # E3 사전학습 가중치 (design.md 14.3절, 14.4절). setup.sh가 HF_WEIGHTS_DIR로 주고
                                             # scripts/fetch_weights.py로 받아 대조한다 (고정 값은 src/pretrained_hf.py)
BUNDLE_DIR=$INPUTS_DIR/bundles               # git bundle
REPO_PREFIX=$WS/repo_                        # 커밋마다 새로 clone한다: /workspace/repo_<커밋 앞 12자리>
RUNS_PILOT_DIR=$WS/runs_pilot                # Pilot의 RUNS_DIR
RUNS_FINAL_DIR=$WS/runs                      # 본 실행(P1, P2)과 평가의 RUNS_DIR
EXPORT_DIR=$WS/export                        # 내보내기 zip
LOG_DIR=$WS/logs                             # 스크립트 출력, 환경 기록, 게이트 파일
TOOLS_DIR=$WS/tools                          # uv
FETCH_DIRS="runs_pilot runs export logs"     # fetch_results.sh가 가져오는 /workspace 아래 폴더
PROC_DIR=/proc                               # 돌고 있는 프로세스를 읽는 곳 (이미지에 ps가 없을 수 있어 /proc를 직접 읽는다)

# ---------- 작업 실행과 상태 (launch.sh, status.sh, pull_exports.sh) ----------
JOBS="pilot final_p1 final_p2 evaluate"      # launch.sh가 tmux에서 돌리는 작업 (스크립트와 인자는 job_command)
EXTRA_JOBS="e1 e3_l e3_w e3_t eval_e3_l eval_e3_w eval_e3_t"  # 추가 실험 작업 (design.md 13절 E1, 14절 E3). 스크립트는
                                             # scripts/e1/, scripts/e3/에 있다 (job_command)
JOB_SESSION_PREFIX=tone_                     # tmux 세션 이름 tone_<작업>
JOB_STATE_FORMAT=tone_emotion_remote_job_v1  # 작업 상태 파일 /workspace/logs/job_<작업>_<UTC>.json의 형식
EXIT_REMOTE_UNKNOWN=75                       # status.sh, pull_exports.sh: ssh가 실패해 원격 상태를 읽지 못했다 (원격 작업과 무관)
REMOTE_END_MARK=__tone_remote_end__          # 원격 출력이 끝까지 왔는지 보는 마지막 줄
# 상태 읽기와 가져오기에만 붙이는 ssh 옵션: 묻지 않고 실패, 연결 20초, 응답이 없으면 약 1분 뒤 끊는다 (운영 값)
SSH_POLL_OPTS="-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
PULL_LEDGER=pulled_exports.sha256            # pull_exports.sh가 로컬 폴더에 덧붙이는 장부 (sha256sum 형식)

# ---------- 이미지와 도구 ----------
CONTAINER_IMAGE_EXPECTED="nvidia/cuda:13.2.1-base-ubuntu24.04@sha256:7be56e69d8ae7c3648b8fca009fa35980ecd9c6eefaafbff3ee8c224e0043eb5"
IMAGE_ENV_NAME=TONE_CONTAINER_IMAGE          # 인스턴스를 만들 때 이 환경변수에 위 이미지 참조를 그대로 넣는다
APT_PACKAGES="git tmux rsync curl ca-certificates"
UV_VERSION=0.13.13
UV_TARGET=uv-x86_64-unknown-linux-gnu
UV_URL=https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_TARGET.tar.gz
UV_SHA256_URL=$UV_URL.sha256                 # 같은 릴리스의 sha256 파일
# tarball의 sha256을 여기에 적으면 위 파일과 함께 이 값과도 대조한다. 비우면 릴리스의 sha256 파일로만 대조한다
# (이 Mac에서 내려받지 않아 값을 적지 않았다. setup.sh가 계산한 값을 환경 기록에 남긴다)
UV_SHA256=""
UV_DIR=$TOOLS_DIR/uv-$UV_VERSION
PYTHON_VERSION=3.12.14
WEIGHTS_URL=https://download.pytorch.org/models/resnet18-f37072fd.pth
WEIGHTS_REL=checkpoints/resnet18-f37072fd.pth   # torch.hub.get_dir() 기준 위치 (inputs.sha256의 이름과 같다)

# ---------- 실행 값 (docs/design.md 5절, 10절) ----------
# 입력 조건 (design.md 3절): p1 채널 복제(주), p2 1→3 어댑터(보조). 본 실행은 P1 30회 뒤 P2 30회 순서다 (10절 단계 4).
# 조건마다 설정 파일 하나를 설정을 읽는 모든 Python 단계에 --config로 준다 (두 파일은 input.channel_mode만 다르다)
CONDITIONS="p1 p2"
DEVICE_A=cuda:0
DEVICE_B=cuda:1
# Pilot (10절 단계 3): fold 0, seed 2026, P1의 A와 B를 설정의 epoch(20) 끝까지
PILOT_CONDITION=p1
PILOT_FOLD=0
PILOT_SEED=2026
RUN_GROUP_PILOT=pilot_p1
RUN_GROUP_FINAL_PREFIX=final_                # 본 실행의 run group은 final_<조건> (final_p1, final_p2)
REQUIRED_RECORD=container_image              # run_final_cv.py와 src.evaluate predict의 --require-record
MELD_ENV_NAME=MELD_LOGMEL_CACHE_DIR          # 설정 evaluation.meld_cache_dir_env. evaluate.sh의 하위 프로세스에만 준다
PYTEST_TIMEOUT_OPT=faulthandler_timeout=300
# 추가 실험 E1 (design.md 13.1): 모델 A 15회(5 fold x 3 seed)를 GPU 2개에 한 회씩 함께 돌린다 (scripts/e1/remote_e1.sh)
E1_CONFIG=configs/e1_p1.yaml                 # 설정을 읽는 모든 Python 단계에 --config로 준다
E1_RUN_GROUP=e1_p1                           # RUNS_DIR(/workspace/runs) 아래 run group
E1_GATE=$LOG_DIR/e1_p1_gate.json             # 15회가 모두 complete로 끝났을 때만 한 번 쓰는 게이트 파일 (condition e1)
# 추가 실험 E3 (design.md 14절): 실험 셋을 한 인스턴스에서 차례로 돌린다 (권장 순서 e3_l, e3_w, e3_t. 설계상 순서가 없어
# 강제하지 않는다). 실험마다 5쌍(fold 0~4 x seed 2026, A는 cuda:0, B는 cuda:1)을 run_final_cv.py로 돌린다
# (scripts/e3/train_e3.sh, 작업 이름은 실험 이름). run group은 실험 이름, 게이트 파일은 /workspace/logs/<실험>_gate.json
# (condition은 실험 이름). 평가 작업 eval_<실험>(scripts/e3/eval_e3.sh)은 그 실험의 게이트를 통과한 뒤에만 돈다.
# 평가 캐시(MELD, RAVDESS)는 Mac에서 scripts/e3/push_e3_eval.sh가 그 실험의 게이트를 확인한 뒤에만 올린다. 평가 캐시가
# 인스턴스에 하나라도 있으면 E3 학습은 시작하지 않는다 (require_no_eval_inputs). 그래서 세 실험을 모두 학습한 뒤 올린다.
# 실험마다 값은 e3_inputs에 있다
E3_EXPERIMENTS="e3_l e3_w e3_t"
E3_EVAL_JOB_PREFIX=eval_                     # 평가 작업 이름 eval_<실험>
# 학습 중에 /workspace/inputs 아래 있으면 안 되는 평가 캐시 폴더와 셸에 있으면 안 되는 그 위치 환경변수 (MELD, RAVDESS)
E3_EVAL_PREFIXES="meld_logmel ravdess_logmel meld_wave ravdess_wave meld_ast_fbank ravdess_ast_fbank"
E3_EVAL_ENVS="MELD_LOGMEL_CACHE_DIR RAVDESS_LOGMEL_CACHE_DIR MELD_WAVE_CACHE_DIR RAVDESS_WAVE_CACHE_DIR MELD_AST_FBANK_CACHE_DIR RAVDESS_AST_FBANK_CACHE_DIR"

# ---------- 공통 함수 ----------
say() { printf '[%s] %s\n' "${SCRIPT_NAME:-remote}" "$*"; }
warn() { printf '[%s] 주의: %s\n' "${SCRIPT_NAME:-remote}" "$*" >&2; }
die() { printf '[%s] 멈춤: %s\n' "${SCRIPT_NAME:-remote}" "$*" >&2; exit 1; }
utc_stamp() { date -u +%Y%m%dT%H%M%SZ; }
utc_now() { date -u +%Y-%m-%dT%H:%M:%SZ; }

quote_args() {  # 인자를 셸 한 줄로 (원격 명령에 넣는다). 인자가 없으면 빈 문자열
  [ "$#" -gt 0 ] || return 0
  printf '%q ' "$@"
}

sha256_tool() {  # sha256sum이 없으면(오래된 macOS) shasum -a 256
  if command -v sha256sum >/dev/null 2>&1; then echo sha256sum; else echo "shasum -a 256"; fi
}

sha256_of() {  # 파일 하나의 sha256
  $(sha256_tool) "$1" | awk '{print $1}'
}

expected_lines() {  # expected_lines 접두어 -> inputs.sha256과 inputs_e3.sha256에서 그 접두어 아래 줄 ("hash  이름",
  # 접두어는 뗀다)
  awk -v p="$1/" 'index($2, p) == 1 { print $1 "  " substr($2, length(p) + 1) }' "$INPUTS_SHA256_FILE" "$INPUTS_E3_SHA256_FILE"
}

check_dir_sha() {  # check_dir_sha 폴더 접두어: 폴더의 파일을 sha256 목록(inputs.sha256, inputs_e3.sha256)의 그 접두어 줄과
  # 대조한다. 다르면 die
  local dir=$1 prefix=$2 lines
  lines=$(expected_lines "$prefix")
  [ -n "$lines" ] || die "inputs.sha256과 inputs_e3.sha256에 $prefix/ 줄이 없다"
  [ -d "$dir" ] || die "${dir}가 없다"
  say "sha256 대조: $dir ($prefix/, $(printf '%s\n' "$lines" | grep -c .)개)"
  (cd "$dir" && printf '%s\n' "$lines" | $(sha256_tool) -c -) || die "${dir}의 sha256이 sha256 목록($prefix/)과 다르다"
}

# ---------- Mac 쪽: ssh 대상 ----------
parse_ssh_target() {  # parse_ssh_target "ssh -p PORT root@HOST" 또는 root@HOST -> SSH_CMD(배열), RSYNC_RSH, SSH_DEST
  local spec=$1 w n i
  local words=()
  read -r -a words <<< "$spec"
  n=${#words[@]}
  i=0
  if [ "$n" -gt 0 ] && [ "${words[0]}" = ssh ]; then
    i=1
  fi
  [ "$n" -gt "$i" ] || die "ssh 대상이 비었다. 예: \"ssh -p 12345 root@1.2.3.4\" 또는 root@1.2.3.4"
  SSH_DEST=${words[$((n - 1))]}
  if ! printf '%s' "$SSH_DEST" | grep -Eq '^[A-Za-z0-9._-]+(@[A-Za-z0-9._-]+)?$' || [ "${SSH_DEST#-}" != "$SSH_DEST" ]; then
    die "ssh 대상의 마지막 단어가 user@host가 아니다: $SSH_DEST (vast.ai가 준 명령에서 -L 같은 포트 포워딩은 뺀다)"
  fi
  SSH_OPTS=()
  while [ "$i" -lt $((n - 1)) ]; do
    w=${words[$i]}
    case "$w" in
      -L|-R|-D|-L*|-R*|-D*|-N|-f) die "ssh 옵션 ${w}는 받지 않는다 (포트 포워딩, 백그라운드 없이 준다)" ;;
      *[\'\"\\]*) die "ssh 옵션에 따옴표나 역슬래시가 있다: $w" ;;
    esac
    SSH_OPTS+=("$w")
    i=$((i + 1))
  done
  SSH_CMD=(ssh ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$SSH_DEST")
  RSYNC_RSH="ssh${SSH_OPTS[*]+ ${SSH_OPTS[*]}}"
}

remote_bash() {  # remote_bash 인자... < 스크립트: 인스턴스의 bash로 표준 입력의 스크립트를 돌린다
  "${SSH_CMD[@]}" "bash -s -- $(quote_args "$@")"
}

push_dir_files() {  # push_dir_files 로컬폴더 원격폴더 접두어: inputs.sha256의 그 접두어 파일 가운데 원격에 없는 것만
  # rsync로 올리고(이미 있으면 sha256이 같아야 한다. 덮어쓰지 않는다) 원격에서 모두 다시 대조한다
  local local_dir=$1 remote_dir=$2 prefix=$3 missing f sha
  local pairs=()
  while read -r sha f; do
    pairs+=("$sha" "$f")
  done <<< "$(expected_lines "$prefix")"
  missing=$(remote_bash "$remote_dir" "${pairs[@]}" <<'EOF'
set -euo pipefail
dir=$1
shift
command -v rsync >/dev/null 2>&1 || { echo "[인스턴스] 멈춤: rsync가 없다. 먼저 push_code.sh를 돌린다" >&2; exit 1; }
mkdir -p "$dir"
while [ "$#" -gt 0 ]; do
  sha=$1 name=$2
  shift 2
  if [ -e "$dir/$name" ]; then
    got=$(sha256sum "$dir/$name" | awk '{print $1}')
    if [ "$got" != "$sha" ]; then
      echo "[인스턴스] 멈춤: $dir/${name}이 이미 있는데 sha256($got)이 기대 값과 다르다. 덮어쓰지 않는다" >&2
      exit 1
    fi
    echo "[인스턴스] 이미 있고 같다: $dir/$name" >&2
  else
    echo "$name"
  fi
done
EOF
)
  if [ -n "$missing" ]; then
    local srcs=()
    for f in $missing; do
      srcs+=("$local_dir/$f")
    done
    say "올린다: $(printf '%s ' $missing)-> $remote_dir/"
    rsync --ignore-existing --times --progress -e "$RSYNC_RSH" "${srcs[@]}" "$SSH_DEST:$remote_dir/"
  else
    say "올릴 파일이 없다 (인스턴스에 모두 있고 같다)"
  fi
  remote_bash "$remote_dir" "${pairs[@]}" <<'EOF'
set -euo pipefail
dir=$1
shift
cd "$dir"
while [ "$#" -gt 0 ]; do
  printf '%s  %s\n' "$1" "$2"
  shift 2
done | sha256sum -c -
echo "[인스턴스] ${dir}의 sha256이 모두 기대 값과 같다"
EOF
}

local_repo_root() {  # 이 스크립트가 든 저장소의 루트 (Mac)
  git -C "$REMOTE_SCRIPTS_DIR" rev-parse --show-toplevel
}

use_poll_ssh() {  # parse_ssh_target 뒤에: 상태 읽기와 가져오기용 옵션(SSH_POLL_OPTS)을 사용자 옵션 앞에 붙인다 (앞 값이 이긴다)
  local opts=()
  read -r -a opts <<< "$SSH_POLL_OPTS"
  SSH_CMD=(ssh "${opts[@]}" ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$SSH_DEST")
  RSYNC_RSH="ssh $SSH_POLL_OPTS${SSH_OPTS[*]+ ${SSH_OPTS[*]}}"
}

resolve_local_dest() {  # resolve_local_dest 폴더: 받을 로컬 폴더의 절대 경로를 LOCAL_DEST에 둔다. 부모 폴더가 있어야 하고,
  # 저장소 안이면 .gitignore가 빼는 위치만 받는다 (저장소에 파일이 생기면 작업 트리가 dirty가 된다)
  local dest=$1 parent repo_real rel
  parent=$(dirname "$dest")
  [ -d "$parent" ] || die "${parent}가 없다"
  LOCAL_DEST=$(cd "$parent" && pwd -P)/$(basename "$dest")
  repo_real=$(cd "$(local_repo_root)" && pwd -P)
  case "$LOCAL_DEST/" in
    "$repo_real/"*)
      rel=${LOCAL_DEST#"$repo_real/"}
      [ "$rel" != "$LOCAL_DEST" ] && git -C "$repo_real" check-ignore -q "$rel/" \
        || die "${LOCAL_DEST}는 저장소 안이고 .gitignore가 빼는 위치가 아니다. 저장소 밖 폴더를 준다"
      ;;
  esac
}

# ---------- 조건, 작업, 게이트 ----------
condition_config() {  # condition_config 조건: 그 조건의 설정 파일 (저장소 루트 기준). 모르는 조건이면 1
  case "$1" in
    p1) printf 'configs/v2_p1.yaml' ;;
    p2) printf 'configs/v2_p2.yaml' ;;
    *) return 1 ;;
  esac
}

final_run_group() { printf '%s%s' "$RUN_GROUP_FINAL_PREFIX" "$1"; }  # final_run_group 조건: final_p1, final_p2

gate_file() {  # gate_file 조건: final_cv.sh가 그 조건의 15쌍(30회)이 모두 complete로 끝났을 때만 한 번 쓰는 게이트 파일
  printf '%s/%s_gate.json' "$LOG_DIR" "$(final_run_group "$1")"
}

job_command() {  # job_command 작업: launch.sh가 tmux 안에서 bash로 돌리는 스크립트와 인자를 JOB_CMD 배열에 둔다
  case "$1" in
    pilot) JOB_CMD=(scripts/remote/pilot.sh) ;;
    final_p1) JOB_CMD=(scripts/remote/final_cv.sh p1) ;;
    final_p2) JOB_CMD=(scripts/remote/final_cv.sh p2) ;;
    evaluate) JOB_CMD=(scripts/remote/evaluate.sh) ;;
    e1) JOB_CMD=(scripts/e1/remote_e1.sh) ;;
    e3_l|e3_w|e3_t) JOB_CMD=(scripts/e3/train_e3.sh "$1") ;;
    eval_e3_l|eval_e3_w|eval_e3_t) JOB_CMD=(scripts/e3/eval_e3.sh "${1#"$E3_EVAL_JOB_PREFIX"}") ;;
    *) return 1 ;;
  esac
}

e3_inputs() {  # e3_inputs 실험: 그 실험의 값을 E3_* 변수에 둔다 (export하지 않는다). 모르는 실험이면 1
  # E3_CONFIG 설정 파일, E3_GATE 게이트 파일, E3_TRAIN_PREFIX와 E3_TRAIN_ENV 학습 캐시 폴더(/workspace/inputs/<접두어>)와
  # 그 위치 환경변수(설정 cache.dir_env), E3_MELD_PREFIX와 E3_MELD_ENV, E3_RAVDESS_PREFIX와 E3_RAVDESS_ENV 평가 캐시
  # (평가 하위 프로세스에만 준다). 디스크 어림(운영 값, MiB): E3_RUN_MIB 실행 폴더 하나(last.pt, best.pt, 기록),
  # E3_EXPORT_MIB 한 쌍의 내보내기 zip(best.pt 둘과 기록), E3_EVAL_INPUT_MIB 나중에 올릴 평가 캐시, E3_MIN_FREE_MIB 설정의
  # stage4.min_free_bytes (없으면 run_final_cv.py의 기본 2 GiB)
  case "$1" in
    e3_l)  # log-mel 발화 평균 레벨 정규화. v2 캐시를 그대로 쓴다 (ResNet18: last.pt 약 128 MB, best.pt 약 43 MB)
      E3_TRAIN_PREFIX=logmel E3_TRAIN_ENV=LOGMEL_CACHE_DIR
      E3_MELD_PREFIX=meld_logmel E3_MELD_ENV=MELD_LOGMEL_CACHE_DIR
      E3_RAVDESS_PREFIX=ravdess_logmel E3_RAVDESS_ENV=RAVDESS_LOGMEL_CACHE_DIR
      E3_RUN_MIB=200 E3_EXPORT_MIB=100 E3_EVAL_INPUT_MIB=510 E3_MIN_FREE_MIB=2048
      ;;
    e3_w)  # WavLM base plus (약 9천4백만 개 가중치: best.pt 약 360 MiB, last.pt 약 1.05 GiB)
      E3_TRAIN_PREFIX=crema_wave E3_TRAIN_ENV=CREMA_WAVE_CACHE_DIR
      E3_MELD_PREFIX=meld_wave E3_MELD_ENV=MELD_WAVE_CACHE_DIR
      E3_RAVDESS_PREFIX=ravdess_wave E3_RAVDESS_ENV=RAVDESS_WAVE_CACHE_DIR
      E3_RUN_MIB=1500 E3_EXPORT_MIB=800 E3_EVAL_INPUT_MIB=320 E3_MIN_FREE_MIB=4096
      ;;
    e3_t)  # AST AudioSet (약 8천6백만 개 가중치: best.pt 약 330 MiB, last.pt 약 1 GiB)
      E3_TRAIN_PREFIX=ast_fbank E3_TRAIN_ENV=AST_FBANK_CACHE_DIR
      E3_MELD_PREFIX=meld_ast_fbank E3_MELD_ENV=MELD_AST_FBANK_CACHE_DIR
      E3_RAVDESS_PREFIX=ravdess_ast_fbank E3_RAVDESS_ENV=RAVDESS_AST_FBANK_CACHE_DIR
      E3_RUN_MIB=1500 E3_EXPORT_MIB=800 E3_EVAL_INPUT_MIB=520 E3_MIN_FREE_MIB=4096
      ;;
    *) return 1 ;;
  esac
  E3_CONFIG=configs/$1.yaml
  E3_GATE=$LOG_DIR/$1_gate.json
}

# ---------- 게이트 파일 (final_cv.sh가 조건마다 쓰고 push_meld.sh, evaluate.sh, final_cv.sh p2가 읽는다) ----------
GATE_FORMAT=tone_emotion_v2_remote_final_gate_v1
GATE_CHECK_PY=$(cat <<'PY'
import json, sys
try:
    g = json.loads(sys.stdin.read())
except ValueError as e:
    print(f"게이트 파일을 읽을 수 없다 ({e})")
    sys.exit(1)
if not isinstance(g, dict):
    print("게이트 파일이 JSON 객체가 아니다")
    sys.exit(1)
bad = []
want = {"format": sys.argv[1], "condition": sys.argv[2], "passed": True, "run_final_cv_exit_code": 0,
        "all_complete": True, "invocation_exit_code": 0, "dry_run": False}
for k, v in want.items():
    if g.get(k) != v or type(g.get(k)) is not type(v):
        bad.append(f"{k} {g.get(k)!r} (통과 조건 {v!r})")
if len(sys.argv) > 3 and g.get("commit") != sys.argv[3]:
    bad.append(f"commit {g.get('commit')!r}가 지금 저장소의 커밋 {sys.argv[3]}와 다르다")
if bad:
    print("게이트 통과가 아니다: " + "; ".join(bad))
    sys.exit(1)
print(f"게이트 통과 ({g.get('condition')}): 커밋 {g.get('commit')}, 쌍 {g.get('counts')}, {g.get('created_at')}")
PY
)

gate_check() {  # gate_check 파이썬명령 조건 [커밋] < 게이트 JSON: 그 조건의 통과(종료 코드 0, all_complete true,
  # dry-run 아님) 기록이면 0
  local py=$1
  shift
  $py -c "$GATE_CHECK_PY" "$GATE_FORMAT" "$@"
}

# 본 실행 게이트 판정 (final_cv.sh 단계 5, scripts/e3/train_e3.sh 단계 5). 인자: 상태 파일, run_final_cv 종료 코드, 커밋,
# 시도 기록 파일, 게이트 파일, 형식, 로그 파일, --require-record 값, 조건, 설정 파일, run group, 근거 (rule 문장에 넣는다).
# 이번 시도의 판정을 시도 기록에 새로 쓰고, 통과일 때만 게이트 파일을 한 번 쓴다 (둘 다 덮어쓰지 않는다)
FINAL_GATE_PY=$(cat <<'PY'
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path

status_path, code, commit, attempt_path, gate_path, fmt, log_file, required, cond, config, group, basis = sys.argv[1:13]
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
               f"실행이 --require-record {required}로 돌았다 ({basis}). 통과일 때만 게이트 파일을 한 번 쓴다"}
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
)

write_final_gate() {  # write_final_gate 인자 12개 (FINAL_GATE_PY와 같은 순서): 판정하고 통과면 게이트 파일을 쓴다. 통과가 아니면 1.
  # use_uv 뒤에 부른다
  [ "$#" -eq 12 ] || die "write_final_gate의 인자가 12개가 아니다 ($#개)"
  uv run --frozen python -c "$FINAL_GATE_PY" "$@"
}

# ---------- 인스턴스 쪽 ----------
require_no_eval_inputs() {  # E3 학습용: 평가 캐시 폴더(MELD, RAVDESS, 세 입력 종류 모두)가 /workspace/inputs에 없고 그 위치
  # 환경변수가 셸에 없어야 한다 (학습은 평가 데이터를 읽지 않는다. design.md 9절)
  local p n
  for p in $E3_EVAL_PREFIXES; do
    [ ! -e "$INPUTS_DIR/$p" ] || die "${INPUTS_DIR}/${p}가 있다. 평가 캐시는 E3 학습을 모두 끝내고 게이트를 통과한 뒤에만 올린다 (design.md 9절). 학습을 시작하지 않는다"
  done
  for n in $E3_EVAL_ENVS; do
    [ -z "${!n+x}" ] || die "환경변수 ${n}가 있다. 학습 셸에서는 빼고 실행한다"
  done
}

require_no_meld() {  # 학습 스크립트용: MELD 캐시 폴더가 없고 MELD 캐시 환경변수가 없어야 한다 (학습은 MELD를 읽지 않는다)
  [ ! -e "$MELD_CACHE_REMOTE" ] || die "${MELD_CACHE_REMOTE}가 있다. MELD 캐시는 P1과 P2 본 실행 게이트를 통과한 뒤 평가 전에만 올린다 (design.md 9절). 학습을 시작하지 않는다"
  [ -z "${!MELD_ENV_NAME+x}" ] || die "환경변수 ${MELD_ENV_NAME}가 있다. 학습 셸에서는 빼고 실행한다"
}

use_uv() {  # 고정한 uv를 PATH 앞에 둔다. 버전이 다르면 die
  [ -x "$UV_DIR/uv" ] || die "$UV_DIR/uv가 없다. 먼저 scripts/remote/setup.sh를 실행한다"
  PATH=$UV_DIR:$PATH
  export PATH
  local v
  v=$(uv --version | awk '{print $2}')
  [ "$v" = "$UV_VERSION" ] || die "uv 버전 ${v}가 고정 값 ${UV_VERSION}과 다르다"
}

require_repo_root() {  # 지금 폴더가 /workspace/repo_<HEAD 앞 12자리>의 저장소 루트인지. REPO_ROOT, COMMIT을 정한다
  local top
  top=$(git rev-parse --show-toplevel 2>/dev/null) || die "git 저장소 안에서 실행한다 (cd $REPO_PREFIX<커밋 12자리>)"
  [ "$top" = "$(pwd -P)" ] || die "저장소 루트에서 실행한다: cd $top"
  COMMIT=$(git rev-parse HEAD)
  REPO_ROOT=$top
  [ "$REPO_ROOT" = "$REPO_PREFIX${COMMIT:0:12}" ] || die "저장소 폴더 ${REPO_ROOT}가 $REPO_PREFIX${COMMIT:0:12}가 아니다 (push_code.sh로 만든 폴더에서 실행한다)"
}

require_clean_tree() {  # require_clean_tree 제목: git status --porcelain --untracked-files=all이 비어야 한다
  local out
  out=$(git status --porcelain --untracked-files=all) || die "$1: git status가 실패했다"
  [ -z "$out" ] || die "$1: 저장소 작업 트리에 커밋되지 않은 변경이나 새 파일이 있다:
$out"
  say "$1: 저장소 작업 트리에 변경과 새 파일이 없다"
}

instance_env() {  # instance_env 이름: 지금 환경변수, 없으면 /proc/1/environ (컨테이너를 만들 때 준 값)에서 읽는다
  local name=$1 v=${!1:-}
  if [ -z "$v" ] && [ -r /proc/1/environ ]; then
    v=$(tr '\0' '\n' < /proc/1/environ | awk -v n="$name" 'index($0, n "=") == 1 { print substr($0, length(n) + 2); exit }')
  fi
  printf '%s' "$v"
}

container_image() {  # 인스턴스를 만들 때 준 이미지 참조. 없거나 고정 값과 다르면 die
  local img
  img=$(instance_env "$IMAGE_ENV_NAME")
  [ -n "$img" ] || die "환경변수 ${IMAGE_ENV_NAME}가 없다. 인스턴스를 만들 때 $IMAGE_ENV_NAME=${CONTAINER_IMAGE_EXPECTED}를 넣는다"
  [ "$img" = "$CONTAINER_IMAGE_EXPECTED" ] || die "$IMAGE_ENV_NAME=${img}가 고정한 이미지 ${CONTAINER_IMAGE_EXPECTED}와 다르다"
  printf '%s' "$img"
}

gpu_lines() {  # index, name, driver_version, memory.total (nvidia-smi)
  nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader
}

# head로 자르지 않는다: head가 먼저 끝나면 앞 명령이 SIGPIPE(141)를 받고 pipefail 때문에 실패한다 (2026-12-11 인스턴스에서 실제로 일어났다)
driver_version() { gpu_lines | awk -F', ' 'NR == 1 {print $3}'; }
# 드라이버의 CUDA 버전. 옛 nvidia-smi는 "CUDA Version: 13.2", 615 계열부터는 "CUDA UMD Version: 13.4"로 출력한다
cuda_driver_version() { nvidia-smi | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9.]*\).*/\2/p' | awk 'NR == 1'; }

require_two_gpus() {  # GPU 2개, 이름이 같다 (A는 cuda:0, B는 cuda:1)
  local lines n names
  lines=$(gpu_lines) || die "nvidia-smi가 실패했다"
  n=$(printf '%s\n' "$lines" | grep -c .)
  [ "$n" -eq 2 ] || die "GPU가 2개가 아니다 (${n}개): $lines"
  names=$(printf '%s\n' "$lines" | awk -F', ' '{print $2}' | sort -u | grep -c .)
  [ "$names" -eq 1 ] || die "두 GPU의 이름이 다르다: $lines"
}

build_record_args() {  # 학습 명령에 붙이는 --record (src.train의 external 기록). RECORD_ARGS 배열
  local img drv cuda inst
  img=$(container_image) || exit 1
  drv=$(driver_version)
  cuda=$(cuda_driver_version)
  [ -n "$drv" ] && [ -n "$cuda" ] || die "nvidia-smi에서 드라이버 버전이나 CUDA 버전을 읽지 못했다"
  inst=$(instance_env VAST_CONTAINERLABEL)
  [ -n "$inst" ] || inst=$(instance_env CONTAINER_ID)
  RECORD_ARGS=(--record "container_image=$img" --record "nvidia_driver=$drv" --record "cuda_driver=$cuda"
               --record "instance=${inst:-unknown}" --record "runner=scripts/remote/$SCRIPT_NAME")
}

start_log() {  # start_log 이름: 이 스크립트의 출력을 /workspace/logs/<이름>_<UTC>.log에도 쓴다. STEPS_FILE도 정한다
  mkdir -p "$LOG_DIR"
  local stamp
  stamp=$(utc_stamp)
  LOG_FILE=$LOG_DIR/$1_$stamp.log
  STEPS_FILE=$LOG_DIR/$1_${stamp}_steps.tsv
  (set -C; : > "$LOG_FILE") 2>/dev/null || die "${LOG_FILE}가 이미 있다"
  (set -C; printf 'utc\tstep\texit_code\n' > "$STEPS_FILE") 2>/dev/null || die "${STEPS_FILE}가 이미 있다"
  exec > >(tee -a "$LOG_FILE") 2>&1
  say "출력 기록 $LOG_FILE, 단계별 종료 코드 $STEPS_FILE"
}

run_step() {  # run_step 제목 "허용 코드" 명령...: 돌리고 종료 코드를 STEPS_FILE에 남긴다. 허용 밖이면 die. STEP_CODE
  local title=$1 ok=$2 code=0 t0=$SECONDS
  shift 2
  printf '===== %s =====\n$ %s\n' "$title" "$(quote_args "$@")"
  "$@" || code=$?
  printf -- '----- %s: 종료 코드 %s, %s초 -----\n' "$title" "$code" "$((SECONDS - t0))"
  printf '%s\t%s\t%s\n' "$(utc_now)" "$title" "$code" >> "$STEPS_FILE"
  STEP_CODE=$code
  case " $ok " in
    *" $code "*) return 0 ;;
  esac
  die "$title: 종료 코드 $code (기대 $ok). 위 출력에서 원인을 확인한다. 뒤 단계는 돌지 않는다"
}

pytest_step() {  # 단계 2: 전체 pytest(CUDA 테스트 포함), test_cuda* 통과 확인, 작업 트리 확인
  local junit
  junit=$RUNS_DIR/pytest/pytest_$(utc_stamp).xml
  mkdir -p "$(dirname "$junit")"
  run_step "단계 2 pytest" "0" uv run --frozen python -m pytest -q -p no:cacheprovider -rs -o "$PYTEST_TIMEOUT_OPT" \
    "--junitxml=$junit"
  uv run --frozen python - "$junit" <<'PY' || die "CUDA 테스트(이름이 test_cuda로 시작)가 돌지 않았거나 통과하지 않았다"
import sys
import xml.etree.ElementTree as ET
cases = [c for c in ET.parse(sys.argv[1]).getroot().iter("testcase") if c.get("name", "").startswith("test_cuda")]
for case in cases:
    bad = [x.tag for x in case if x.tag in ("skipped", "failure", "error")]
    print(f"  {case.get('classname')}::{case.get('name')}: {'통과' if not bad else bad}")
sys.exit(0 if cases and not any(x.tag in ("skipped", "failure", "error") for c in cases for x in c) else 1)
PY
  require_clean_tree "단계 2 pytest 뒤"
}

instance_ready() {  # instance_ready 설정파일...: 인스턴스 쪽 학습과 평가 스크립트의 공통 시작 확인 (저장소, 작업 트리,
  # 설정 파일, uv, 이미지, GPU, CREMA-D 캐시)
  local c
  require_repo_root
  require_clean_tree "시작 전"
  [ "$#" -gt 0 ] || die "instance_ready에 설정 파일을 주지 않았다"
  for c in "$@"; do
    [ -f "$c" ] || die "설정 파일 ${c}가 저장소에 없다 (v2 설정이 든 커밋인지 확인한다)"
  done
  use_uv
  container_image >/dev/null
  require_two_gpus
  check_dir_sha "$CACHE_REMOTE" logmel
  export LOGMEL_CACHE_DIR=$CACHE_REMOTE HF_WEIGHTS_DIR=$HF_WEIGHTS_REMOTE PYTHONUNBUFFERED=1
}

e3_train_cache() {  # e3_train_cache (e3_inputs 뒤): 그 실험의 학습 캐시를 sha256 목록과 대조하고 위치 환경변수를 export한다
  local dir=$INPUTS_DIR/$E3_TRAIN_PREFIX
  check_dir_sha "$dir" "$E3_TRAIN_PREFIX"
  export "$E3_TRAIN_ENV=$dir"
}

disk_free_mib() {  # disk_free_mib 폴더: 그 폴더가 든 파일 시스템의 남은 공간 (MiB)
  df -Pk "$1" | awk 'NR == 2 { print int($4 / 1024) }'
}

used_mib() {  # used_mib 경로...: 있는 경로의 크기 합 (MiB, du)
  local p k=0
  for p in "$@"; do
    [ -e "$p" ] || continue
    k=$((k + $(du -sk "$p" | awk '{print $1}')))
  done
  printf '%s' "$((k / 1024))"
}

e3_disk_check() {  # e3_disk_check 실험 (e3_inputs 뒤): 그 실험이 끝까지 쓸 공간 어림을 출력하고, 남은 공간이 모자라면 die.
  # 필요 = 실행 10개 x E3_RUN_MIB + 내보내기 5쌍 x E3_EXPORT_MIB + 평가 캐시 E3_EVAL_INPUT_MIB + 여유 하한 E3_MIN_FREE_MIB.
  # 이 실험이 이미 쓴 공간(실행 폴더 <RUNS_FINAL_DIR>/<실험>, 내보내기 zip final_cv_<실험>_*.zip)은 뺀다 (이어 갈 때).
  # 캐시와 가중치는 이미 올라와 있어 남은 공간에 반영되어 있다
  local exp=$1 total used need free
  total=$((10 * E3_RUN_MIB + 5 * E3_EXPORT_MIB + E3_EVAL_INPUT_MIB + E3_MIN_FREE_MIB))
  used=$(used_mib "$RUNS_FINAL_DIR/$exp" "$EXPORT_DIR"/final_cv_"$exp"_*.zip)
  need=$((total - used))
  [ "$need" -ge "$E3_MIN_FREE_MIB" ] || need=$E3_MIN_FREE_MIB
  free=$(disk_free_mib "$WS")
  say "디스크 어림 ($exp): 실행 10개 x ${E3_RUN_MIB} MiB + 내보내기 5쌍 x ${E3_EXPORT_MIB} MiB + 평가 캐시 ${E3_EVAL_INPUT_MIB} MiB + 여유 하한 ${E3_MIN_FREE_MIB} MiB = ${total} MiB. 이 실험이 이미 쓴 공간 ${used} MiB. 더 필요한 공간 ${need} MiB, ${WS}의 남은 공간 ${free} MiB"
  [ "$free" -ge "$need" ] || die "${WS}의 남은 공간 ${free} MiB가 ${exp}에 필요한 ${need} MiB보다 작다. 시작하지 않는다 (디스크가 더 큰 인스턴스를 쓰거나 다른 실험의 파일을 Mac으로 가져와 정리한 뒤 다시 돌린다)"
}

# ---------- 평가 산출물 내보내기 (evaluate.sh, scripts/e3/eval_e3.sh) ----------
EVAL_EXPORT_PY=$(cat <<'PY'
import hashlib, json, os, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path

MANIFEST = "evaluation_export_manifest.json"
eval_dir, zip_path, base, note = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


entries = []
for name in sys.argv[5:]:
    p = eval_dir / name
    if not p.is_file():
        sys.exit(f"{p}가 없다. 평가 산출물을 내보내지 않는다")
    entries.append({"path": p.relative_to(base).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)})
if zip_path.exists():
    try:
        with zipfile.ZipFile(zip_path) as zf:
            old = json.loads(zf.read(MANIFEST).decode("utf-8")).get("files")
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as e:
        sys.exit(f"{zip_path}가 이미 있는데 읽을 수 없다 ({type(e).__name__}). 덮어쓰지 않는다")
    if old != entries:
        sys.exit(f"{zip_path}가 이미 있는데 지금 평가 파일과 내용이 다르다. 덮어쓰지 않는다. 사람이 확인한다")
    print(f"{zip_path}가 이미 있고 지금 평가 파일과 같다")
    sys.exit(0)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
partial = zip_path.with_name(f".{zip_path.name}.{stamp}.{os.getpid()}.partial")
manifest = {"format": "tone_emotion_v2_evaluation_export_v1", "created_at": datetime.now(timezone.utc).isoformat(),
            "files": entries, "note": note}
with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
    for e in entries:
        zf.write(base / e["path"], e["path"])
    zf.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=1))
if zip_path.exists():
    sys.exit(f"{zip_path}가 쓰는 도중 생겼다. 덮어쓰지 않는다 ({partial}를 남겼다)")
os.rename(partial, zip_path)
print(f"내보냈다: {zip_path} (파일 {len(entries)}개, {zip_path.stat().st_size:,} bytes, sha256 {sha256_file(zip_path)})")
PY
)

export_eval_files() {  # export_eval_files 폴더 zip이름 설명 파일 이름들: 폴더의 파일을 파일 목록 manifest(RUNS_DIR 기준 경로,
  # 크기, sha256)와 함께 EXPORT_DIR/zip이름으로 묶는다. 이미 있는 zip은 manifest가 지금 파일과 같을 때만 그대로 두고 다르면
  # 멈춘다 (덮어쓰지 않는다). use_uv 뒤에 부른다
  local dir=$1 zip=$EXPORT_DIR/$2 note=$3
  shift 3
  uv run --frozen python -c "$EVAL_EXPORT_PY" "$dir" "$zip" "$RUNS_DIR" "$note" "$@"
}

# ---------- 작업 상태 파일과 프로세스 (launch.sh가 쓰고 status.sh, pull_exports.sh가 읽는다) ----------
# 아래 네 함수(latest_match, count_match, job_field, list_job_procs)는 status.sh와 pull_exports.sh가 declare -f로 원격에 보낸다.
# 그래서 이 파일의 다른 값이나 함수를 쓰지 않는다.
latest_match() {  # latest_match 파일...(glob): 있는 파일 가운데 바이트 순(LC_ALL=C)으로 마지막 (이름에 UTC 시각이 있다).
  # 없으면 빈 문자열. glob의 순서는 로캘에 따라 달라 sort로 다시 정한다 (같은 초의 _2는 뒤로 간다)
  local f
  for f in "$@"; do
    if [ -e "$f" ]; then printf '%s\n' "$f"; fi
  done | LC_ALL=C sort | awk '{ l = $0 } END { printf "%s", l }'
}

count_match() {  # count_match 파일...(glob): 있는 파일 수
  local f n=0
  for f in "$@"; do
    if [ -e "$f" ]; then n=$((n + 1)); fi
  done
  printf '%s' "$n"
}

job_field() {  # job_field 상태파일 키: 작업 상태 파일(한 줄에 키 하나)의 값. 따옴표를 떼고 null과 없는 키는 빈 문자열
  sed -n "s/^ *\"$2\": //p" "$1" 2>/dev/null \
    | awk 'NR == 1 { sub(/,$/, ""); if ($0 == "null") $0 = ""; sub(/^"/, ""); sub(/"$/, ""); print }'
}

list_job_procs() {  # list_job_procs proc폴더: 학습, 평가, 작업 스크립트 프로세스를 "pid 명령" 줄로. proc 폴더가 없으면 2
  # 찾는 것 (명령의 인자 하나가 이것과 같거나 이것으로 끝난다): src.train, src.evaluate, run_pair.py, run_final_cv.py,
  # eval_ravdess.py, scripts/remote/의 setup.sh, pilot.sh, final_cv.sh, evaluate.sh, scripts/e1/remote_e1.sh,
  # scripts/e3/train_e3.sh, scripts/e3/eval_e3.sh. ps가 없어도 되게 <proc>/<pid>/cmdline을 읽는다
  local proc=$1 f pid a hit
  [ -d "$proc" ] || return 2
  for f in "$proc"/[0-9]*/cmdline; do
    [ -r "$f" ] || continue
    pid=${f%/cmdline}
    pid=${pid##*/}
    [ "$pid" != "$$" ] || continue
    hit=0
    while IFS= read -r -d '' a || [ -n "$a" ]; do
      case "$a" in
        src.train|src.evaluate|*run_pair.py|*run_final_cv.py|*eval_ravdess.py|*scripts/remote/setup.sh|\
*scripts/remote/pilot.sh|*scripts/remote/final_cv.sh|*scripts/remote/evaluate.sh|*scripts/e1/remote_e1.sh|\
*scripts/e3/train_e3.sh|*scripts/e3/eval_e3.sh) hit=1 ;;
      esac
    done 2>/dev/null < "$f"
    if [ "$hit" = 1 ]; then
      printf '%s %s\n' "$pid" "$(tr '\0' ' ' 2>/dev/null < "$f")"
    fi
  done
  return 0
}

json_str() {  # json_str 값: JSON 문자열. 빈 값은 null. 제어 문자는 뺀다
  local s
  s=$(printf '%s' "$1" | tr -d '\000-\037')
  if [ -z "$s" ]; then
    printf 'null'
    return 0
  fi
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  printf '"%s"' "$s"
}

json_int() {  # json_int 값: 정수면 그대로, 아니면 null
  case "$1" in
    ''|*[!0-9]*) printf 'null' ;;
    *) printf '%s' "$1" ;;
  esac
}

job_state_json() {  # job_state_json 상태 종료코드 신호 끝난시각: 작업 상태 JSON (한 줄에 키 하나. job_field가 읽는다)
  # 전역: JOB, JOB_SCRIPT(스크립트와 인자 한 줄), COMMIT, REPO_ROOT, SESSION, STATE, STARTED_AT
  printf '{\n'
  printf ' "format": %s,\n' "$(json_str "$JOB_STATE_FORMAT")"
  printf ' "job": %s,\n' "$(json_str "$JOB")"
  printf ' "script": %s,\n' "$(json_str "$JOB_SCRIPT")"
  printf ' "commit": %s,\n' "$(json_str "$COMMIT")"
  printf ' "repo": %s,\n' "$(json_str "$REPO_ROOT")"
  printf ' "tmux_session": %s,\n' "$(json_str "$SESSION")"
  printf ' "state_file": %s,\n' "$(json_str "$STATE")"
  printf ' "status": %s,\n' "$(json_str "$1")"
  printf ' "exit_code": %s,\n' "$(json_int "$2")"
  printf ' "signal": %s,\n' "$(json_str "$3")"
  printf ' "started_at": %s,\n' "$(json_str "$STARTED_AT")"
  printf ' "ended_at": %s,\n' "$(json_str "$4")"
  printf ' "updated_at": %s\n' "$(json_str "$(utc_now)")"
  printf '}\n'
}

write_job_state() {  # write_job_state 상태 종료코드 신호 끝난시각: STATE를 임시 파일(새 파일)에 쓴 뒤 mv로 바꾼다 (원자적 갱신)
  local tmp
  tmp=$(dirname "$STATE")/.$(basename "$STATE").$$.tmp
  (set -C; job_state_json "$@" > "$tmp") || return 1
  mv "$tmp" "$STATE"
}

# ---------- 실패 요약 (작업 스크립트가 끝날 때, status.sh) ----------
# 인자: 기준 시각(epoch 초. 0이면 모든 기록) 실행폴더... 그 아래 failure.json(실행 폴더, run_meta.json의 커밋과 run group,
# fold, seed, 모델, 원인), pair_result.json(모드와 종료 코드), Final CV 실패 기록(final_cv_failures)을 기준 시각 뒤에 생기거나
# 바뀐 것만 보인다. 표준 라이브러리만 쓴다 (인스턴스에 시스템 python3가 없어 uv의 Python으로 돈다). 읽기만 한다.
FAILURE_SUMMARY_PY=$(cat <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

since = float(sys.argv[1])
roots = [Path(p) for p in sys.argv[2:]]
KINDS = ("failure.json", "pair_result.json", "Final CV 실패 기록")


def load(p):
    try:
        obj = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def short(v, n=400):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + " ..."


def rel(p, root):
    return p.relative_to(root.parent).as_posix()


found = {k: [] for k in KINDS}
older = dict.fromkeys(KINDS, 0)
for root in roots:
    if not root.is_dir():
        continue
    cands = [(KINDS[0], p) for p in root.rglob("failure.json")]
    cands += [(KINDS[1], p) for p in root.rglob("pair_result.json")]
    cands += [(KINDS[2], p) for p in root.glob("*/final_cv_failures/*.json")]
    for kind, p in sorted(cands, key=lambda x: str(x[1])):
        try:
            if not p.is_file():
                continue
            new = p.stat().st_mtime >= since
        except OSError:
            continue
        if new:
            found[kind].append((root, p))
        else:
            older[kind] += 1

where = ", ".join(str(r) for r in roots)
if since > 0:
    t0 = datetime.fromtimestamp(since, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"기준: 이번 작업 시작({t0}) 뒤에 생기거나 바뀐 기록 ({where} 아래)")
else:
    print(f"기준: 모든 기록 ({where} 아래)")

fails = found[KINDS[0]]
print(f"failure.json {len(fails)}개" + ("" if fails else " (없음)"))
for root, p in fails:
    f = load(p) or {}
    run = p.parent
    meta = load(run / "run_meta.json")
    print(f"  {rel(run, root)}")
    if meta is None:
        print("    run_meta.json이 없거나 읽을 수 없다")
    else:
        sessions = meta.get("sessions") or [{}]
        last = sessions[-1] if isinstance(sessions[-1], dict) else {}
        code = last.get("code") or meta.get("code") or {}
        end = last.get("end") or {}
        commit = str(code.get("commit"))[:12] + (" (dirty)" if code.get("dirty") else "")
        print(f"    커밋 {commit}, run group {meta.get('run_group')}, fold {meta.get('fold_id')}, "
              f"seed {meta.get('seed')}, 모델 {meta.get('model_type')}, 세션 {len(sessions)}개 "
              f"(마지막 {end.get('status')}, epoch {end.get('last_epoch')})")
    print(f"    원인: where {f.get('where')}, epoch {f.get('epoch')}, step {f.get('step')}, time {f.get('time')}")
    if f.get("violations"):
        print(f"    violations {short(f.get('violations'))}")
    if f.get("values"):
        print(f"    values {short(f.get('values'))}")

pairs = found[KINDS[1]]
objs = [(root, p, load(p)) for root, p in pairs]
bad = [x for x in objs if x[2] is None or x[2].get("exit_code") != 0]
print(f"pair_result.json {len(pairs)}개, 그 가운데 종료 코드가 0이 아닌 것 {len(bad)}개")
for root, p, o in objs:
    if o is None:
        print(f"  {rel(p, root)}: 읽을 수 없다")
        continue
    procs = o.get("processes") or {}
    codes = []
    for m in ("A", "B"):
        pm = procs.get(m) or {}
        codes.append(f"{m} {pm.get('returncode')}")
    timeout = o.get("timeout") or {}
    mism = (o.get("pair_check") or {}).get("mismatches") or []
    extra = (", 시간 상한 초과" if timeout.get("timed_out") else "") + (f", 대조 불일치 {len(mism)}개" if mism else "")
    print(f"  {rel(p.parent, root)}: 모드 {o.get('mode')}, 종료 코드 {o.get('exit_code')} "
          f"(학습 프로세스 {', '.join(codes)}{extra})")

recs = found[KINDS[2]]
print(f"Final CV 실패 기록 {len(recs)}개" + ("" if recs else " (없음)"))
for root, p in recs:
    o = load(p) or {}
    print(f"  {rel(p, root)}: fold {o.get('fold_id')}, seed {o.get('seed')}, 종류 {o.get('kind')}, "
          f"{short(o.get('reason'))}")

if since > 0:
    print("이번 작업 전부터 있던 기록: " + ", ".join(f"{k} {v}개" for k, v in older.items())
          + ". 모두 보려면 Mac에서 scripts/remote/status.sh")
PY
)

SUMMARY_PY_CMD=(uv run --frozen python)  # 작업 스크립트 안에서 실패 요약을 돌리는 Python (use_uv 뒤)

failure_summary_at_exit() {  # failure_summary_at_exit 실행폴더...: 작업이 끝날 때(멈춤 포함) 이번 작업에서 생긴 실패 기록을
  # 요약하도록 EXIT trap을 건다. start_log 뒤에 부른다. 기존 출력과 단계 기록은 바꾸지 않고 끝에 덧붙이기만 한다
  SUMMARY_T0=$(date +%s)
  SUMMARY_ROOTS=("$@")
  trap print_failure_summary EXIT
}

print_failure_summary() {  # EXIT trap: 마지막 단계 기록과 실패 요약을 출력하고 원래 종료 코드로 끝낸다
  # 신호(HUP, TERM 등)로 끝날 때는 trap 안의 $?가 0일 수 있지만 bash가 trap 뒤에 그 신호로 끝내 종료 코드는 129, 143으로
  # 남는다 (작업 상태 파일의 exit_code가 실제 값이다)
  local code=$? last=""
  trap - EXIT
  set +e
  if [ -n "${STEPS_FILE:-}" ] && [ -f "$STEPS_FILE" ]; then
    last=$(awk -F'\t' 'NR > 1 && NF >= 3 { l = $2 ", 종료 코드 " $3 " (" $1 ")" } END { print l }' "$STEPS_FILE")
  fi
  printf '===== 실패 요약 (%s, 종료 코드 %s) =====\n' "${SCRIPT_NAME:-remote}" "$code"
  printf '마지막 단계 기록: %s\n' "${last:-없음}"
  "${SUMMARY_PY_CMD[@]}" -I -X utf8 -c "$FAILURE_SUMMARY_PY" "$SUMMARY_T0" "${SUMMARY_ROOTS[@]}" </dev/null \
    || printf '실패 요약을 만들지 못했다\n'
  exit "$code"
}
