#!/usr/bin/env bash
# 추가 실험 E3(docs/design.md 14절)의 평가 캐시(MELD, RAVDESS)를 인스턴스의 /workspace/inputs/<접두어>/에 올린다. 실험마다 그
# 실험의 게이트를 통과했을 때만 올린다 (design.md 9절: 학습이 모두 끝난 뒤에만 평가 데이터를 올린다).
#
# 어디서: Mac. 인스턴스에서 train_e3.sh가 그 실험의 5쌍을 모두 complete로 끝내고 게이트 파일을 쓴 뒤에 돌린다.
#   평가 캐시가 인스턴스에 하나라도 있으면 E3 학습(train_e3.sh)은 시작하지 않는다. 그래서 세 실험(e3_l, e3_w, e3_t)을 모두
#   학습한 뒤에 올린다 (아직 게이트가 없는 실험이 있으면 알린다).
# 사용법: scripts/e3/push_e3_eval.sh "<ssh 대상>" <실험>... (실험은 e3_l, e3_w, e3_t 가운데 하나 이상)
#   로컬 캐시 위치 (common.sh의 e3_inputs. 환경변수가 없으면 <저장소>/outputs/cache/<접두어>)
#   e3_l: MELD_LOGMEL_CACHE_DIR(meld_logmel), RAVDESS_LOGMEL_CACHE_DIR(ravdess_logmel)
#   e3_w: MELD_WAVE_CACHE_DIR(meld_wave), RAVDESS_WAVE_CACHE_DIR(ravdess_wave)
#   e3_t: MELD_AST_FBANK_CACHE_DIR(meld_ast_fbank), RAVDESS_AST_FBANK_CACHE_DIR(ravdess_ast_fbank)
# 하는 일 (이 순서로. 앞 단계에서 멈추면 아무것도 올리지 않는다)
#   1. 실험마다 인스턴스의 /workspace/logs/<실험>_gate.json을 읽어 통과인지 본다: run_final_cv 종료 코드 0, 상태 파일의
#      all_complete true와 종료 코드 0, dry-run 아님. 파일이 없거나 하나라도 통과가 아니면 멈춘다.
#   2. 실험마다 로컬 MELD, RAVDESS 캐시 세 파일의 sha256을 sha256 목록(inputs.sha256, inputs_e3.sha256)과 대조한다.
#   3. 인스턴스에 없는 파일만 rsync로 올린다 (이미 있으면 sha256이 같아야 한다. 덮어쓰지 않는다).
#   4. 인스턴스에서 세 파일의 sha256을 다시 대조한다.
# 다음 단계: 인스턴스에서 cd /workspace/repo_<동결 커밋 12자리> 뒤 bash scripts/remote/launch.sh eval_<실험>
set -euo pipefail
SCRIPT_NAME=push_e3_eval.sh
source "$(dirname "${BASH_SOURCE[0]}")/../remote/common.sh"

[ "$#" -ge 2 ] || die "사용법: scripts/e3/push_e3_eval.sh \"<ssh 대상>\" <실험>... ($E3_EXPERIMENTS 가운데 하나 이상)"
parse_ssh_target "$1"
shift
EXPS=("$@")
for e in "${EXPS[@]}"; do
  e3_inputs "$e" || die "실험 ${e}를 모른다 ($E3_EXPERIMENTS 가운데 하나)"
done

read_gate() {  # read_gate 게이트파일: 인스턴스의 게이트 JSON을 표준 출력으로. 없으면 1
  remote_bash "$1" <<'EOF'
set -euo pipefail
if [ ! -f "$1" ]; then
  echo "[인스턴스] 게이트 파일 $1이 없다 (train_e3.sh가 그 실험의 5쌍을 모두 complete로 끝내지 않았다)" >&2
  exit 1
fi
cat "$1"
EOF
}

# 1. 게이트 (먼저 본다. 실험마다)
for e in "${EXPS[@]}"; do
  e3_inputs "$e"
  say "게이트 파일 확인 ($e): $E3_GATE"
  GATE_JSON=$(read_gate "$E3_GATE") || die "게이트 파일 ${E3_GATE}를 읽지 못했다. 아무것도 올리지 않았다"
  printf '%s' "$GATE_JSON" | gate_check python3 "$e" || die "$e 게이트를 통과하지 못했다. 아무것도 올리지 않았다"
done
for e in $E3_EXPERIMENTS; do  # 아직 학습이 끝나지 않은 실험 (평가 캐시를 올리면 그 실험의 학습은 시작하지 않는다)
  e3_inputs "$e"
  if ! read_gate "$E3_GATE" >/dev/null 2>&1; then
    warn "${e}의 게이트 파일이 없다. 평가 캐시를 올리면 train_e3.sh ${e}는 시작하지 않는다 (require_no_eval_inputs)"
  fi
done

# 2. 로컬 캐시 (모두 먼저 대조한다)
REPO=$(local_repo_root)
local_dir() {  # local_dir 접두어 환경변수: 로컬 캐시 위치
  local v=${!2:-}
  printf '%s' "${v:-$REPO/outputs/cache/$1}"
}
for e in "${EXPS[@]}"; do
  e3_inputs "$e"
  check_dir_sha "$(local_dir "$E3_MELD_PREFIX" "$E3_MELD_ENV")" "$E3_MELD_PREFIX"
  check_dir_sha "$(local_dir "$E3_RAVDESS_PREFIX" "$E3_RAVDESS_ENV")" "$E3_RAVDESS_PREFIX"
done

# 3, 4. 올리기와 인스턴스에서 다시 대조
for e in "${EXPS[@]}"; do
  e3_inputs "$e"
  push_dir_files "$(local_dir "$E3_MELD_PREFIX" "$E3_MELD_ENV")" "$INPUTS_DIR/$E3_MELD_PREFIX" "$E3_MELD_PREFIX"
  push_dir_files "$(local_dir "$E3_RAVDESS_PREFIX" "$E3_RAVDESS_ENV")" "$INPUTS_DIR/$E3_RAVDESS_PREFIX" "$E3_RAVDESS_PREFIX"
  say "끝 ($e): $INPUTS_DIR/$E3_MELD_PREFIX, $INPUTS_DIR/$E3_RAVDESS_PREFIX. 다음: 인스턴스의 동결 커밋 폴더에서 bash scripts/remote/launch.sh $E3_EVAL_JOB_PREFIX$e"
done
