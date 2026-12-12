#!/usr/bin/env bash
# 인스턴스의 작업 상태를 ssh 한 번으로 읽어 보여 준다. 읽기만 한다 (인스턴스와 Mac에 아무것도 쓰지 않는다).
#
# 어디서: Mac. 작업이 tmux에서 도는 동안이나 끝난 뒤 아무 때나 (launch.sh로 시작한 작업).
# 사용법: scripts/remote/status.sh "<ssh 대상>"
# 보여 주는 것
#   tmux 세션, 작업 상태 파일(launch.sh가 쓴 /workspace/logs/job_<작업>_<UTC>.json: running이나 finished, 종료 코드, 커밋,
#   세션이 있는지. running인데 세션이 없으면 경고), 돌고 있는 학습, 평가, 작업 스크립트 프로세스(/proc에서 읽는다),
#   GPU 사용률과 메모리와 compute 프로세스, 작업별 최신 단계 기록(<작업>_<UTC>_steps.tsv)의 마지막 단계와 종료 코드와 로그
#   끝 3줄, 실패 요약(/workspace/runs_pilot와 /workspace/runs 아래 failure.json마다 실행 폴더, run_meta.json의 커밋과 run
#   group, fold, seed, 모델, where, violations, time. pair_result.json의 종료 코드. Final CV 실패 기록), 조건(P1, P2)마다
#   final_cv_status.json 요약과 게이트 파일, 추가 실험 E1(run group e1_p1)의 조각별 상태 파일과 합친 상태 파일과 게이트
#   파일, 추가 실험 E3(e3_l, e3_w, e3_t)마다 상태 파일 요약과 게이트 파일과 평가 산출물(예측, 지표, RAVDESS) 수,
#   내보내기 zip, MELD 캐시 폴더와 E3 평가 캐시 폴더가 있는지(읽기만 한다), 디스크 여유. 작업 목록은 common.sh의 JOBS와
#   EXTRA_JOBS다.
#   JSON은 인스턴스에 uv가 설치한 Python(3.12.14, 표준 라이브러리만)으로 읽는다. 시스템 python3는 없다. 그 Python이 없으면
#   (setup.sh 전) 파일 경로와 원문 일부만 보인다. 환경변수, 토큰, 키는 출력하지 않는다.
# ssh: vast.ai가 준 대상에 묻지 않고 실패하는 옵션과 시간 상한을 붙인다 (common.sh의 SSH_POLL_OPTS).
# 종료 코드
#   0   원격 상태를 끝까지 읽었다 (작업이 성공했는지와는 상관없다. 내용을 본다)
#   75  원격 상태 미확인: ssh가 실패했거나(연결 실패나 끊김, ssh 종료 코드 255) 출력이 끝까지 오지 않았다. 원격 작업이
#       죽었다는 뜻이 아니다. 잠시 뒤 다시 돌린다
#   1   사용법 오류
set -euo pipefail
SCRIPT_NAME=status.sh
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[ "$#" -eq 1 ] || die "사용법: scripts/remote/status.sh \"<ssh 대상>\""
parse_ssh_target "$1"
use_poll_ssh

# 한 조건의 final_cv_status.json과 게이트 파일 요약 (원격에서 uv의 Python으로 돈다. 읽기만 한다)
STATUS_PY=$(cat <<'PY'
import json
import sys
from pathlib import Path


def load(p):
    try:
        obj = json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def short(v, n=400):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return s if len(s) <= n else s[:n] + " ..."


status_path, gate_path = Path(sys.argv[1]), (Path(sys.argv[2]) if len(sys.argv) > 2 else None)
if not status_path.is_file():
    print(f"상태 파일 {status_path}: 없음")
else:
    st = load(status_path)
    if st is None:
        print(f"상태 파일 {status_path}: 읽을 수 없다")
    else:
        inv = st.get("invocation") or {}
        counts = {k: v for k, v in (st.get("counts") or {}).items() if v}
        print(f"상태 파일 {status_path} (갱신 {st.get('updated_at')})")
        print(f"  쌍별 상태 {counts}, all_complete {st.get('all_complete')}")
        print(f"  마지막 run_final_cv 실행: 시작 {inv.get('started_at')}, 끝 {inv.get('ended_at')}, "
              f"종료 코드 {inv.get('exit_code')}, dry-run {inv.get('dry_run')}")
        stop = inv.get("stop")
        if stop:
            detail = stop.get("detail")
            print(f"  멈춘 이유: {stop.get('reason')} (쌍 {stop.get('pair')})" + (f" {short(detail)}" if detail else ""))
        check = (st.get("environment") or {}).get("check") or {}
        if check:
            print(f"  환경 대조: {'모두 같다' if check.get('ok') else '다르다'}")
            for line in (check.get("problems") or [])[:5]:
                print(f"    - {short(line, 200)}")
if gate_path is None:
    pass
elif not gate_path.is_file():
    print(f"게이트 파일 {gate_path}: 없음")
else:
    g = load(gate_path)
    if g is None:
        print(f"게이트 파일 {gate_path}: 있음, 읽을 수 없다")
    else:
        print(f"게이트 파일 {gate_path}: 있음, passed {g.get('passed')}, 커밋 {str(g.get('commit'))[:12]}, "
              f"run_final_cv 종료 코드 {g.get('run_final_cv_exit_code')}, 쌍 {g.get('counts')}, {g.get('created_at')}")
PY
)

remote_status() {  # 원격에서 도는 스크립트: 앞에 함수와 파이썬 코드를 붙여 보낸다 (원격에서 common.sh를 읽지 않는다)
  printf 'FAILURE_SUMMARY_PY=%q\n' "$FAILURE_SUMMARY_PY"
  printf 'STATUS_PY=%q\n' "$STATUS_PY"
  declare -f latest_match count_match job_field list_job_procs
  cat <<'EOF'
set -uo pipefail
export LC_COLLATE=C
ws=$1 logs=$2 runs_pilot=$3 runs=$4 export_dir=$5 conds=$6 uv_dir=$7 pyver=$8 proc=$9
meld_cache=${10} group_prefix=${11} end_mark=${12} jobs=${13} prefix=${14} e1_group=${15} e1_gate=${16}
e3_exps=${17} inputs=${18} e3_eval_prefixes=${19}
hdr() { printf '\n== %s ==\n' "$1"; }
clip() { tr -d '\r' | cut -c 1-300; }
has_tmux=0
command -v tmux >/dev/null 2>&1 && has_tmux=1

py=""
if [ -x "$uv_dir/uv" ]; then
  py=$("$uv_dir/uv" python find --no-project --managed-python --no-python-downloads --no-cache "$pyver" </dev/null 2>/dev/null) || py=""
fi
if [ -z "$py" ] || [ ! -x "$py" ]; then
  py=$(command -v python3 2>/dev/null) || py=""
fi
printf '인스턴스 시각 %s. JSON을 읽는 Python: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${py:-없음 (setup.sh 전)}"

hdr "tmux 세션"
if [ "$has_tmux" = 1 ]; then
  s=$(tmux ls </dev/null 2>/dev/null) || s=""
  if [ -n "$s" ]; then printf '%s\n' "$s"; else echo "세션 없음"; fi
else
  echo "tmux가 없다"
fi

hdr "작업 상태 (launch.sh가 쓴 $logs/job_<작업>_<UTC>.json 가운데 최신)"
for job in $jobs; do
  f=$(latest_match "$logs"/job_"$job"_*.json)
  if [ -z "$f" ]; then
    echo "$job: 상태 파일 없음"
    continue
  fi
  st=$(job_field "$f" status)
  sess="$prefix$job"
  has="없음"
  if [ "$has_tmux" = 1 ] && tmux has-session -t "=$sess" </dev/null 2>/dev/null; then has="있음"; fi
  c=$(job_field "$f" commit)
  code=$(job_field "$f" exit_code)
  sig=$(job_field "$f" signal)
  t0=$(job_field "$f" started_at)
  t1=$(job_field "$f" ended_at)
  printf '%s: %s, 종료 코드 %s%s, 시작 %s, 끝 %s, 커밋 %s, tmux %s %s (%s, 이 작업의 상태 파일 %s개)\n' \
    "$job" "${st:-?}" "${code:-없음}" "${sig:+ (신호 $sig)}" "${t0:-?}" "${t1:-없음}" "${c:0:12}" "$sess" "$has" \
    "${f##*/}" "$(count_match "$logs"/job_"$job"_*.json)"
  if [ "$st" = running ] && [ "$has" = "없음" ]; then
    echo "  경고: 상태는 running인데 tmux 세션 ${sess}가 없다. 실행기가 종료 코드를 남기지 못하고 끝났을 수 있다 (인스턴스 재시작, 세션 강제 종료 등). 아래 단계 기록과 로그를 본다"
  fi
done

hdr "돌고 있는 학습, 평가, 작업 스크립트 프로세스 ($proc)"
p=$(list_job_procs "$proc")
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "${proc}를 읽지 못했다"
elif [ -n "$p" ]; then
  printf '%s\n' "$p" | clip
else
  echo "없음"
fi

hdr "GPU"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader </dev/null 2>&1 \
    || echo "nvidia-smi가 실패했다"
  map=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader </dev/null 2>/dev/null) || map=""
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader </dev/null 2>/dev/null) || apps=""
  if [ -n "$apps" ]; then
    printf '%s\n' "$apps" | GPU_MAP="$map" awk -F', ' '
      BEGIN { n = split(ENVIRON["GPU_MAP"], L, "\n"); for (i = 1; i <= n; i++) { split(L[i], kv, ", "); idx[kv[2]] = kv[1] } }
      { g = ($1 in idx) ? idx[$1] : $1; print "compute: GPU " g ", pid " $2 ", " $3 ", " $4 }'
  else
    echo "compute 프로세스: 없음 (컨테이너에서는 보이지 않을 수 있다)"
  fi
else
  echo "nvidia-smi가 없다"
fi

hdr "단계 기록 (작업별 최신 $logs/<작업>_<UTC>_steps.tsv, 로그 끝 3줄)"
for job in setup $jobs; do
  s=$(latest_match "$logs"/"$job"_[0-9]*_steps.tsv)
  if [ -z "$s" ]; then
    echo "$job: 단계 기록 없음"
    continue
  fi
  n=$(awk -F'\t' 'NR > 1 && NF >= 3 { c++ } END { print c + 0 }' "$s")
  last=$(awk -F'\t' 'NR > 1 && NF >= 3 { l = $2 ", 종료 코드 " $3 " (" $1 ")" } END { print l }' "$s")
  printf '%s: %s, 기록된 단계 %s개, 마지막 %s\n' "$job" "${s##*/}" "${n:-0}" "${last:-없음}"
  l=${s%_steps.tsv}.log
  if [ -f "$l" ]; then
    echo "  ${l##*/} 끝 3줄:"
    tail -n 3 "$l" | clip | sed 's/^/    /'
  fi
done

hdr "실패 요약"
if [ -n "$py" ]; then
  "$py" -I -X utf8 -c "$FAILURE_SUMMARY_PY" 0 "$runs_pilot" "$runs" </dev/null 2>&1 || echo "실패 요약을 만들지 못했다"
else
  echo "Python이 없어 JSON 요약을 건너뛴다. failure.json과 pair_result.json의 위치와 원문 앞부분:"
  for r in "$runs_pilot" "$runs"; do
    [ -d "$r" ] || continue
    find "$r" \( -name failure.json -o -name pair_result.json \) -type f 2>/dev/null
  done | LC_ALL=C sort | while IFS= read -r f; do
    printf '  %s: %s\n' "$f" "$(tr -d '\n' < "$f" | cut -c 1-300)"
  done
fi

for c in $conds; do
  group=$group_prefix$c
  gate=$logs/${group}_gate.json
  hdr "본 실행 $c (run group $group)"
  if [ -n "$py" ]; then
    "$py" -I -X utf8 -c "$STATUS_PY" "$runs/$group/final_cv_status.json" "$gate" </dev/null 2>&1 || echo "요약을 만들지 못했다"
  else
    if [ -f "$runs/$group/final_cv_status.json" ]; then echo "상태 파일 $runs/$group/final_cv_status.json: 있음"; else echo "상태 파일: 없음"; fi
    if [ -f "$gate" ]; then echo "게이트 파일 $gate: 있음"; else echo "게이트 파일 $gate: 없음"; fi
  fi
done

hdr "추가 실험 E1 (run group $e1_group, 조각 2개를 GPU마다 하나씩 돌린 뒤 합친다)"
for f in final_cv_status_shard1of2.json final_cv_status_shard2of2.json final_cv_status.json; do
  if [ -n "$py" ] && [ "$f" = final_cv_status.json ]; then
    "$py" -I -X utf8 -c "$STATUS_PY" "$runs/$e1_group/$f" "$e1_gate" </dev/null 2>&1 || echo "요약을 만들지 못했다"
  elif [ -n "$py" ]; then
    "$py" -I -X utf8 -c "$STATUS_PY" "$runs/$e1_group/$f" </dev/null 2>&1 || echo "요약을 만들지 못했다"
  elif [ -f "$runs/$e1_group/$f" ]; then
    echo "상태 파일 $runs/$e1_group/$f: 있음"
  else
    echo "상태 파일 $runs/$e1_group/$f: 없음"
  fi
done
if [ -z "$py" ]; then
  if [ -f "$e1_gate" ]; then echo "게이트 파일 $e1_gate: 있음"; else echo "게이트 파일 $e1_gate: 없음"; fi
fi

for e in $e3_exps; do
  hdr "추가 실험 E3 $e (run group $e)"
  if [ -n "$py" ]; then
    "$py" -I -X utf8 -c "$STATUS_PY" "$runs/$e/final_cv_status.json" "$logs/${e}_gate.json" </dev/null 2>&1 || echo "요약을 만들지 못했다"
  else
    if [ -f "$runs/$e/final_cv_status.json" ]; then echo "상태 파일 $runs/$e/final_cv_status.json: 있음"; else echo "상태 파일: 없음"; fi
    if [ -f "$logs/${e}_gate.json" ]; then echo "게이트 파일 $logs/${e}_gate.json: 있음"; else echo "게이트 파일 $logs/${e}_gate.json: 없음"; fi
  fi
  np=$(count_match "$runs/$e"/evaluation/oof_predictions.csv "$runs/$e"/evaluation/meld_predictions.csv "$runs/$e"/evaluation/predictions_meta.json)
  nm=$(count_match "$runs/$e"/evaluation/metrics_summary.csv "$runs/$e"/evaluation/per_speaker_accuracy.csv "$runs/$e"/evaluation/confusion_matrices.csv "$runs/$e"/evaluation/meld_metrics_by_model.csv "$runs/$e"/evaluation/failure_cases.csv "$runs/$e"/evaluation/metrics_meta.json)
  nr=$(count_match "$runs"/ravdess/ravdess_"$e".json "$runs"/ravdess/ravdess_"$e"_predictions.csv "$runs"/ravdess/ravdess_"$e"_by_model.csv "$runs"/ravdess/ravdess_"$e"_summary.csv)
  echo "평가 산출물: 예측 ${np}/3, 지표 ${nm}/6 ($runs/$e/evaluation), RAVDESS ${nr}/4 ($runs/ravdess)"
done

hdr "내보내기 ($export_dir)"
if [ -d "$export_dir" ]; then
  nz=0
  for z in "$export_dir"/*.zip; do
    [ -f "$z" ] || continue
    nz=$((nz + 1))
    printf '%s  %s bytes\n' "${z##*/}" "$(wc -c < "$z" | tr -d ' ')"
  done
  [ "$nz" -gt 0 ] || echo "zip 없음"
  np=$(count_match "$export_dir"/.*.partial)
  [ "$np" = 0 ] || echo "쓰는 중인 임시 파일(.partial) ${np}개"
else
  echo "폴더 없음"
fi

hdr "기타"
if [ -e "$meld_cache" ]; then echo "MELD 캐시 폴더 $meld_cache: 있음"; else echo "MELD 캐시 폴더 $meld_cache: 없음 (P1과 P2 게이트 전에는 없어야 한다)"; fi
here=""
for c in $e3_eval_prefixes; do
  if [ -e "$inputs/$c" ]; then here="$here $c"; fi
done
echo "E3 평가 캐시 폴더 ($inputs 아래): ${here:- 없음}${here:+ (있으면 E3 학습은 시작하지 않는다)}"
df -Pk "$ws" 2>/dev/null | awk 'NR == 2 { printf "디스크 %s: 남은 %.1f GB / 전체 %.1f GB\n", $6, $4 / 1048576, $2 / 1048576 }'
printf '%s\n' "$end_mark"
EOF
}

RC=0
OUT=$(remote_status | remote_bash "$WS" "$LOG_DIR" "$RUNS_PILOT_DIR" "$RUNS_FINAL_DIR" "$EXPORT_DIR" "$CONDITIONS" "$UV_DIR" \
  "$PYTHON_VERSION" "$PROC_DIR" "$MELD_CACHE_REMOTE" "$RUN_GROUP_FINAL_PREFIX" "$REMOTE_END_MARK" "$JOBS $EXTRA_JOBS" \
  "$JOB_SESSION_PREFIX" "$E1_RUN_GROUP" "$E1_GATE" "$E3_EXPERIMENTS" "$INPUTS_DIR" "$E3_EVAL_PREFIXES") \
  || RC=$?
NL=$'\n'
if [ "$RC" -eq 0 ] && [ "${OUT##*"$NL"}" = "$REMOTE_END_MARK" ]; then
  printf '%s\n' "${OUT%"$NL$REMOTE_END_MARK"}"
  say "원격 상태를 끝까지 읽었다 ($SSH_DEST, Mac 시각 $(utc_now))"
  exit 0
fi
[ -z "$OUT" ] || printf '%s\n' "$OUT"
if [ "$RC" -eq 255 ]; then
  WHY="ssh가 종료 코드 255로 끝났다 (연결 실패나 끊김)"
elif [ "$RC" -ne 0 ]; then
  WHY="ssh 명령이 종료 코드 ${RC}로 끝났고 출력이 끝까지 오지 않았다"
else
  WHY="출력이 끝까지 오지 않았다"
fi
printf '[%s] 원격 상태 미확인: %s. 원격 작업이 죽었다는 뜻이 아니다. 잠시 뒤 다시 돌린다 (종료 코드 %s)\n' \
  "$SCRIPT_NAME" "$WHY" "$EXIT_REMOTE_UNKNOWN" >&2
exit "$EXIT_REMOTE_UNKNOWN"
