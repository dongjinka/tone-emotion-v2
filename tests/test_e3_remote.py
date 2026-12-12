"""N. 추가 실험 E3(docs/design.md 14절)의 원격 실행 스크립트: scripts/e3/ (train_e3.sh, eval_e3.sh, push_e3_eval.sh)와
common.sh의 E3 값과 함수, launch.sh, status.sh, push_inputs.sh, pull_exports.sh의 E3 부분.

이 Mac에서는 인스턴스에 접속하지 않는다. tests/test_remote_scripts.py의 가짜 ssh, rsync, tmux, /proc와 Remote 저장소 사본을
그대로 쓴다. 인스턴스 쪽 작업 스크립트(train_e3.sh, eval_e3.sh)는 GPU와 uv가 필요해 정적 검사와 common.sh 함수 검사만 한다.
"""
import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

import pytest

import test_remote_scripts as RS
from src.config import REPO, input_kind, load_config
from test_e1 import make_e1_instance
from test_final_cv import FC
from test_remote_scripts import remote  # noqa: F401  (fixture)
from test_train import fstring_311_problems

E3_DIR = REPO / "scripts" / "e3"
EXPS = ("e3_l", "e3_w", "e3_t")
INSTANCE = ("train_e3.sh", "eval_e3.sh")
E3_VARS = ("E3_CONFIG", "E3_GATE", "E3_TRAIN_PREFIX", "E3_TRAIN_ENV", "E3_MELD_PREFIX", "E3_MELD_ENV", "E3_RAVDESS_PREFIX",
           "E3_RAVDESS_ENV", "E3_RUN_MIB", "E3_EXPORT_MIB", "E3_EVAL_INPUT_MIB", "E3_MIN_FREE_MIB")


def e3_values(exp):
    script = 'e3_inputs "$1"; for n in ' + " ".join(E3_VARS) + '; do printf "%s=%s\\n" "$n" "${!n}"; done'
    r = RS.bash_common(script, exp)
    assert r.returncode == 0, r.stderr
    return dict(ln.split("=", 1) for ln in r.stdout.splitlines())


def e3_text(name):
    return (E3_DIR / name).read_text(encoding="utf-8")


def e3_code_lines(name):
    out = []
    for ln in e3_text(name).splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            out.append(re.sub(r"\s+#\s.*$", "", ln))
    return out


def ravdess_env_of(cfg):
    """평가 코드가 RAVDESS 캐시 위치를 읽는 환경변수 (scripts/eval_ravdess.py의 RavdessData와 같은 분기)."""
    kind = input_kind(cfg)
    if kind == "waveform":
        return cfg["input"]["ravdess_cache_dir_env"]
    if kind == "ast_fbank":
        return cfg["evaluation"]["ravdess_cache_dir_env"]
    spec = importlib.util.spec_from_file_location("e3r_build_ravdess_list", REPO / "scripts" / "build_ravdess_list.py")
    bl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bl)
    return bl.CACHE_DIR_ENV


# ---------- common.sh의 E3 값 ----------
def test_e3_values_match_configs_and_sha_lists():
    """e3_inputs의 값은 설정(cache.dir_env, evaluation.meld_cache_dir_env, RAVDESS 위치 환경변수, stage4.min_free_bytes)과
    sha256 목록과 같다. 실험마다 5쌍(fold 5개 x seed 하나)이라 게이트와 디스크 어림의 10회, 5쌍이 맞다."""
    v = RS.common_values("E3_EXPERIMENTS", "E3_EVAL_PREFIXES", "E3_EVAL_ENVS", "EXTRA_JOBS", "E3_EVAL_JOB_PREFIX",
                         "INPUTS_DIR", "INPUTS_E3_SHA256_FILE")
    assert v["E3_EXPERIMENTS"].split() == list(EXPS) and v["E3_EVAL_JOB_PREFIX"] == "eval_"
    assert v["EXTRA_JOBS"].split() == ["e1", *EXPS, *(f"eval_{e}" for e in EXPS)]
    assert v["INPUTS_E3_SHA256_FILE"] == str(RS.REMOTE / "inputs_e3.sha256")
    listed = {k.split("/")[0] for k in RS.inputs_sha256()} | {k.split("/")[0] for k in RS.inputs_sha256("inputs_e3.sha256")}
    evals, envs = set(), set()
    for exp in EXPS:
        e = e3_values(exp)
        cfg = load_config(REPO / e["E3_CONFIG"])
        assert e["E3_CONFIG"] == f"configs/{exp}.yaml" and e["E3_GATE"] == f"/workspace/logs/{exp}_gate.json"
        assert cfg["cache"]["dir_env"] == e["E3_TRAIN_ENV"], exp
        assert cfg["evaluation"]["meld_cache_dir_env"] == e["E3_MELD_ENV"], exp
        assert ravdess_env_of(cfg) == e["E3_RAVDESS_ENV"], exp
        assert int(e["E3_MIN_FREE_MIB"]) * 2 ** 20 == FC.min_free_bytes(cfg), exp
        assert cfg["training"]["seeds"] == [2026] and cfg["data"]["n_folds"] == 5, exp
        for pre, env in ((e["E3_TRAIN_PREFIX"], e["E3_TRAIN_ENV"]), (e["E3_MELD_PREFIX"], e["E3_MELD_ENV"]),
                         (e["E3_RAVDESS_PREFIX"], e["E3_RAVDESS_ENV"])):
            assert pre in listed, pre
            if pre in RS.E3_INPUTS:  # tests/test_remote_scripts.py의 캐시 표와 같은 환경변수
                assert RS.E3_INPUTS[pre][1] == env, pre
        evals |= {e["E3_MELD_PREFIX"], e["E3_RAVDESS_PREFIX"]}
        envs |= {e["E3_MELD_ENV"], e["E3_RAVDESS_ENV"]}
        assert e["E3_TRAIN_PREFIX"] not in evals
    assert set(v["E3_EVAL_PREFIXES"].split()) == evals and set(v["E3_EVAL_ENVS"].split()) == envs
    assert e3_values("e3_l")["E3_TRAIN_PREFIX"] == "logmel"  # E3-L은 v2 캐시를 그대로 쓴다
    r = RS.bash_common('e3_inputs e3_x || echo "없음"')
    assert r.returncode == 0 and r.stdout.strip() == "없음"


def test_job_command_for_e3():
    script = 'for j in "$@"; do job_command "$j"; printf "%s=%s\\n" "$j" "${JOB_CMD[*]}"; done'
    r = RS.bash_common(script, *EXPS, *(f"eval_{e}" for e in EXPS))
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [f"{e}=scripts/e3/train_e3.sh {e}" for e in EXPS] + \
        [f"eval_{e}=scripts/e3/eval_e3.sh {e}" for e in EXPS]
    for j in ("e3", "eval_e3", "eval_e3_x", "e3_l_eval"):
        assert RS.bash_common(f"job_command {j}").returncode != 0, j


def test_instance_ready_exports_hf_weights_dir():
    body = RS.function_body(RS.text("common.sh"), "instance_ready")
    assert "HF_WEIGHTS_DIR=$HF_WEIGHTS_REMOTE" in body and re.search(r"(?m)^\s*export [^\n]*HF_WEIGHTS_DIR=", body)


# ---------- require_no_eval_inputs, e3_disk_check ----------
def test_require_no_eval_inputs(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in RS.E3_CACHE_ENVS and k != "MELD_LOGMEL_CACHE_DIR"}
    run = 'INPUTS_DIR="$1"; require_no_eval_inputs && echo 통과'
    r = RS.bash_common(run, str(tmp_path), env=env)
    assert r.returncode == 0 and r.stdout.strip() == "통과", r.stderr
    (tmp_path / "logmel").mkdir()  # 학습 캐시는 있어도 된다
    (tmp_path / "crema_wave").mkdir()
    assert RS.bash_common(run, str(tmp_path), env=env).returncode == 0
    for name in RS.common_values("E3_EVAL_PREFIXES")["E3_EVAL_PREFIXES"].split():
        (tmp_path / name).mkdir()
        r = RS.bash_common(run, str(tmp_path), env=env)
        assert r.returncode != 0 and f"{name}가 있다" in r.stderr, name
        (tmp_path / name).rmdir()
    for name in RS.common_values("E3_EVAL_ENVS")["E3_EVAL_ENVS"].split():
        r = RS.bash_common(run, str(tmp_path), env={**env, name: ""})  # 빈 값이어도 있으면 멈춘다
        assert r.returncode != 0 and f"환경변수 {name}가 있다" in r.stderr, name


@pytest.mark.parametrize("exp, used_mib, free_mib, ok", [
    ("e3_w", 0, 30000, True), ("e3_w", 0, 23000, False), ("e3_w", 12, 23000, False), ("e3_w", 2000, 23000, True),
    ("e3_t", 0, 23629, True), ("e3_l", 0, 6000, True), ("e3_l", 0, 5000, False)])
def test_e3_disk_check(tmp_path, exp, used_mib, free_mib, ok):
    """필요 = 10 x 실행 + 5 x 내보내기 + 평가 캐시 + 여유 하한에서 이 실험이 이미 쓴 공간(실행 폴더, 내보내기 zip)을 뺀다."""
    runs, export = tmp_path / "runs", tmp_path / "export"
    (runs / exp).mkdir(parents=True)
    export.mkdir()
    if used_mib:
        (runs / exp / "a.bin").write_bytes(b"\0" * (used_mib // 2) * 2 ** 20)
        (export / f"final_cv_{exp}_fold0_seed2026_complete.zip").write_bytes(b"\0" * (used_mib - used_mib // 2) * 2 ** 20)
    (export / "final_cv_other_fold0_seed2026_complete.zip").write_bytes(b"\0" * 2 ** 20)  # 다른 실험은 세지 않는다
    script = (f'disk_free_mib() {{ echo {free_mib}; }}; RUNS_FINAL_DIR="$1"; EXPORT_DIR="$2"; WS="$1"; '
              f'e3_inputs {exp}; e3_disk_check {exp}')
    r = RS.bash_common(script, str(runs), str(export))
    e = e3_values(exp)
    total = 10 * int(e["E3_RUN_MIB"]) + 5 * int(e["E3_EXPORT_MIB"]) + int(e["E3_EVAL_INPUT_MIB"]) + int(e["E3_MIN_FREE_MIB"])
    m = re.search(r"= (\d+) MiB\. 이 실험이 이미 쓴 공간 (\d+) MiB\. 더 필요한 공간 (\d+) MiB, \S+의 남은 공간 (\d+) MiB",
                  r.stdout)
    assert m, r.stdout + r.stderr
    assert int(m.group(1)) == total and abs(int(m.group(2)) - used_mib) <= 1 and int(m.group(4)) == free_mib
    assert int(m.group(3)) == max(total - int(m.group(2)), int(e["E3_MIN_FREE_MIB"]))
    assert (r.returncode == 0) is ok, r.stdout + r.stderr
    if not ok:
        assert "시작하지 않는다" in r.stderr
    if exp == "e3_w" and used_mib == 0:
        assert total == 23416  # 실행 10개 x 1500 + 내보내기 5쌍 x 800 + 평가 캐시 320 + 여유 하한 4096 (MiB)


# ---------- 정적 검사 ----------
def test_e3_script_set_static():
    assert sorted(p.name for p in E3_DIR.iterdir()) == sorted(RS.E3_SCRIPTS)
    for name in RS.E3_SCRIPTS:
        text = e3_text(name)
        lines = text.splitlines()
        assert os.access(E3_DIR / name, os.X_OK), name
        assert subprocess.run([RS.BASH, "-n", str(E3_DIR / name)], capture_output=True).returncode == 0, name
        assert lines[0] == "#!/usr/bin/env bash" and "# 어디서:" in "\n".join(lines[:25]) and "# 사용법:" in text
        code = e3_code_lines(name)
        assert code[:3] == ["set -euo pipefail", f"SCRIPT_NAME={name}",
                            'source "$(dirname "${BASH_SOURCE[0]}")/../remote/common.sh"'], name
        src = "\n".join(code)
        for pat in (r"\brm\b", r"\brmdir\b", r"rmtree", r"--delete", r"git (clean|reset|stash)", r"(?i)token",
                    r"(?i)secret", r"(?i)password", r"(?i)wget", r"\bpip3? install", r"mv -f", r"cp -f", r"--force",
                    r"open\([^)]*[\"']w[\"']", r"https?://", r"\bcurl\b"):
            assert not re.search(pat, src), (name, pat)
        assert [ch for ch in (chr(0xB7), chr(0x2014), chr(0x2013)) if ch in text] == [], name
        assert "configs/" not in src and "DEFAULT_CONFIG" not in src  # 설정 파일은 common.sh의 e3_inputs만
        for body in re.findall(r"<<'PY'[^\n]*\n(.*?)\nPY\n", text, re.S):
            ast.parse(body, feature_version=(3, 11))
            if hasattr(tokenize, "FSTRING_START"):
                assert fstring_311_problems(body) == []
    sc = RS.shutil.which("shellcheck")
    if sc is not None:
        r = subprocess.run([sc, "-x", "-S", "warning", *[str(E3_DIR / n) for n in RS.E3_SCRIPTS]], capture_output=True,
                           text=True, cwd=E3_DIR)
        assert r.returncode == 0, r.stdout + r.stderr


def test_train_e3_static():
    """train_e3.sh: 게이트가 있으면 무엇보다 먼저 멈추고, 평가 캐시 격리를 instance_ready 전에 본다. 평가 데이터 이름이
    코드에 없다. run_final_cv.py에 두 GPU, 기록, --require-record, 그 실험의 설정을 준다. 게이트는 common.sh의
    write_final_gate로 한 번만 쓴다. 디스크 어림은 학습 전에 본다."""
    code = e3_code_lines("train_e3.sh")
    src = "\n".join(code)
    assert not re.search(r"(?i)meld|ravdess", src) and "EVAL_ENV" not in src and "E3_MELD" not in src
    order = [code.index('e3_inputs "$EXP" || die "실험 ${EXP}를 모른다 ($E3_EXPERIMENTS 가운데 하나)"'),
             code.index('[ ! -e "$E3_GATE" ] || die "${E3_GATE}가 이미 있다 ($EXP 5쌍이 모두 complete로 끝났다). 다시 돌리지 않는다"'),
             code.index("require_no_eval_inputs"), code.index('instance_ready "$E3_CONFIG"'), code.index("e3_train_cache"),
             code.index('start_log "$EXP"'), code.index('e3_disk_check "$EXP"'), code.index("build_record_args"),
             code.index("pytest_step")]
    assert order == sorted(order), order
    assert code[code.index('start_log "$EXP"') + 1] == 'failure_summary_at_exit "$RUNS_DIR"'
    args = re.search(r"E3_ARGS=\((.*?)\)\n", e3_text("train_e3.sh"), re.S).group(1)
    for part in ('--run-group "$EXP"', '--devices "$DEVICE_A" "$DEVICE_B"', '--config "$E3_CONFIG"',
                 '--export-dir "$EXPORT_DIR"', '"${RECORD_ARGS[@]}"', '--require-record "$REQUIRED_RECORD"'):
        assert part in args, part
    assert 'scripts/preflight.py --config "$E3_CONFIG"' in src
    assert src.index("--dry-run") < src.index('run_step "단계 4 Final CV" "0 2 3"') < src.index("write_final_gate ")
    assert src.count("write_final_gate ") == 1 and "passed = " not in e3_text("train_e3.sh")
    assert re.search(r'write_final_gate "\$STATUS_FILE" "\$FINAL_CV_CODE" "\$COMMIT" "\$ATTEMPT_FILE" "\$E3_GATE" '
                     r'"\$GATE_FORMAT" "\$LOG_FILE" \\\n\s+"\$REQUIRED_RECORD" "\$EXP" "\$E3_CONFIG" "\$EXP" "[^"]+" '
                     r'\|\| GATE_CODE=\$\?', e3_text("train_e3.sh"))


def test_eval_e3_static():
    """eval_e3.sh: 게이트(커밋 포함)를 확인한 뒤에만 평가 캐시를 보고, 평가 캐시 위치 환경변수는 EVAL_ENV로 하위 프로세스에만
    준다. 설정을 읽는 단계는 모두 그 실험의 설정을 받는다. RAVDESS는 예측 뒤에 돈다. 산출물은 덮어쓰지 않는다."""
    text = e3_text("eval_e3.sh")
    code = e3_code_lines("eval_e3.sh")
    src = "\n".join(code)
    # 이 셸이 export하는 것은 RUNS_DIR뿐이다 (평가 캐시 위치는 EVAL_ENV로 하위 프로세스에만)
    assert re.findall(r"(?m)^\s*export\b.*$", src) == ["export RUNS_DIR=$RUNS_FINAL_DIR"]
    order = [src.index('instance_ready "$E3_CONFIG"'), src.index('gate_check "uv run --frozen python" "$EXP" "$COMMIT"'),
             src.index('check_dir_sha "$MELD_DIR"'), src.index('start_log "$E3_EVAL_JOB_PREFIX$EXP"'),
             src.index('run_step "$EXP 평가 입력 확인"'), src.index('run_step "$EXP test 예측"'),
             src.index('run_step "$EXP 지표"'), src.index('run_step "$EXP RAVDESS"')]
    assert order == sorted(order), order
    assert 'EVAL_ENV=(env "$E3_MELD_ENV=$MELD_DIR" "$E3_RAVDESS_ENV=$RAVDESS_DIR")' in src
    runs = [ln for ln in re.findall(r'run_step "[^"]*" "0" (.*?)(?:\n(?!\s)|$)', src.replace("\\\n", " "), re.S)]
    assert len(runs) == 4 and all(r.startswith('"${EVAL_ENV[@]}" "${PY[@]}"') for r in runs), runs
    for tool in ("-m src.evaluate predict", "-m src.evaluate metrics", "scripts/eval_ravdess.py"):
        (ln,) = [r for r in runs if tool in r]
        assert ln.count('--config "$E3_CONFIG"') == 1, ln
    assert '--run-group "$EXP"' in src and '--require-record "$REQUIRED_RECORD"' in src
    assert '--out "$RAVDESS_OUT_DIR/ravdess_$EXP.json"' in src and "RAVDESS_OUT_DIR=$RUNS_DIR/ravdess" in src
    assert src.count("export_eval_files ") == 3 and "passed = " not in text
    for z in ('"${EXP}_evaluation_predictions.zip"', '"${EXP}_evaluation_metrics.zip"', '"${EXP}_ravdess.zip"'):
        assert z in src, z
    # 평가 입력 확인 파이썬은 설정을 sys.argv[1]에서만 읽고 MELD, RAVDESS 캐시를 이 셸이 준 위치에서 여는지 본다
    (check,) = [b for b in re.findall(r"<<'PY'[^\n]*\n(.*?)\nPY\n", text, re.S) if "RavdessData" in b]
    assert re.findall(r"(?:load|read)_config\(([^)]*)\)", check) == ["cfg_path"]
    assert "cfg_path, meld_dir, ravdess_dir = sys.argv[1:4]" in check and "d.meld_cache.dir" in check \
        and "r.rcache.dir" in check
    assert '"${PY[@]}" - "$E3_CONFIG" "$MELD_DIR" "$RAVDESS_DIR" <<\'PY\'' in text


def test_push_e3_eval_static():
    src = "\n".join(e3_code_lines("push_e3_eval.sh"))
    i_gate, i_local, i_push = (src.index('gate_check python3 "$e"'), src.index("check_dir_sha"),
                               src.index("push_dir_files"))
    assert src.index("parse_ssh_target") < i_gate < i_local < i_push


def test_list_job_procs_and_status_cover_e3():
    body = RS.function_body(RS.text("common.sh"), "list_job_procs")
    for pat in ("*scripts/e3/train_e3.sh", "*scripts/e3/eval_e3.sh", "*eval_ravdess.py"):
        assert pat in body, pat
    assert "$E3_EXPERIMENTS" in RS.function_body(RS.text("pull_exports.sh"), "final_groups")


# ---------- 게이트 판정 (common.sh의 FINAL_GATE_PY) ----------
@pytest.mark.parametrize("exp", EXPS)
def test_e3_gate_writer_and_check(tmp_path, exp):
    status = RS.status_obj()
    r, attempt, gate_path = RS.run_gate_writer(tmp_path, status, 0, exp, cond=exp, config=f"configs/{exp}.yaml",
                                               group=exp, basis="design.md 14절 E3: 5쌍 10회 모두 정상 종료")
    assert r.returncode == 0, r.stdout + r.stderr
    g = json.loads(gate_path.read_text(encoding="utf-8"))
    assert (g["condition"], g["config"], g["run_group"], g["passed"]) == (exp, f"configs/{exp}.yaml", exp, True)
    assert gate_path.name == f"{exp}_gate.json" and "5쌍 10회" in g["rule"]
    env = {**os.environ, "GATE_IN": str(gate_path)}
    assert RS.bash_common('gate_check python3 "$1" "$2" < "$GATE_IN"', exp, "c" * 40, env=env).returncode == 0
    other = next(e for e in EXPS if e != exp)
    assert RS.bash_common('gate_check python3 "$1" < "$GATE_IN"', other, env=env).returncode != 0
    assert RS.bash_common('gate_check python3 "$1" "$2" < "$GATE_IN"', exp, "d" * 40, env=env).returncode != 0
    fail_dir = tmp_path / "fail"
    fail_dir.mkdir()
    r2, attempt2, g2 = RS.run_gate_writer(fail_dir, RS.status_obj(all_complete=False, exit_code=3), 3, exp, cond=exp,
                                          config=f"configs/{exp}.yaml", group=exp)
    assert r2.returncode != 0 and not g2.exists() and json.loads(attempt2.read_text(encoding="utf-8"))["passed"] is False


# ---------- Mac 쪽: push_inputs.sh e3, push_e3_eval.sh ----------
def _local_env(remote, *prefixes):
    return {RS.E3_INPUTS[p][1] if p in RS.E3_INPUTS else {"logmel": "LOGMEL_CACHE_DIR",
                                                          "meld_logmel": "MELD_LOGMEL_CACHE_DIR"}[p]:
            str(remote.caches[p]) for p in prefixes}


@RS.needs_rsync
def test_push_inputs_e3_uploads_training_caches_only(remote):  # noqa: F811
    env = _local_env(remote, "logmel", "crema_wave", "ast_fbank")
    r = remote.run("push_inputs.sh", RS.SSH_TARGET, "e3", **env)
    assert r.returncode == 0, r.stdout + r.stderr
    for p in ("logmel", "crema_wave", "ast_fbank"):
        assert remote.files(remote.ws / "inputs" / p) == remote.files(remote.caches[p]), p
    assert sorted(x.name for x in (remote.ws / "inputs").iterdir()) == ["ast_fbank", "crema_wave", "logmel"]
    r = remote.run("push_inputs.sh", RS.SSH_TARGET, "e4", **env)
    assert r.returncode != 0 and "[e3]" in r.stderr


@RS.needs_rsync
def test_push_inputs_e3_checks_every_local_cache_before_uploading(remote):  # noqa: F811
    (remote.caches["ast_fbank"] / "index.csv").write_bytes(b"changed")
    r = remote.run("push_inputs.sh", RS.SSH_TARGET, "e3", **_local_env(remote, "logmel", "crema_wave", "ast_fbank"))
    assert r.returncode != 0 and remote.calls("rsync") == [] and not (remote.ws / "inputs" / "logmel").exists()


def write_gate(remote, exp, **kw):
    RS.write_json_file(remote.ws / "logs" / f"{exp}_gate.json", json.loads(RS.gate(condition=exp, **kw)))


@RS.needs_rsync
def test_push_e3_eval_requires_gate_then_uploads_that_experiment_only(remote):  # noqa: F811
    env = _local_env(remote, "meld_wave", "ravdess_wave", "meld_ast_fbank", "ravdess_ast_fbank")
    r = remote.run("push_e3_eval.sh", RS.SSH_TARGET, "e3_w", **env)  # 게이트가 없다
    assert r.returncode != 0 and "아무것도 올리지 않았다" in r.stderr and remote.calls("rsync") == []
    write_gate(remote, "e3_w", passed=False)
    r = remote.run("push_e3_eval.sh", RS.SSH_TARGET, "e3_w", **env)
    assert r.returncode != 0 and "게이트를 통과하지 못했다" in r.stderr and remote.calls("rsync") == []
    (remote.ws / "logs" / "e3_w_gate.json").unlink()
    write_gate(remote, "e3_w")
    r = remote.run("push_e3_eval.sh", RS.SSH_TARGET, "e3_w", "e3_t", **env)  # e3_t 게이트가 없어 아무것도 올리지 않는다
    assert r.returncode != 0 and remote.calls("rsync") == []
    r = remote.run("push_e3_eval.sh", RS.SSH_TARGET, "e3_w", **env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(x.name for x in (remote.ws / "inputs").iterdir()) == ["meld_wave", "ravdess_wave"]
    for p in ("meld_wave", "ravdess_wave"):
        assert remote.files(remote.ws / "inputs" / p) == remote.files(remote.caches[p]), p
    assert "e3_l의 게이트 파일이 없다" in r.stderr and "e3_t의 게이트 파일이 없다" in r.stderr
    assert "e3_w_gate.json" in remote.calls("ssh")[0]  # 첫 원격 호출이 게이트 확인이다
    n = len(remote.calls("rsync"))
    r = remote.run("push_e3_eval.sh", RS.SSH_TARGET, "e3_w", **env)
    assert r.returncode == 0 and len(remote.calls("rsync")) == n and "올릴 파일이 없다" in r.stdout
    r = remote.run("push_e3_eval.sh", RS.SSH_TARGET, "e3_x", **env)
    assert r.returncode != 0 and "모른다" in r.stderr


@RS.needs_rsync
def test_push_e3_eval_refuses_gate_of_other_experiment(remote):  # noqa: F811
    RS.write_json_file(remote.ws / "logs" / "e3_l_gate.json", json.loads(RS.gate(condition="e3_w")))
    r = remote.run("push_e3_eval.sh", RS.SSH_TARGET, "e3_l", **_local_env(remote, "meld_logmel", "ravdess_logmel"))
    assert r.returncode != 0 and remote.calls("rsync") == [] and not (remote.ws / "inputs").exists()


# ---------- launch.sh, status.sh, pull_exports.sh ----------
def make_e3_instance(tmp):
    i = make_e1_instance(tmp)
    src = tmp.resolve() / "src"
    for n in ("train_e3.sh", "eval_e3.sh"):
        RS.write_exec(src / "scripts" / "e3" / n, RS.JOB_STUB.format(job=n[:-3]))
    RS.git(src, "add", "-A")
    RS.git(src, "commit", "-q", "-m", "e3")
    i.commit = RS.git(src, "rev-parse", "HEAD")
    i.repo = i.ws / f"repo_{i.commit[:12]}"
    RS.git(tmp, "clone", "-q", str(src), str(i.repo))
    return i


@pytest.mark.parametrize("job, script, args", [("e3_w", "scripts/e3/train_e3.sh e3_w", "e3_w"),
                                               ("eval_e3_t", "scripts/e3/eval_e3.sh e3_t", "e3_t")])
def test_launch_runs_e3_jobs(tmp_path, job, script, args):
    i = make_e3_instance(tmp_path)
    r = i.run(job, FAKE_TMUX_KEEP="1")
    assert r.returncode == 0, r.stdout + r.stderr
    (state,) = sorted((i.ws / "logs").glob(f"job_{job}_*.json"))
    st = json.loads(state.read_text(encoding="utf-8"))
    assert st["job"] == job and st["script"] == script and st["tmux_session"] == f"tone_{job}"
    assert st["status"] == "finished" and st["exit_code"] == 0
    stub = script.split()[0].split("/")[-1][:-3]
    assert f"stub {stub} args [{args}] in {i.repo}" in (i.tmux_dir / "out" / f"tone_{job}.out").read_text(encoding="utf-8")


@pytest.mark.parametrize("argv", [["bash", "/workspace/repo_x/scripts/e3/train_e3.sh", "e3_w"],
                                  ["bash", "/workspace/repo_x/scripts/e3/eval_e3.sh", "e3_l"],
                                  ["/workspace/repo_x/.venv/bin/python", "scripts/eval_ravdess.py", "--run-group", "e3_l"]])
def test_launch_refuses_while_e3_process_runs(tmp_path, argv):
    i = make_e3_instance(tmp_path)
    RS.fake_proc(i.proc, {4243: argv})
    r = i.run("e3_t")
    assert r.returncode != 0 and "4243" in r.stderr, r.stdout + r.stderr
    assert not list((i.ws / "logs").glob("job_e3_t_*.json")) if (i.ws / "logs").exists() else True


def test_status_shows_e3_experiments_and_eval_caches(remote):  # noqa: F811
    env = RS.status_remote(remote)
    logs, runs = remote.ws / "logs", remote.ws / "runs"
    RS.job_state_file(logs, "e3_w", "20261213T010000Z", "finished", 0)
    RS.write_json_file(runs / "e3_w" / "final_cv_status.json", {
        "updated_at": "2026-12-13T03:00:00Z", "all_complete": True, "counts": {"complete": 5},
        "invocation": {"exit_code": 0, "dry_run": False}, "environment": {"check": {"ok": True, "problems": []}}})
    write_gate(remote, "e3_w")
    (runs / "e3_w" / "evaluation").mkdir()
    (runs / "e3_w" / "evaluation" / "oof_predictions.csv").write_text("x", encoding="utf-8")
    (runs / "ravdess").mkdir()
    (runs / "ravdess" / "ravdess_e3_w.json").write_text("{}", encoding="utf-8")
    (remote.ws / "inputs" / "meld_wave").mkdir(parents=True)
    r = remote.run("status.sh", RS.SSH_TARGET, **env)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert re.search(r"e3_w: finished, 종료 코드 0, .*tmux tone_e3_w 없음", out)
    assert "e3_l: 상태 파일 없음" in out and "eval_e3_t: 상태 파일 없음" in out
    for e in EXPS:
        assert f"추가 실험 E3 {e} (run group {e})" in out, e
    assert re.search(r"게이트 파일 \S*/logs/e3_w_gate\.json: 있음, passed True", out)
    assert re.search(r"게이트 파일 \S*/logs/e3_t_gate\.json: 없음", out)
    assert "평가 산출물: 예측 1/3, 지표 0/6" in out and "RAVDESS 1/4" in out
    assert "E3 평가 캐시 폴더" in out and "meld_wave (있으면 E3 학습은 시작하지 않는다)" in out
    assert "final_p1: running" in out and RS.SECRET_VALUE not in out  # 기존 출력은 그대로


@RS.needs_rsync
def test_pull_exports_watch_ends_after_e3_job(remote):  # noqa: F811
    RS.export_zips(remote, ["final_cv_e3_w_fold0_seed2026_complete.zip"])
    logs = remote.ws / "logs"
    RS.job_state_file(logs, "e3_w", "20261213T010000Z", "finished", 0)
    write_gate(remote, "e3_w")
    dest = remote.tmp / "pulled"
    r = remote.run("pull_exports.sh", RS.SSH_TARGET, str(dest), "--watch", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "e3_w 게이트 있음" in r.stdout and "마지막으로 한 번 더 가져왔다" in r.stdout
    assert RS.ledger_lines(dest)[0].endswith("final_cv_e3_w_fold0_seed2026_complete.zip")
