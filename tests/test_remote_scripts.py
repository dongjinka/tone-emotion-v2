"""M. 원격 실행(vast.ai) 스크립트: scripts/remote/.

이 Mac에서는 인스턴스에 접속하지 않는다. 정적 검사(bash -n, 값, MELD 격리, 덮어쓰기 금지, 내려받기 주소)와, Mac 쪽
스크립트(push_code.sh, push_inputs.sh, push_meld.sh, fetch_results.sh, status.sh, pull_exports.sh)를 가짜 ssh와 rsync로
돌리는 검사를 한다. 가짜 ssh는 원격 명령을 이 컴퓨터의 bash로 돌리고 /workspace를 임시 폴더로 바꾼다. 가짜 rsync는
host:/workspace를 같은 임시 폴더로 바꿔 이 컴퓨터의 rsync를 부른다. 스크립트는 임시 git 저장소에 복사해 돌린다 (그 저장소의
inputs.sha256은 가짜 입력 파일의 값이다). 인스턴스 쪽 스크립트(setup.sh, pilot.sh, final_cv.sh, evaluate.sh)는 GPU와 apt가
필요해 정적 검사와, 안에 든 파이썬 부분(게이트 판정, 평가 내보내기, 실패 요약, Pilot zip)만 꺼내 돌리는 검사를 한다.
조건(P1, P2), run group, 게이트 파일, 작업 이름은 design.md 10절 단계 3~5를 따른다.
launch.sh는 WS와 PROC_DIR만 임시 폴더로 바꾼 저장소 사본을 /workspace/repo_<12> 대신 임시 폴더에 두고, 가짜 tmux(명령을
바로 끝까지 돌린다)와 가짜 /proc로 돌린다. 작업 스크립트는 종료 코드만 돌려주는 대역으로 바꾼다.
"""
import ast
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tokenize
import zipfile
from pathlib import Path

import pytest
import torch
import yaml

import src.train as T
from src.config import DEFAULT_CONFIG, REPO, load_config
from test_train import fstring_311_problems

REMOTE = REPO / "scripts" / "remote"
MAC_SCRIPTS = ("push_code.sh", "push_inputs.sh", "push_meld.sh", "fetch_results.sh", "status.sh", "pull_exports.sh")
INSTANCE_SCRIPTS = ("setup.sh", "launch.sh", "pilot.sh", "final_cv.sh", "evaluate.sh")
TRAINING_SCRIPTS = ("setup.sh", "pilot.sh", "final_cv.sh")
ALL_SCRIPTS = ("common.sh", *MAC_SCRIPTS, *INSTANCE_SCRIPTS)
BASH = shutil.which("bash")
REAL_RSYNC = shutil.which("rsync")
IMAGE = ("nvidia/cuda:13.2.1-base-ubuntu24.04@sha256:"
         "7be56e69d8ae7c3648b8fca009fa35980ecd9c6eefaafbff3ee8c224e0043eb5")
SSH_TARGET = "ssh -p 2222 root@example.test"


def text(name):
    return (REMOTE / name).read_text(encoding="utf-8")


def code_lines(name):
    """주석 줄과 줄 끝 주석을 뺀 줄 (heredoc 안 파이썬도 # 뒤를 뺀다. 문자열 안의 #은 검사에 쓰는 낱말에 없다)."""
    out = []
    for ln in text(name).splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        out.append(re.sub(r"\s+#\s.*$", "", ln))
    return out


def common_values(*names):
    """common.sh를 source한 bash에서 변수 값을 읽는다."""
    r = subprocess.run([BASH, "-c", 'source "$1"; shift; for n in "$@"; do printf "%s=%s\\n" "$n" "${!n}"; done', "_",
                        str(REMOTE / "common.sh"), *names], capture_output=True, text=True, check=True)
    return dict(ln.split("=", 1) for ln in r.stdout.splitlines())


def heredoc(name, marker):
    """name 스크립트에서 <<'PY' heredoc 가운데 marker가 든 것의 본문."""
    hits = [m.group(1) for m in re.finditer(r"<<'PY'[^\n]*\n(.*?)\nPY\n", text(name), re.S) if marker in m.group(1)]
    assert len(hits) == 1, (name, marker, len(hits))
    return hits[0]


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---------- 정적 검사 ----------
def test_script_set_and_modes():
    assert sorted(p.name for p in REMOTE.iterdir()) == sorted([*ALL_SCRIPTS, "inputs.sha256", "inputs_e3.sha256"])
    for name in (*MAC_SCRIPTS, *INSTANCE_SCRIPTS):
        assert os.access(REMOTE / name, os.X_OK), name


@pytest.mark.parametrize("name", ALL_SCRIPTS)
def test_bash_syntax(name):
    r = subprocess.run([BASH, "-n", str(REMOTE / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("name", MAC_SCRIPTS + INSTANCE_SCRIPTS)
def test_header_strict_mode_and_common(name):
    lines = text(name).splitlines()
    assert lines[0] == "#!/usr/bin/env bash"
    head = "\n".join(lines[:25])
    assert "# 어디서:" in head and "# 사용법:" in head  # 목적, 인자, 실행 위치를 머리에 적는다
    code = [ln for ln in lines if ln and not ln.startswith("#")]
    assert code[0] == "set -euo pipefail"
    assert code[1] == f"SCRIPT_NAME={name}"
    assert code[2] == 'source "$(dirname "${BASH_SOURCE[0]}")/common.sh"'


def test_shellcheck_if_installed():
    sc = shutil.which("shellcheck")
    if sc is None:
        pytest.skip("shellcheck가 없다 (설치하지 않는다)")
    r = subprocess.run([sc, "-x", "-S", "warning", *[str(REMOTE / n) for n in ALL_SCRIPTS]], capture_output=True,
                       text=True, cwd=REMOTE)
    assert r.returncode == 0, r.stdout + r.stderr


def inputs_sha256(name="inputs.sha256"):
    lines = (REMOTE / name).read_text(encoding="utf-8").splitlines()
    assert all(re.fullmatch(r"[0-9a-f]{64}  [a-z_]+/[A-Za-z0-9._-]+", ln) for ln in lines), lines
    got = {ln.split("  ")[1]: ln.split("  ")[0] for ln in lines}
    assert len(got) == len(lines)
    return got


def _cache_dir(env, default):
    d = Path(os.environ.get(env) or REPO / default)
    return d if (d / "meta.json").is_file() else None


def test_inputs_sha256_matches_fixed_records():
    """inputs.sha256(원격에 올리는 입력의 기준)은 고정 기록과 같다: CREMA-D logmel.npy는 고정 통계 파일
    outputs/stage1/norm_stats.json의 모든 fold cache_data_sha256과, 가중치 파일 이름은 src.train의 가중치 주소와, 그 sha256은
    파일 이름의 접두어와 같다. 이 컴퓨터에 캐시(LOGMEL_CACHE_DIR, MELD_LOGMEL_CACHE_DIR)나 가중치가 있으면 그 파일과도
    대조한다 (logmel.npy는 meta.json의 data_sha256으로)."""
    got = inputs_sha256()
    wname = Path(T.PRETRAINED_WEIGHTS.url).name
    assert set(got) == {f"{p}/{n}" for p in ("logmel", "meld_logmel") for n in ("logmel.npy", "index.csv", "meta.json")} \
        | {f"checkpoints/{wname}"}
    stats = json.loads((REPO / "outputs" / "stage1" / "norm_stats.json").read_text(encoding="utf-8"))
    assert {f["cache_data_sha256"] for f in stats["folds"]} == {got["logmel/logmel.npy"]}
    prefix = re.search(r"-([0-9a-f]{6,})\.pth$", wname).group(1)
    assert got[f"checkpoints/{wname}"].startswith(prefix)
    for prefix_, env, default in (("logmel", "LOGMEL_CACHE_DIR", "outputs/cache/logmel"),
                                  ("meld_logmel", "MELD_LOGMEL_CACHE_DIR", "outputs/cache/meld_logmel")):
        d = _cache_dir(env, default)
        if d is None:
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        assert meta["data_sha256"] == got[f"{prefix_}/logmel.npy"], prefix_
        for n in ("index.csv", "meta.json"):
            assert sha((d / n).read_bytes()) == got[f"{prefix_}/{n}"], (prefix_, n)
    w = Path(torch.hub.get_dir()) / "checkpoints" / wname
    if w.is_file():
        assert sha(w.read_bytes()) == got[f"checkpoints/{wname}"]


# E3 입력 (inputs_e3.sha256): 접두어 -> (데이터 파일, 위치 환경변수, 목록 파일, clip 수). 접두어는 원격 /workspace/inputs/ 아래
# 폴더 이름이고 로컬 기본 위치는 outputs/cache/<접두어>다. E3-L은 v2 logmel과 meld_logmel(inputs.sha256)을 그대로 쓴다
E3_INPUTS = {
    "crema_wave": ("wave.npy", "CREMA_WAVE_CACHE_DIR", "manifests/crema_voice_perceived_manifest.csv", 6783),
    "meld_wave": ("wave.npy", "MELD_WAVE_CACHE_DIR", "manifests/meld_test_eval_list.csv", 2294),
    "ravdess_wave": ("wave.npy", "RAVDESS_WAVE_CACHE_DIR", "manifests/ravdess_eval_list.csv", 1056),
    "ast_fbank": ("logmel.npy", "AST_FBANK_CACHE_DIR", "manifests/crema_voice_perceived_manifest.csv", 6783),
    "meld_ast_fbank": ("logmel.npy", "MELD_AST_FBANK_CACHE_DIR", "manifests/meld_test_eval_list.csv", 2294),
    "ravdess_ast_fbank": ("logmel.npy", "RAVDESS_AST_FBANK_CACHE_DIR", "manifests/ravdess_eval_list.csv", 1056),
    "ravdess_logmel": ("logmel.npy", "RAVDESS_LOGMEL_CACHE_DIR", "manifests/ravdess_eval_list.csv", 1056),
}


E3_CACHE_ENVS = {env for _, env, *_ in E3_INPUTS.values()}
E3_SCRIPTS = ("train_e3.sh", "eval_e3.sh", "push_e3_eval.sh")  # scripts/e3/ (tests/test_e3_remote.py)


def test_inputs_e3_sha256_matches_cache_meta():
    """inputs_e3.sha256(E3에 새로 올리는 캐시의 기준)은 접두어 7개 x 파일 3개이고 inputs.sha256과 겹치지 않는다. E3-L의 고정
    통계(outputs/stage1/e3_l/norm_stats.json)는 v2 logmel(inputs.sha256)과 같은 캐시를 가리킨다. 이 컴퓨터에 캐시가 있으면
    (환경변수 또는 outputs/cache/<접두어>) 데이터 파일 sha256은 meta.json의 data_sha256과, index.csv와 meta.json은 파일과
    같고, meta.json의 목록 sha256은 고정 목록 파일(manifests/)과 같으며 시험용 부분 캐시가 아니다."""
    got = inputs_sha256("inputs_e3.sha256")
    assert set(got) == {f"{p}/{n}" for p, (data, *_) in E3_INPUTS.items() for n in (data, "index.csv", "meta.json")}
    assert not {k.split("/")[0] for k in got} & {k.split("/")[0] for k in inputs_sha256()}
    stats = json.loads((REPO / "outputs" / "stage1" / "e3_l" / "norm_stats.json").read_text(encoding="utf-8"))
    assert {f["cache_data_sha256"] for f in stats["folds"]} == {inputs_sha256()["logmel/logmel.npy"]}
    checked = 0
    for prefix, (data, env, list_rel, n_clips) in E3_INPUTS.items():
        d = _cache_dir(env, f"outputs/cache/{prefix}")
        if d is None:
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        assert meta["data_sha256"] == got[f"{prefix}/{data}"], prefix
        assert meta["index_sha256"] == got[f"{prefix}/index.csv"], prefix
        for n in ("index.csv", "meta.json"):
            assert sha((d / n).read_bytes()) == got[f"{prefix}/{n}"], (prefix, n)
        assert meta["manifest_sha256"] == sha((REPO / list_rel).read_bytes()), prefix
        assert meta["n_clips"] == n_clips and meta["selection"]["partial"] is False, prefix
        checked += 1
    if checked == 0:
        pytest.skip("이 컴퓨터에 E3 캐시가 없다 (목록 형식과 E3-L 통계만 확인했다)")


def test_common_values_match_config_and_code():
    import src.train as T
    from test_final_cv import FC

    v = common_values("CONTAINER_IMAGE_EXPECTED", "UV_VERSION", "UV_URL", "UV_SHA256_URL", "PYTHON_VERSION",
                      "WEIGHTS_URL", "WEIGHTS_REL", "MELD_ENV_NAME", "REQUIRED_RECORD", "PILOT_FOLD", "PILOT_SEED",
                      "PILOT_CONDITION", "RUN_GROUP_PILOT", "RUN_GROUP_FINAL_PREFIX", "CONDITIONS", "DEVICE_A",
                      "DEVICE_B", "APT_PACKAGES", "PYTEST_TIMEOUT_OPT", "WS", "MELD_CACHE_REMOTE", "CACHE_REMOTE",
                      "IMAGE_ENV_NAME", "GATE_FORMAT", "LOG_DIR", "JOBS")
    assert v["CONTAINER_IMAGE_EXPECTED"] == IMAGE and v["IMAGE_ENV_NAME"] == "TONE_CONTAINER_IMAGE"
    assert v["UV_VERSION"] == "0.13.13" and v["PYTHON_VERSION"] == "3.12.14"
    assert v["UV_URL"] == ("https://github.com/astral-sh/uv/releases/download/0.13.13/"
                           "uv-x86_64-unknown-linux-gnu.tar.gz") and v["UV_SHA256_URL"] == v["UV_URL"] + ".sha256"
    assert v["APT_PACKAGES"].split() == ["git", "tmux", "rsync", "curl", "ca-certificates"]
    assert v["WEIGHTS_URL"] == T.PRETRAINED_WEIGHTS.url
    assert v["WEIGHTS_REL"] == "checkpoints/" + Path(T.PRETRAINED_WEIGHTS.url).name
    cfg = load_config()
    assert v["MELD_ENV_NAME"] == cfg["evaluation"]["meld_cache_dir_env"]
    assert v["REQUIRED_RECORD"] == "container_image" and v["REQUIRED_RECORD"] in FC.COMPARED_RECORDS
    assert (v["WS"], v["CACHE_REMOTE"], v["MELD_CACHE_REMOTE"], v["LOG_DIR"]) == (
        "/workspace", "/workspace/inputs/logmel", "/workspace/inputs/meld_logmel", "/workspace/logs")
    assert v["PYTEST_TIMEOUT_OPT"] == "faulthandler_timeout=300" and (v["DEVICE_A"], v["DEVICE_B"]) == ("cuda:0", "cuda:1")
    # design.md 10절: Pilot은 fold 0, seed 2026, P1. 본 실행은 P1 30회 뒤 P2 30회. 조건마다 run group과 게이트가 따로다
    assert (int(v["PILOT_FOLD"]), int(v["PILOT_SEED"]), v["PILOT_CONDITION"]) == (0, cfg["training"]["seeds"][0], "p1")
    assert v["CONDITIONS"].split() == ["p1", "p2"] and v["RUN_GROUP_PILOT"] == "pilot_p1"
    assert v["RUN_GROUP_FINAL_PREFIX"] == "final_" and v["GATE_FORMAT"] == "tone_emotion_v2_remote_final_gate_v1"
    assert v["JOBS"].split() == ["pilot", "final_p1", "final_p2", "evaluate"]


def test_setup_fetches_e3_weights_after_sync_and_resnet_and_records_them(tmp_path):
    """setup.sh는 uv sync --frozen과 ResNet18 가중치 대조 뒤에 scripts/fetch_weights.py로 E3 가중치(design.md 14.3절,
    14.4절)를 HF_WEIGHTS_DIR=$HF_WEIGHTS_REMOTE(/workspace/inputs/hf_weights, 저장소 밖)에 받아 대조하고, --check --json의
    기록(파일마다 크기와 sha256)을 환경 기록의 hf_weights에 넣는다. 내려받을 주소는 src/pretrained_hf.py에만 있다."""
    from src import pretrained_hf as P

    v = common_values("HF_WEIGHTS_REMOTE", "INPUTS_DIR")
    assert v["HF_WEIGHTS_REMOTE"] == v["INPUTS_DIR"] + "/hf_weights" == "/workspace/inputs/hf_weights"
    assert P.ENV_DIR == "HF_WEIGHTS_DIR"
    src = "\n".join(code_lines("setup.sh"))
    order = [src.index('run_step "uv sync --frozen" "0" uv sync --frozen'),
             src.index('check_dir_sha "$HUB/checkpoints" checkpoints'),
             src.index("export HF_WEIGHTS_DIR=$HF_WEIGHTS_REMOTE\n"),
             src.index('run_step "E3 가중치 내려받기와 대조" "0" uv run --frozen python scripts/fetch_weights.py\n'),
             src.index("HF_WEIGHTS_RECORD=$(uv run --frozen python scripts/fetch_weights.py --check --json) \\\n"
                       '  || die "E3 가중치 대조가'),
             src.index("ENVREC_HF_WEIGHTS=$HF_WEIGHTS_RECORD"),
             src.index('require_clean_tree "준비 끝"')]
    assert order == sorted(order), order
    assert src.count("scripts/fetch_weights.py") == 2 and "huggingface" not in src
    # 환경 기록 파이썬에 fetch_weights.py --json 형식의 기록을 주면 hf_weights에 그대로 들어간다
    body = heredoc("setup.sh", "tone_emotion_remote_env_v1")
    assert '"hf_weights": json.loads(e("ENVREC_HF_WEIGHTS"))' in body
    rec = P.record_json([{"key": "wavlm_base_plus", "repo": "r", "revision": "0" * 40, "dir": "/x",
                          "files": {"config.json": {"size": 1, "sha256": "a" * 64}}}], root=tmp_path)
    out = tmp_path / "env.json"
    r = subprocess.run([sys.executable, "-I", "-", str(out)], input=body, capture_output=True, text=True,
                       env={"ENVREC_HF_WEIGHTS": rec, "ENVREC_GPUS": "0, RTX\n", "ENVREC_APT": "git 1\n"})
    assert r.returncode == 0, r.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["hf_weights"] == json.loads(rec)


def test_condition_helpers():
    """condition_config, final_run_group, gate_file, job_command (common.sh). 조건 설정 파일은 저장소에 있고 학습 루프 검사를
    통과하며, 설정의 input.channel_mode가 조건과 맞다. P1 설정이 코드의 기본 설정이다."""
    r = bash_common('for c in p1 p2; do printf "%s %s %s %s\\n" "$c" "$(condition_config "$c")" "$(final_run_group "$c")" '
                    '"$(gate_file "$c")"; done; condition_config p3 || echo "p3 없음"')
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [
        "p1 configs/v2_p1.yaml final_p1 /workspace/logs/final_p1_gate.json",
        "p2 configs/v2_p2.yaml final_p2 /workspace/logs/final_p2_gate.json", "p3 없음"]
    for c, mode in (("p1", "replicate"), ("p2", "adapter")):
        cfg = load_config(REPO / "configs" / f"v2_{c}.yaml")
        T.check_train_config(cfg)
        assert cfg["input"]["channel_mode"] == mode
    assert DEFAULT_CONFIG == REPO / "configs" / "v2_p1.yaml"
    r = bash_common('for j in $JOBS; do job_command "$j"; printf "%s=%s\\n" "$j" "${JOB_CMD[*]}"; done; '
                    'job_command final_cv || echo "final_cv 없음"')
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["pilot=scripts/remote/pilot.sh", "final_p1=scripts/remote/final_cv.sh p1",
                                     "final_p2=scripts/remote/final_cv.sh p2", "evaluate=scripts/remote/evaluate.sh",
                                     "final_cv 없음"]


def function_body(src, name):
    m = re.search(rf"^{name}\(\) {{.*?^}}", src, re.M | re.S)
    assert m, name
    return m.group(0)


def test_training_scripts_never_pass_meld():
    """학습 스크립트는 MELD 경로나 MELD 캐시 환경변수를 넘기지 않는다. MELD가 나오는 곳은 require_no_meld 호출뿐이고,
    common.sh에서 MELD를 다루는 곳은 값 정의, require_no_meld, Mac 쪽과 평가 쪽 함수뿐이다."""
    for name in TRAINING_SCRIPTS:
        src = "\n".join(code_lines(name))  # 머리 주석의 설명("meld_logmel이 있으면 멈춘다")은 뺀다
        assert "MELD_LOGMEL_CACHE_DIR" not in src and "meld_logmel" not in src
        assert "MELD_CACHE_REMOTE" not in src and "MELD_ENV_NAME" not in src and "EVAL_ENV" not in src
        meld = [ln.strip() for ln in code_lines(name) if re.search(r"(?i)meld", ln.replace("push_meld.sh", ""))]
        assert meld == ["require_no_meld"], (name, meld)
        lines = code_lines(name)
        first_work = next(i for i, ln in enumerate(lines) if ln.startswith(("instance_ready", "start_log")))
        assert lines.index("require_no_meld") < first_work  # 무엇을 하기 전에 확인한다
    common = text("common.sh")
    assert not re.search(r"(?m)^\s*export[^\n]*MELD", common)  # 환경변수로 내보내지 않는다
    # E3: 학습 중에 없어야 할 평가 캐시 목록과, 실험마다 값을 정하는 e3_inputs(export하지 않는다)만 MELD를 다룬다
    allowed = {"MELD_CACHE_REMOTE=", "MELD_ENV_NAME=", "E3_EVAL_PREFIXES=", "E3_EVAL_ENVS="}
    assert not re.search(r"(?m)^\s*export\b", function_body(common, "e3_inputs"))
    rest = common
    for fn in ("require_no_meld", "require_no_eval_inputs", "e3_inputs"):
        rest = rest.replace(function_body(common, fn), "")
    for ln in rest.splitlines():
        s = ln.strip()
        if re.search(r"(?i)meld", s) and not s.startswith("#"):
            assert any(s.startswith(a) for a in allowed), s
    for fn in ("instance_ready", "pytest_step", "build_record_args", "run_step", "start_log", "use_uv", "e3_train_cache",
               "e3_disk_check"):
        assert not re.search(r"(?i)meld|ravdess", function_body(common, fn)), fn


def test_training_commands_carry_records():
    """pilot.sh의 run_pair.py 호출(학습은 이것 하나), final_cv.sh의 run_final_cv.py 호출에 RECORD_ARGS가 붙는다.
    Pilot은 설정의 epoch 끝까지 한 번에 돈다 (--stop-after-epoch, --resume, --smoke-steps 없음, design.md 10절 단계 3).
    final_cv.sh와 evaluate.sh는 --require-record container_image로 돈다."""
    pilot = text("pilot.sh")
    calls = re.findall(r'run_step "단계 3[^"]*" "0" "\$\{PY\[@\]\}" ((?:[^\n]*\\\n)*[^\n]*)', pilot)
    assert len(calls) == 1 and '"${RECORD_ARGS[@]}"' in calls[0] and "scripts/run_pair.py" in calls[0], calls
    assert "-m src.train" not in pilot and pilot.count("scripts/run_pair.py") == 1
    for flag in ("--stop-after-epoch", "--resume", "--smoke-steps", "AMP", "amp_"):
        assert flag not in "\n".join(code_lines("pilot.sh")), flag
    for flag in ('scripts/verify_checkpoint.py "$PILOT_A"', 'scripts/verify_checkpoint.py "$PILOT_B"',
                 'run_step "단계 5 Pilot 보고서" "0 1"', '--devices "$DEVICE_A" "$DEVICE_B"',
                 '--run-group "$RUN_GROUP_PILOT"', "scripts/preflight.py", "pytest_step"):
        assert flag in pilot, flag
    fcv = text("final_cv.sh")
    args = re.search(r"FINAL_CV_ARGS=\((.*?)\)\n", fcv, re.S).group(1)
    for part in ('--run-group "$RUN_GROUP"', '--devices "$DEVICE_A" "$DEVICE_B"', '--export-dir "$EXPORT_DIR"',
                 '"${RECORD_ARGS[@]}"', '--require-record "$REQUIRED_RECORD"', '--config "$TRAIN_CONFIG"'):
        assert part in args, part
    assert fcv.index('"${FINAL_CV_ARGS[@]}" --dry-run') < fcv.index('run_step "단계 4 Final CV" "0 2 3"')
    ev = text("evaluate.sh")
    assert re.search(r'-m src\.evaluate predict --run-group "\$group" \\\n\s+--device "\$DEVICE_A" '
                     r'--require-record "\$REQUIRED_RECORD" --config "\$cfg"', ev)
    rec = function_body(text("common.sh"), "build_record_args")
    assert "img=$(container_image) || exit 1" in rec and '--record "container_image=$img"' in rec


def test_no_delete_no_overwrite_no_tokens_no_piped_install():
    for name in ALL_SCRIPTS:
        code = "\n".join(code_lines(name))
        for pat in (r"\brm\b", r"\brmdir\b", r"\bunlink\b", r"rmtree", r"--delete", r"git clean", r"git reset",
                    r"git stash", r"(?i)token", r"(?i)secret", r"(?i)password", r"ghp_", r"github_pat_", r"/kaggle/",
                    r"(?i)curl[^\n]*\|\s*(sudo\s+)?(ba)?sh", r"(?i)wget", r"\bpip3? install", r"mv -f", r"cp -f",
                    r"--force", r"open\([^)]*[\"']w[\"']"):
            assert not re.search(pat, code), (name, pat)
        assert [ch for ch in ("\u00b7", "\u2014", "\u2013") if ch in text(name)] == []
    urls = set()
    for name in ALL_SCRIPTS:
        urls |= set(re.findall(r"https?://[^\s\"'`)<>]+", text(name)))
    assert urls == {"https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$UV_TARGET.tar.gz",
                    "https://download.pytorch.org/models/resnet18-f37072fd.pth"}
    # 새 파일은 덮어쓰지 않는 방식으로만 쓴다 (zipfile "x", open "x", set -C)
    for name in ("pilot.sh", "final_cv.sh", "evaluate.sh", "setup.sh"):
        src = text(name)
        assert not re.search(r"ZipFile\([^)]*[\"']w[\"']", src)
    # 게이트 판정 코드는 common.sh의 FINAL_GATE_PY 하나다 (final_cv.sh와 scripts/e3/train_e3.sh가 write_final_gate로 부른다)
    gate_py = heredoc("common.sh", "passed = ")
    assert gate_py.count('open(attempt_path, "x"') == 1 and gate_py.count('open(gate_path, "x"') == 1
    assert "passed = " not in text("final_cv.sh") and text("final_cv.sh").count("write_final_gate ") == 1
    assert "(set -C;" in function_body(text("common.sh"), "start_log")


def test_push_meld_checks_gate_before_anything_static():
    src = "\n".join(code_lines("push_meld.sh"))
    i_gate, i_local, i_push = src.index("gate_check python3"), src.index("check_dir_sha"), src.index("push_dir_files")
    assert i_gate < i_local < i_push
    assert src.index("parse_ssh_target") < src.index('GATE_JSON=$(remote_bash "$GATE"')
    assert "for c in $CONDITIONS; do" in src and 'gate_check python3 "$c"' in src  # 두 조건 모두 통과해야 올린다


def test_final_cv_sh_refuses_existing_gate_and_meld_first():
    """final_cv.sh는 조건 인자를 확인하고 그 조건의 게이트 파일이 있으면 무엇보다 먼저 멈춘다. 그다음 MELD 격리를 본다.
    p2는 P1 게이트가 통과이고 그 커밋이 지금 HEAD와 같을 때만 시작한다 (기록을 쓰기 전에 확인한다)."""
    lines = code_lines("final_cv.sh")
    i_gate = next(i for i, ln in enumerate(lines) if ln.startswith('[ ! -e "$GATE_FILE" ] || die'))
    assert lines[3].startswith('[ "$#" -eq 1 ] || die') and lines[i_gate + 1] == "require_no_meld"
    assert all(ln.startswith(("COND=", "TRAIN_CONFIG=", "RUN_GROUP=", "GATE_FILE=")) for ln in lines[4:i_gate])
    src = "\n".join(lines)
    i_p1 = src.index('gate_check "uv run --frozen python" p1 "$COMMIT" < "$P1_GATE"')
    assert src.index('if [ "$COND" = p2 ]; then') < i_p1 < src.index('start_log "$RUN_GROUP"')


def test_evaluate_sh_checks_both_gates_before_meld_and_work():
    src = "\n".join(code_lines("evaluate.sh"))
    i_gate = src.index('gate_check "uv run --frozen python" "$c" "$COMMIT" < "$g"')
    assert src.index("for c in $CONDITIONS; do") < i_gate < src.index('check_dir_sha "$MELD_CACHE_REMOTE" meld_logmel') \
        < src.index("start_log evaluate")
    assert "require_no_meld" not in src


def test_python_parts_syntax_311():
    """스크립트 안 파이썬(heredoc)은 Python 3.11 문법이다 (Mac의 python3로 도는 게이트 판정 포함)."""
    for name in ALL_SCRIPTS:
        for body in re.findall(r"<<'PY'[^\n]*\n(.*?)\nPY\n", text(name), re.S):
            ast.parse(body, feature_version=(3, 11))
            if hasattr(tokenize, "FSTRING_START"):
                assert fstring_311_problems(body) == [], name


# ---------- 설정 파일 ----------
CONFIG_TOOLS = ("scripts/preflight.py", "-m src.train", "scripts/run_pair.py", "scripts/verify_checkpoint.py",
                "scripts/summarize_pilot.py", "scripts/run_final_cv.py", "-m src.evaluate")
CONFIG_CODE = ("load_config", "read_config", "src.config", "src.train", "src.evaluate", "DEFAULT_CONFIG")


def shell_commands(name):
    """(명령, heredoc 본문 또는 None) 목록. 주석 줄을 빼고, 줄 끝 \\로 이어진 줄과 여러 줄에 걸친 배열 정의 NAME=(...)를
    한 명령으로 잇는다. <<'PY' heredoc 본문은 그 명령에 붙인다."""
    lines = text(name).splitlines()
    out, cur, i = [], "", 0
    while i < len(lines):
        s = lines[i].strip()
        i += 1
        if not cur and (not s or s.startswith("#")):
            continue
        cur = f"{cur} {s}" if cur else s
        if cur.endswith("\\"):
            cur = cur[:-1].rstrip()
            continue
        if re.match(r"[A-Z_]+=\(", cur) and cur.count("(") > cur.count(")"):
            continue
        body = None
        if "<<'PY'" in cur:
            j = lines.index("PY", i)
            body, i = "\n".join(lines[i:j]), j + 1
        out.append((cur, body))
        cur = ""
    return out


@pytest.mark.parametrize("name,var,n_tools,want", [("pilot.sh", "PILOT_CONFIG", 5, (0, 0)),
                                                   ("final_cv.sh", "TRAIN_CONFIG", 2, (0, 0)),
                                                   ("evaluate.sh", "cfg", 2, (1, 2))])
def test_every_config_reader_gets_condition_config(name, var, n_tools, want):
    """pilot.sh, final_cv.sh, evaluate.sh에서 설정을 읽는 Python 단계는 모두 그 조건의 설정 파일(common.sh의
    condition_config로 정한 변수)을 받는다. 도구 호출(배열 정의 포함)에는 --config "$<변수>"가 있고, 설정을 읽는 heredoc과
    -c 코드는 첫 인자로 그 변수를 받아 sys.argv[1]에서 읽는다. 기본 설정(DEFAULT_CONFIG, 인자 없는 load_config())으로
    돌아가는 곳이 없다."""
    cmds = shell_commands(name)
    tools = [c for c, _ in cmds if any(t in c for t in CONFIG_TOOLS)]
    assert len(tools) == n_tools, tools
    for c in tools:
        assert c.count(f'--config "${var}"') == 1, c
        assert "baseline" not in c and not re.search(rf'--config (?!"\${var}")', c), c
    readers = 0
    for c, body in cmds:
        if body is not None and any(w in body for w in CONFIG_CODE):
            readers += 1
            assert re.search(rf'"\$\{{PY\[@\]\}}" - "\${var}"( |$)', c), c
            assert "DEFAULT_CONFIG" not in body and re.findall(r"(?:load|read)_config\(([^)]*)\)", body) == ["sys.argv[1]"]
    py_c = [c for c, _ in cmds if re.search(r'"\$\{PY\[@\]\}" -c ', c)]
    for c in py_c:
        assert re.search(rf'"\$\{{PY\[@\]\}}" -c "\$CFG_READ" "\${var}" ', c), c
    src = text(name)
    assert "DEFAULT_CONFIG" not in src and "load_config()" not in src and "read_config()" not in src
    assert not [ln for ln in code_lines(name) if "baseline" in ln]
    assert (readers, len(py_c)) == want
    if py_c:
        (cfg_read,) = [c for c, _ in cmds if c.startswith("CFG_READ=")]
        assert "load_config(sys.argv[1])" in cfg_read
    assert re.search(rf'(?m)^\s*(local )?{var}=\$\(condition_config ', src) or f"{var}=$(condition_config" in src


def test_no_remote_script_falls_back_to_default_config():
    """common.sh와 다른 스크립트에도 기본 설정을 읽는 코드가 없다 (설정 파일은 condition_config로만 정한다)."""
    for name in ALL_SCRIPTS:
        code = "\n".join(code_lines(name))
        assert "DEFAULT_CONFIG" not in code and "baseline" not in code, name
        assert "load_config()" not in code and "read_config()" not in code, name
        if name not in ("pilot.sh", "final_cv.sh", "evaluate.sh"):  # 프로세스 이름(src.train 등)을 찾는 패턴은 뺀다
            assert not any(w in code for w in ("load_config", "read_config", "src.config", "import src.", "from src.")), name
            assert not any(t in code for t in CONFIG_TOOLS if t.startswith("scripts/")), name
    assert "TRAIN_CONFIG=" not in text("common.sh")
    ready = function_body(text("common.sh"), "instance_ready")
    assert '[ -f "$c" ] || die' in ready and 'for c in "$@"; do' in ready


def _load_tool(name):
    spec = importlib.util.spec_from_file_location(f"remote_config_tools_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_config_tools_have_config_option_with_unchanged_default():
    """원격 스크립트가 --config를 주는 도구는 모두 그 옵션이 있고 기본값은 configs/v2_p1.yaml(DEFAULT_CONFIG)이다."""
    import src.evaluate as E

    parsers = {"src.train": T.build_parser()}
    for n in ("preflight", "run_pair", "verify_checkpoint", "summarize_pilot", "run_final_cv"):
        parsers[n] = _load_tool(n).build_parser()
    for n, ap in parsers.items():
        act = ap._option_string_actions.get("--config")
        assert act is not None and act.default == DEFAULT_CONFIG, n
    for cmd in ("predict", "metrics"):
        extra = ["--device", "cpu"] if cmd == "predict" else []
        args = E.build_parser().parse_args([cmd, "--run-group", "g", *extra, "--config", "configs/v2_p2.yaml"])
        assert args.config == Path("configs/v2_p2.yaml")
        assert E.build_parser().parse_args([cmd, "--run-group", "g", *extra]).config == DEFAULT_CONFIG


# ---------- common.sh 함수 ----------
def bash_common(script, *args, env=None):
    return subprocess.run([BASH, "-c", f'set -euo pipefail; source "$1"; shift; {script}', "_",
                           str(REMOTE / "common.sh"), *args], capture_output=True, text=True, env=env)


@pytest.mark.parametrize("spec, cmd, rsh", [
    ("ssh -p 12345 root@1.2.3.4", "ssh -p 12345 root@1.2.3.4", "ssh -p 12345"),
    ("root@1.2.3.4", "ssh root@1.2.3.4", "ssh"),
    ("ssh -i /k/id -p 7 root@h.example", "ssh -i /k/id -p 7 root@h.example", "ssh -i /k/id -p 7"),
    ("ssh -p 1 root@h -L 8080:localhost:8080", None, None),
    ("ssh -L 8080:localhost:8080 root@h", None, None),
    ("", None, None),
    ("ssh", None, None),
    ("ssh -p 1 -o ProxyCommand='x y' root@h", None, None),
])
def test_parse_ssh_target(spec, cmd, rsh):
    r = bash_common('parse_ssh_target "$1"; printf "%s\\n" "${SSH_CMD[*]}" "$RSYNC_RSH" "$SSH_DEST"', spec)
    if cmd is None:
        assert r.returncode != 0 and "멈춤" in r.stderr
        return
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == [cmd, rsh, cmd.split()[-1]]


GATE_FORMAT = "tone_emotion_v2_remote_final_gate_v1"


def gate(**kw):
    g = {"format": GATE_FORMAT, "condition": "p1", "passed": True, "run_final_cv_exit_code": 0,
         "all_complete": True, "invocation_exit_code": 0, "dry_run": False, "commit": "c" * 40,
         "counts": {"complete": 15}}
    g.update(kw)
    return json.dumps(g)


@pytest.mark.parametrize("data, commit, ok", [
    (gate(), None, True),
    (gate(), "c" * 40, True),
    (gate(), "d" * 40, False),
    (gate(condition="p2"), None, False),
    (gate(condition=None), None, False),
    (gate(run_final_cv_exit_code=3), None, False),
    (gate(all_complete=False), None, False),
    (gate(all_complete=None), None, False),
    (gate(dry_run=True), None, False),
    (gate(dry_run=0), None, False),
    (gate(invocation_exit_code=2), None, False),
    (gate(passed=False), None, False),
    (gate(passed=1), None, False),
    (gate(format="x"), None, False),
    ("{not json", None, False),
    ("[]", None, False),
    ("", None, False),
])
def test_gate_check(data, commit, ok, tmp_path):
    f = tmp_path / "gate.json"
    f.write_text(data, encoding="utf-8")
    r = bash_common('gate_check python3 "$@" < "$GATE_IN"', "p1", *([commit] if commit else []),
                    env={**os.environ, "GATE_IN": str(f)})
    assert (r.returncode == 0) is ok, r.stdout + r.stderr
    if ok:  # 같은 파일이 다른 조건의 게이트로는 통과하지 않는다
        r = bash_common('gate_check python3 "$@" < "$GATE_IN"', "p2", env={**os.environ, "GATE_IN": str(f)})
        assert r.returncode != 0


# ---------- 인스턴스 스크립트 안의 파이썬 ----------
def status_obj(all_complete=True, exit_code=0, dry_run=False, required=("container_image",)):
    return {"all_complete": all_complete, "counts": {"complete": 15} if all_complete else {"failed": 1},
            "config": {"pair_timeout_seconds": 1800},
            "environment": {"check": {"ok": True, "problems": [], "values": {"device_name": ["GPU"]}}},
            "invocation": {"exit_code": exit_code, "dry_run": dry_run, "required_records": list(required),
                           "stop": None if exit_code == 0 else {"reason": "x", "pair": None, "detail": None}}}


V2_GATE_BASIS = "design.md 10절 단계 4: 30회 모두 정상 종료"  # final_cv.sh가 write_final_gate에 주는 근거
# common.sh로 옮기기 전 final_cv.sh가 쓰던 rule 문장 그대로 (v2 게이트 파일의 내용이 바뀌지 않았다)
V2_GATE_RULE = ("run_final_cv 종료 코드 0, 상태 파일 all_complete true, 그 실행의 종료 코드 0, dry-run 아님, 그리고 그 "
                "실행이 --require-record container_image로 돌았다 (design.md 10절 단계 4: 30회 모두 정상 종료). 통과일 때만 "
                "게이트 파일을 한 번 쓴다")


def run_gate_writer(tmp_path, status, code, name, cond="p1", config="configs/v2_p1.yaml", group="final_p1",
                    basis=V2_GATE_BASIS):
    body = heredoc("common.sh", "passed = ")
    sp = tmp_path / "final_cv_status.json"
    if status is not None:
        sp.write_text(json.dumps(status), encoding="utf-8")
    attempt, gate_path = tmp_path / f"attempt_{name}.json", tmp_path / f"{group}_gate.json"
    r = subprocess.run([sys.executable, "-c", body, str(sp), str(code), "c" * 40, str(attempt), str(gate_path),
                        GATE_FORMAT, f"/w/logs/{group}.log", "container_image", cond, config, group, basis],
                       capture_output=True, text=True)
    return r, attempt, gate_path


@pytest.mark.parametrize("case", ["pass", "exit3", "exit2", "not_complete", "dry_run", "no_require", "no_status"])
def test_final_cv_gate_writer(tmp_path, case):
    """final_cv.sh 단계 5의 판정. 통과일 때만 그 조건의 게이트 파일을 쓰고, 그 파일은 push_meld.sh, evaluate.sh, final_cv.sh
    p2의 gate_check(같은 조건)를 통과한다. 통과가 아니면 시도 기록만 남는다."""
    status, code = status_obj(), 0
    if case == "exit3":
        status, code = status_obj(all_complete=False, exit_code=3), 3
    elif case == "exit2":
        status, code = status_obj(all_complete=True, exit_code=2), 2
    elif case == "not_complete":
        status = status_obj(all_complete=False)
    elif case == "dry_run":
        status = status_obj(dry_run=True)
    elif case == "no_require":
        status = status_obj(required=())
    elif case == "no_status":
        status = None
    r, attempt, gate_path = run_gate_writer(tmp_path, status, code, case)
    rec = json.loads(attempt.read_text(encoding="utf-8"))
    assert rec["passed"] is (case == "pass") and rec["commit"] == "c" * 40
    assert (rec["condition"], rec["config"], rec["run_group"]) == ("p1", "configs/v2_p1.yaml", "final_p1")
    assert rec["rule"] == V2_GATE_RULE
    if case != "pass":
        assert r.returncode != 0 and not gate_path.exists()
        return
    assert r.returncode == 0, r.stdout + r.stderr
    assert gate_path.read_bytes() == attempt.read_bytes()
    chk = bash_common('gate_check python3 p1 "$1" < "$GATE_IN"', "c" * 40, env={**os.environ, "GATE_IN": str(gate_path)})
    assert chk.returncode == 0, chk.stdout
    before = gate_path.read_bytes()
    r2, _, _ = run_gate_writer(tmp_path, status, code, "again")
    assert r2.returncode != 0 and "FileExistsError" in r2.stderr and gate_path.read_bytes() == before  # 덮어쓰지 않는다


def test_evaluate_export_block(tmp_path):
    """평가 산출물 내보내기(common.sh의 EVAL_EXPORT_PY, evaluate.sh와 scripts/e3/eval_e3.sh가 export_eval_files로 부른다)는
    파일 목록(경로, 크기, sha256) manifest를 함께 쓰고, 이미 있는 zip은 같을 때만 그대로 둔다."""
    body = heredoc("common.sh", "evaluation_export_manifest.json")
    assert "evaluation_export_manifest.json" not in text("evaluate.sh")
    assert 'export_eval_files "$EVAL_DIR" "$zip" "scripts/remote/evaluate.sh가 만들었다. 평가 산출물의 사본이다" "$@"' \
        in text("evaluate.sh")
    runs = tmp_path / "runs"
    ev = runs / "final_p1" / "evaluation"
    ev.mkdir(parents=True)
    (ev / "a.csv").write_text("x,y\n1,2\n", encoding="utf-8")
    (ev / "b.json").write_text("{}", encoding="utf-8")
    zp = tmp_path / "export" / "e.zip"
    zp.parent.mkdir()

    def call():
        return subprocess.run([sys.executable, "-c", body, str(ev), str(zp), str(runs), "note x", "a.csv", "b.json"],
                              capture_output=True, text=True)

    r = call()
    assert r.returncode == 0, r.stderr
    with zipfile.ZipFile(zp) as zf:
        man = json.loads(zf.read("evaluation_export_manifest.json"))
        assert man["format"] == "tone_emotion_v2_evaluation_export_v1" and man["note"] == "note x"
        assert [f["path"] for f in man["files"]] == ["final_p1/evaluation/a.csv", "final_p1/evaluation/b.json"]
        assert man["files"][0]["sha256"] == sha((ev / "a.csv").read_bytes())
    before = zp.read_bytes()
    assert call().returncode == 0 and zp.read_bytes() == before  # 같으면 그대로 둔다
    (ev / "a.csv").write_text("x,y\n1,3\n", encoding="utf-8")
    r = call()
    assert r.returncode != 0 and "덮어쓰지 않는다" in r.stderr and zp.read_bytes() == before
    assert sorted(p.name for p in zp.parent.iterdir()) == ["e.zip"]


# ---------- Mac 쪽 흐름 (가짜 ssh, rsync) ----------
FAKE_SSH = r"""#!/usr/bin/env bash
# 가짜 ssh: 옵션을 건너뛰고 목적지 뒤의 명령을 이 컴퓨터의 bash로 돌린다. /workspace는 FAKE_WS로 바꾼다
args=("$@")
i=0
while [ "$i" -lt "${#args[@]}" ]; do
  case "${args[$i]}" in
    -p|-i|-o|-l|-F|-J) i=$((i + 2)) ;;
    -*) i=$((i + 1)) ;;
    *) break ;;
  esac
done
dest=${args[$i]}
cmd="${args[*]:$((i + 1))}"
# FAKE_SSH_FAIL 파일의 숫자만큼 연결 실패(255)를 흉내 낸다
if [ -n "${FAKE_SSH_FAIL:-}" ] && [ -s "$FAKE_SSH_FAIL" ] && [ "$(cat "$FAKE_SSH_FAIL")" -gt 0 ]; then
  echo $(( $(cat "$FAKE_SSH_FAIL") - 1 )) > "$FAKE_SSH_FAIL"
  printf 'ssh-fail %s\n' "$dest" >> "$FAKE_LOG"
  echo "ssh: connect to host example.test port 2222: Connection refused" >&2
  exit 255
fi
printf 'ssh %s | %s\n' "$dest" "$cmd" >> "$FAKE_LOG"
[ -z "${FAKE_PROC:-}" ] || cmd=${cmd// \/proc / $FAKE_PROC }
cmd=${cmd//\/workspace/$FAKE_WS}
exec bash -c "$cmd"
"""

FAKE_RSYNC = r"""#!/usr/bin/env bash
# 가짜 rsync: -e 값을 버리고 host:/workspace를 FAKE_WS로 바꿔 이 컴퓨터의 rsync를 부른다
out=()
skip=0
for a in "$@"; do
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  case "$a" in
    -e) skip=1; continue ;;
    *:/workspace*) a="$FAKE_WS${a#*:/workspace}" ;;
  esac
  out+=("$a")
done
printf 'rsync %s\n' "${out[*]}" >> "$FAKE_LOG"
exec "$REAL_RSYNC" "${out[@]}"
"""


def git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.test", "-c", "commit.gpgsign=false",
                           *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


class Remote:
    """임시 git 저장소(scripts/remote 사본), 가짜 /workspace, 가짜 입력 파일, 가짜 ssh와 rsync."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.ws = tmp / "ws"
        self.ws.mkdir()
        self.log = tmp / "fake.log"
        self.log.write_text("", encoding="utf-8")
        self.bin = tmp / "bin"
        self.bin.mkdir()
        for name, body in (("ssh", FAKE_SSH), ("rsync", FAKE_RSYNC)):
            (self.bin / name).write_text(body, encoding="utf-8")
        if shutil.which("tmux") is None:  # 인스턴스에서 apt로 설치하는 명령 (push_code.sh가 있는지 본다)
            (self.bin / "tmux").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        if shutil.which("sha256sum") is None:
            (self.bin / "sha256sum").write_text('#!/bin/sh\nexec shasum -a 256 "$@"\n', encoding="utf-8")
        for p in self.bin.iterdir():
            p.chmod(0o755)
        self.caches = {}
        lines = []
        for prefix in ("logmel", "meld_logmel"):
            d = tmp / "local" / prefix
            d.mkdir(parents=True)
            for n in ("logmel.npy", "index.csv", "meta.json"):
                data = f"{prefix} {n}\n".encode() * 100
                (d / n).write_bytes(data)
                lines.append(f"{sha(data)}  {prefix}/{n}")
            self.caches[prefix] = d
        lines.append(f"{sha(b'w')}  checkpoints/resnet18-f37072fd.pth")
        e3_lines = []  # E3 캐시 (inputs_e3.sha256의 접두어 7개)
        for prefix, (data_name, *_) in E3_INPUTS.items():
            d = tmp / "local" / prefix
            d.mkdir(parents=True)
            for n in (data_name, "index.csv", "meta.json"):
                data = f"{prefix} {n}\n".encode() * 50
                (d / n).write_bytes(data)
                e3_lines.append(f"{sha(data)}  {prefix}/{n}")
            self.caches[prefix] = d
        self.repo = tmp / "repo"
        (self.repo / "scripts" / "remote").mkdir(parents=True)
        for n in ALL_SCRIPTS:
            shutil.copy2(REMOTE / n, self.repo / "scripts" / "remote" / n)
        shutil.copytree(REPO / "scripts" / "e3", self.repo / "scripts" / "e3")
        (self.repo / "scripts" / "remote" / "inputs.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.repo / "scripts" / "remote" / "inputs_e3.sha256").write_text("\n".join(e3_lines) + "\n", encoding="utf-8")
        (self.repo / ".gitignore").write_text("outputs/cache/\n", encoding="utf-8")
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "init")
        self.commit = git(self.repo, "rev-parse", "HEAD")

    def env(self, **extra):
        env = {k: v for k, v in os.environ.items()
               if k not in ("LOGMEL_CACHE_DIR", "MELD_LOGMEL_CACHE_DIR") and k not in E3_CACHE_ENVS}
        env.update(PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", FAKE_WS=str(self.ws), FAKE_LOG=str(self.log),
                   REAL_RSYNC=REAL_RSYNC or "", TMPDIR=str(self.tmp))
        env.update(extra)
        return env

    def run(self, name, *args, **env):
        sub = "e3" if name in E3_SCRIPTS else "remote"
        return subprocess.run([BASH, str(self.repo / "scripts" / sub / name), *args], capture_output=True,
                              text=True, env=self.env(**env), cwd=self.tmp)

    def calls(self, kind):
        return [ln for ln in self.log.read_text(encoding="utf-8").splitlines() if ln.startswith(kind + " ")]

    def files(self, root=None):
        root = Path(root or self.ws)
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


needs_rsync = pytest.mark.skipif(REAL_RSYNC is None, reason="rsync가 없다")


@pytest.fixture
def remote(tmp_path):
    return Remote(tmp_path)


def test_push_code_clones_commit_detached_and_refuses_existing(remote):
    r = remote.run("push_code.sh", SSH_TARGET, remote.commit)
    assert r.returncode == 0, r.stdout + r.stderr
    d = remote.ws / f"repo_{remote.commit[:12]}"
    assert git(d, "rev-parse", "HEAD") == remote.commit and git(d, "status", "--porcelain", "--untracked-files=all") == ""
    assert git(d, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"  # detached
    bundles = sorted((remote.ws / "inputs" / "bundles").iterdir())
    assert len(bundles) == 1 and re.fullmatch(rf"tone_{remote.commit[:12]}_\d{{8}}T\d{{6}}Z\.bundle", bundles[0].name)
    assert all(c.startswith("ssh root@example.test | ") for c in remote.calls("ssh"))
    before = remote.files()
    r = remote.run("push_code.sh", SSH_TARGET, remote.commit[:12])
    assert r.returncode != 0 and "이미 있다" in r.stderr
    assert remote.files() == before  # 아무것도 올리거나 바꾸지 않았다


def test_push_code_refuses_dirty_repo_or_unknown_commit(remote):
    r = remote.run("push_code.sh", SSH_TARGET, "0" * 40)
    assert r.returncode != 0 and "없다" in r.stderr
    (remote.repo / "new.txt").write_text("x", encoding="utf-8")
    r = remote.run("push_code.sh", SSH_TARGET, remote.commit)
    assert r.returncode != 0 and "커밋되지 않은 변경" in r.stderr
    assert remote.calls("ssh") == [] and remote.files() == {}


@needs_rsync
def test_push_inputs_uploads_missing_only_and_refuses_different(remote):
    env = {"LOGMEL_CACHE_DIR": str(remote.caches["logmel"])}
    r = remote.run("push_inputs.sh", SSH_TARGET, **env)
    assert r.returncode == 0, r.stdout + r.stderr
    got = remote.files(remote.ws / "inputs" / "logmel")
    assert got == remote.files(remote.caches["logmel"])
    assert not (remote.ws / "inputs" / "meld_logmel").exists()  # MELD는 올리지 않는다
    n_rsync = len(remote.calls("rsync"))
    r = remote.run("push_inputs.sh", SSH_TARGET, **env)
    assert r.returncode == 0 and "올릴 파일이 없다" in r.stdout and len(remote.calls("rsync")) == n_rsync
    (remote.ws / "inputs" / "logmel" / "index.csv").write_bytes(b"other")
    r = remote.run("push_inputs.sh", SSH_TARGET, **env)
    assert r.returncode != 0 and "덮어쓰지 않는다" in r.stderr
    assert (remote.ws / "inputs" / "logmel" / "index.csv").read_bytes() == b"other"
    assert len(remote.calls("rsync")) == n_rsync


def test_push_inputs_refuses_bad_local_cache(remote):
    (remote.caches["logmel"] / "meta.json").write_bytes(b"changed")
    r = remote.run("push_inputs.sh", SSH_TARGET, LOGMEL_CACHE_DIR=str(remote.caches["logmel"]))
    assert r.returncode != 0 and remote.calls("ssh") == [] and remote.files() == {}


def write_gates(remote, p1=None, p2=None):
    logs = remote.ws / "logs"
    logs.mkdir(exist_ok=True)
    for c, data in (("p1", p1), ("p2", p2)):
        if data is not None:
            (logs / f"final_{c}_gate.json").write_text(data, encoding="utf-8")


@needs_rsync
@pytest.mark.parametrize("case", ["missing", "p1_only", "p2_only", "exit3", "not_complete", "dry_run", "not_passed",
                                  "broken", "wrong_condition"])
def test_push_meld_uploads_nothing_without_passing_gates(remote, case):
    """두 조건(P1, P2)의 게이트 파일 가운데 하나라도 없거나 통과가 아니면 로컬 캐시를 보기 전에 멈추고 아무것도 올리지
    않는다 (design.md 9절: MELD 캐시는 본 실행이 모두 끝난 뒤에만 올린다)."""
    ok1, ok2 = gate(), gate(condition="p2")
    bad = {"exit3": gate(run_final_cv_exit_code=3, passed=False), "not_complete": gate(all_complete=False),
           "dry_run": gate(dry_run=True), "not_passed": gate(passed=False), "broken": "{"}
    if case == "p1_only":
        write_gates(remote, p1=ok1)
    elif case == "p2_only":
        write_gates(remote, p2=ok2)
    elif case == "wrong_condition":  # P1 게이트를 P2 이름으로 복사했다
        write_gates(remote, p1=ok1, p2=ok1)
    elif case in bad:
        write_gates(remote, p1=ok1, p2=bad[case])
    r = remote.run("push_meld.sh", SSH_TARGET, MELD_LOGMEL_CACHE_DIR=str(remote.tmp / "nowhere"))
    assert r.returncode != 0 and "게이트" in r.stdout + r.stderr
    assert "nowhere" not in r.stdout + r.stderr  # 로컬 캐시를 보기 전에 멈췄다
    assert not (remote.ws / "inputs").exists() and remote.calls("rsync") == []


@needs_rsync
def test_push_meld_uploads_after_passing_gates(remote):
    write_gates(remote, p1=gate(), p2=gate(condition="p2"))
    r = remote.run("push_meld.sh", SSH_TARGET, MELD_LOGMEL_CACHE_DIR=str(remote.caches["meld_logmel"]))
    assert r.returncode == 0, r.stdout + r.stderr
    assert remote.files(remote.ws / "inputs" / "meld_logmel") == remote.files(remote.caches["meld_logmel"])
    calls = remote.calls("ssh")
    assert "final_p1_gate.json" in calls[0] and "final_p2_gate.json" in calls[1]  # 처음 두 원격 호출이 게이트 확인이다
    (remote.caches["meld_logmel"] / "index.csv").write_bytes(b"changed")  # 로컬이 다르면 올리지 않는다
    n = len(remote.calls("rsync"))
    r = remote.run("push_meld.sh", SSH_TARGET, MELD_LOGMEL_CACHE_DIR=str(remote.caches["meld_logmel"]))
    assert r.returncode != 0 and len(remote.calls("rsync")) == n


@needs_rsync
def test_fetch_results_copies_and_checks_sha256(remote):
    for rel, data in (("runs_pilot/pilot_p1/x.json", b"{}"), ("runs/final_p1/fold0_seed2026_A/best.pt", b"pt" * 1000),
                      ("export/a.zip", b"zip"), ("logs/final_p1_gate.json", b"{}")):
        p = remote.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    dest = remote.tmp / "fetched"
    r = remote.run("fetch_results.sh", SSH_TARGET, str(dest))
    assert r.returncode == 0, r.stdout + r.stderr
    got = remote.files(dest)
    for rel, data in remote.files().items():
        assert got[rel] == data
    lists = sorted(p.name for p in dest.iterdir() if p.is_file())
    assert len(lists) == 2 and lists[0].startswith("local_sha256_") and lists[1].startswith("remote_sha256_")
    assert (dest / lists[0]).read_text(encoding="utf-8") == (dest / lists[1]).read_text(encoding="utf-8")
    assert len((dest / lists[0]).read_text(encoding="utf-8").splitlines()) == 4
    before = remote.files(dest)
    r = remote.run("fetch_results.sh", SSH_TARGET, str(dest))
    assert r.returncode != 0 and "비어 있지 않다" in r.stderr and remote.files(dest) == before
    assert remote.files() != {}  # 인스턴스의 파일은 그대로다


@needs_rsync
def test_fetch_results_inside_repo_only_where_ignored(remote):
    (remote.ws / "logs").mkdir()
    (remote.ws / "logs" / "a.log").write_text("x", encoding="utf-8")
    r = remote.run("fetch_results.sh", SSH_TARGET, str(remote.repo / "results"))
    assert r.returncode != 0 and ".gitignore" in r.stderr and not (remote.repo / "results").exists()
    assert remote.calls("ssh") == []
    (remote.repo / "outputs" / "cache").mkdir(parents=True)
    r = remote.run("fetch_results.sh", SSH_TARGET, str(remote.repo / "outputs" / "cache" / "fetch1"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert git(remote.repo, "status", "--porcelain", "--untracked-files=all") == ""


def test_this_test_file_python311_syntax():
    src = Path(__file__).read_text(encoding="utf-8")
    ast.parse(src, feature_version=(3, 11))
    if hasattr(tokenize, "FSTRING_START"):
        assert fstring_311_problems(src) == []
    assert [ch for ch in ("\u00b7", "\u2014", "\u2013") if ch in src] == []


@pytest.mark.parametrize("header, want", [
    ("| NVIDIA-SMI 595.91.07    Driver Version: 595.91.07    CUDA Version: 13.2     |", "13.2"),
    ("| NVIDIA-SMI 615.71.09              KMD Version: 615.71.09     CUDA UMD Version: 13.4     |", "13.4"),
])
def test_cuda_driver_version_reads_old_and_new_nvidia_smi(header, want):
    """common.sh의 cuda_driver_version이 옛 형식(CUDA Version)과 615 계열 형식(CUDA UMD Version)을 모두 읽는다
    (2026-12-11 vast.ai 인스턴스의 드라이버 615.71.09에서 새 형식을 확인했다)."""
    script = f'source "{REMOTE / "common.sh"}"; nvidia-smi() {{ printf "%s\\n" "$HDR"; }}; cuda_driver_version'
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={**os.environ, "HDR": header})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == want


def test_gpu_helpers_survive_sigpipe_under_pipefail():
    """driver_version과 cuda_driver_version이 첫 줄만 쓸 때도 앞 명령을 SIGPIPE로 끊지 않는다.
    head -n 1로 자르면 nvidia-smi가 SIGPIPE(141)를 받고 pipefail 때문에 setup.sh가 멈췄다 (2026-12-11 vast.ai 인스턴스).
    가짜 nvidia-smi가 첫 줄 뒤에 잠시 쉬고 더 써서, 앞 명령이 늦게 쓰는 경우를 매번 재현한다."""
    header = "| NVIDIA-SMI 615.71.09              KMD Version: 615.71.09     CUDA UMD Version: 13.4     |"
    script = f'''
set -euo pipefail
source "{REMOTE / "common.sh"}"
nvidia-smi() {{
  if [ "${{1:-}}" = "--query-gpu=index,name,driver_version,memory.total" ]; then
    echo "0, NVIDIA GeForce RTX 3090, 615.71.09, 24576 MiB"; sleep 0.3
    for i in $(seq 1 2000); do echo "1, NVIDIA GeForce RTX 3090, 615.71.09, 24576 MiB"; done
  else
    echo "$HDR"; sleep 0.3
    for i in $(seq 1 2000); do echo "| filler line $i |"; done
  fi
}}
d=$(driver_version); c=$(cuda_driver_version)
echo "$d $c"
'''
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env={**os.environ, "HDR": header})
    assert out.returncode == 0, (out.returncode, out.stderr)
    assert out.stdout.strip() == "615.71.09 13.4"


def test_remote_scripts_do_not_cut_pipelines_with_head():
    """pipefail 아래에서 head로 파이프를 자르는 줄이 다시 들어오지 않게 막는다 (|| true로 감싼 줄은 허용)."""
    bad = []
    for path in sorted(REMOTE.glob("*.sh")):
        for no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\|\s*head\b", line) and "|| true" not in line and not line.lstrip().startswith("#"):
                bad.append(f"{path.name}:{no}: {line.strip()}")
    assert not bad, bad


# ---------- 작업 실행과 상태 (launch.sh, status.sh, pull_exports.sh, 실패 요약) ----------
FAKE_TMUX = r"""#!/usr/bin/env bash
# 가짜 tmux: 세션을 FAKE_TMUX_DIR/sessions 아래 파일로 둔다. new-session은 명령을 그 자리에서 끝까지 돌린다 (TMUX를 붙여).
# FAKE_TMUX_KEEP=1이면 명령이 끝나도 세션을 남기고, FAKE_TMUX_FAIL=1이면 new-session이 실패한다
d=${FAKE_TMUX_DIR:?}/sessions
o=${FAKE_TMUX_DIR:?}/out
mkdir -p "$d" "$o"
printf 'tmux %s\n' "$*" >> "$FAKE_LOG"
case "$1" in
  has-session)
    [ "$2" = -t ] || exit 2
    [ -e "$d/${3#=}" ]
    ;;
  ls|list-sessions)
    n=0
    for f in "$d"/*; do
      [ -e "$f" ] || continue
      echo "${f##*/}: 1 windows (created fake)"
      n=$((n + 1))
    done
    [ "$n" -gt 0 ] || { echo "no server running" >&2; exit 1; }
    ;;
  new-session)
    shift
    name="" dir=$PWD
    while [ "$#" -gt 1 ]; do
      case "$1" in
        -d) shift ;;
        -s) name=$2; shift 2 ;;
        -c) dir=$2; shift 2 ;;
        *) break ;;
      esac
    done
    { [ -n "$name" ] && [ ! -e "$d/$name" ]; } || { echo "duplicate session: $name" >&2; exit 1; }
    [ "${FAKE_TMUX_FAIL:-0}" != 1 ] || { echo "fake tmux: cannot create" >&2; exit 1; }
    : > "$d/$name"
    code=0
    (cd "$dir" && TMUX=fake bash -c "$1") >> "$o/$name.out" 2>&1 < /dev/null || code=$?
    echo "$code" >> "$o/$name.code"
    [ "${FAKE_TMUX_KEEP:-0}" = 1 ] || rm "$d/$name"
    ;;
  *) exit 0 ;;
esac
"""

FAKE_NVIDIA_SMI = r"""#!/usr/bin/env bash
case "$1" in
  --query-gpu=index,name,utilization.gpu,memory.used,memory.total)
    echo "0, NVIDIA GeForce RTX 3090, 97 %, 21000 MiB, 24576 MiB"
    echo "1, NVIDIA GeForce RTX 3090, 95 %, 20500 MiB, 24576 MiB" ;;
  --query-gpu=index,uuid) echo "0, GPU-aaaa"; echo "1, GPU-bbbb" ;;
  --query-compute-apps=gpu_uuid,pid,process_name,used_memory) echo "GPU-bbbb, 4243, python, 20000 MiB" ;;
  *) exit 9 ;;
esac
"""

FAKE_UV = '#!/bin/sh\nif [ "$1 $2" = "python find" ]; then printf "%s\\n" "$FAKE_PY"; exit 0; fi\nexit 2\n'
JOB_STUB = '#!/usr/bin/env bash\necho "stub {job} args [$*] in $PWD"\nexit "${{STUB_EXIT:-0}}"\n'
TRAIN_ARGV = ["/workspace/repo_x/.venv/bin/python", "-m", "src.train", "--fold", "0", "--seed", "2026", "--model", "B"]
SECRET_VALUE = "sk-should-never-be-printed-123"


def write_exec(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def fake_proc(root, procs):
    """procs: {pid: argv}. <root>/<pid>/cmdline은 NUL로 이은 인자 (리눅스 /proc와 같은 모양)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "self").mkdir(exist_ok=True)  # 숫자가 아닌 항목은 건너뛴다
    for pid, argv in procs.items():
        d = root / str(pid)
        d.mkdir()
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
    return root


def write_json_file(path, obj, mtime=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def job_state_file(logs, job, stamp, status, exit_code=None):
    script = f"scripts/remote/final_cv.sh {job[6:]}" if job.startswith("final_") else f"scripts/remote/{job}.sh"
    body = {"format": "tone_emotion_remote_job_v1", "job": job, "script": script,
            "commit": "c" * 40, "repo": "/workspace/repo_cccccccccccc", "tmux_session": f"tone_{job}",
            "state_file": f"/workspace/logs/job_{job}_{stamp}.json", "status": status, "exit_code": exit_code,
            "signal": None, "started_at": "2026-12-11T01:00:00Z", "ended_at": None, "updated_at": "2026-12-11T01:00:00Z"}
    p = logs / f"job_{job}_{stamp}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in body.items()) + "\n}\n",
                 encoding="utf-8")
    return p


def failure_tree(runs, group="pilot_p1"):
    """B가 유한하지 않은 loss로 멈춘 실행 하나, 그 쌍의 pair_result.json, Final CV 실패 기록 하나. failure.json의 키는
    src.train이 쓰는 것과 같다 (violations는 요약이 있으면 출력하는 선택 키다)."""
    run = runs / group / "fold0_seed2026_B"
    write_json_file(run / "failure.json", {
        "time": "2026-12-11T02:03:04Z", "epoch": 2, "step": 7, "global_step": 203, "where": "loss",
        "values": {"ce": 1.2, "sac": "nan", "total": "nan"}, "violations": ["step 7: total nan"], "note": "x"})
    write_json_file(run / "run_meta.json", {
        "fold_id": 0, "seed": 2026, "model_type": "B", "run_group": group, "code": {"commit": "a" * 40, "dirty": False},
        "sessions": [{"code": {"commit": "b" * 40, "dirty": False}, "end": {"status": "failed", "last_epoch": 1}}]})
    write_json_file(runs / group / "pair_logs" / "fold0_seed2026" / "20261211T010000Z_train" / "pair_result.json", {
        "mode": "train", "fold_id": 0, "seed": 2026, "run_group": group, "exit_code": 3,
        "processes": {"A": {"returncode": 0}, "B": {"returncode": 3}}, "timeout": {"timed_out": False},
        "pair_check": {"mismatches": []}})
    write_json_file(runs / group / "final_cv_failures" / "fold0_seed2026_20261211T020000Z.json",
                    {"fold_id": 0, "seed": 2026, "kind": "train", "reason": "pair_result exit 3"})
    return run


def test_new_scripts_never_set_meld_and_launch_runs_job_scripts_unchanged():
    """새 스크립트는 MELD 캐시 환경변수를 만들거나 넘기지 않는다. status.sh는 MELD 캐시 폴더가 있는지 보기만 한다.
    launch.sh는 작업 스크립트를 인자 없이 bash로 부르기만 한다."""
    for name in ("launch.sh", "status.sh", "pull_exports.sh"):
        src = "\n".join(code_lines(name))
        assert "MELD_LOGMEL_CACHE_DIR" not in src and "MELD_ENV_NAME" not in src and "EVAL_ENV" not in src
        assert not re.search(r"(?im)^\s*export[^\n]*meld", src)
    assert not re.search(r"(?i)meld", "\n".join(code_lines("launch.sh")) + "\n".join(code_lines("pull_exports.sh")))
    meld = [ln.strip() for ln in code_lines("status.sh") if re.search(r"(?i)meld", ln)]
    # MELD 캐시 폴더가 있는지, E3 평가 산출물 파일(meld_predictions.csv, meld_metrics_by_model.csv)이 몇 개인지만 본다
    assert len(meld) == 5 and all("meld_cache" in ln or "MELD_CACHE_REMOTE" in ln
                                  or ln.startswith(("np=$(count_match ", "nm=$(count_match ")) for ln in meld), meld
    launch = "\n".join(code_lines("launch.sh"))
    assert 'bash "${JOB_CMD[@]}" || CODE=$?' in launch and launch.count("job_command") == 1
    assert not re.search(r"\bsleep\b", launch)  # 세션 안에서 버티지 않는다
    assert common_values("JOBS", "JOB_SESSION_PREFIX", "EXIT_REMOTE_UNKNOWN", "PROC_DIR") == {
        "JOBS": "pilot final_p1 final_p2 evaluate", "JOB_SESSION_PREFIX": "tone_", "EXIT_REMOTE_UNKNOWN": "75",
        "PROC_DIR": "/proc"}


def test_job_scripts_print_failure_summary_after_start_log():
    for name in ("pilot.sh", "final_cv.sh", "evaluate.sh"):
        lines = code_lines(name)
        i = next(i for i, ln in enumerate(lines) if ln.startswith("start_log "))
        assert lines[i + 1] == 'failure_summary_at_exit "$RUNS_DIR"', name
    body = function_body(text("common.sh"), "print_failure_summary")
    assert 'exit "$code"' in body and "|| printf" in body  # 요약이 실패해도 원래 종료 코드로 끝낸다


def test_poll_ssh_options_are_added_only_by_use_poll_ssh():
    r = bash_common('parse_ssh_target "$1"; a="${SSH_CMD[*]}"; use_poll_ssh; printf "%s\\n" "$a" "${SSH_CMD[*]}" '
                    '"$RSYNC_RSH"', SSH_TARGET)
    assert r.returncode == 0, r.stderr
    before, after, rsh = r.stdout.splitlines()
    poll = "-o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4"
    assert before == SSH_TARGET and after == f"ssh {poll} -p 2222 root@example.test" and rsh == f"ssh {poll} -p 2222"


@pytest.mark.parametrize("since_old", [False, True])
def test_failure_summary_lists_run_identity_and_cause(tmp_path, since_old):
    body = heredoc("common.sh", "KINDS = (")
    runs = tmp_path / "runs_pilot"
    failure_tree(runs)
    since = "0"
    if since_old:  # 이번 작업 전에 생긴 기록은 세기만 한다
        for p in runs.rglob("*.json"):
            os.utime(p, (1_000_000, 1_000_000))
        since = "2000000"
    r = subprocess.run([sys.executable, "-I", "-c", body, since, str(runs), str(tmp_path / "missing")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    if since_old:
        assert "failure.json 0개 (없음)" in out and "pair_result.json 0개" in out
        assert "이번 작업 전부터 있던 기록: failure.json 1개, pair_result.json 1개, Final CV 실패 기록 1개" in out
        return
    assert "failure.json 1개" in out and "runs_pilot/pilot_p1/fold0_seed2026_B" in out
    assert "커밋 bbbbbbbbbbbb, run group pilot_p1, fold 0, seed 2026, 모델 B, 세션 1개 (마지막 failed, epoch 1)" in out
    assert "원인: where loss, epoch 2, step 7, time 2026-12-11T02:03:04Z" in out
    assert "violations " in out and "total nan" in out
    assert "pair_result.json 1개, 그 가운데 종료 코드가 0이 아닌 것 1개" in out
    assert "모드 train, 종료 코드 3 (학습 프로세스 A 0, B 3)" in out
    assert "Final CV 실패 기록 1개" in out and "종류 train, pair_result exit 3" in out


def test_print_failure_summary_keeps_exit_code(tmp_path):
    runs = tmp_path / "runs_pilot"
    run = failure_tree(runs)
    old = runs / "pilot_p1" / "fold0_seed2026_A" / "failure.json"
    write_json_file(old, {"where": "old"}, mtime=1_000_000)
    steps = tmp_path / "pilot_steps.tsv"
    steps.write_text("utc\tstep\texit_code\n2026-12-11T01:00:00Z\t단계 2 pytest\t0\n"
                     "2026-12-11T02:00:00Z\t단계 3 Pilot\t3\n", encoding="utf-8")
    script = ('SCRIPT_NAME=pilot.sh; SUMMARY_PY_CMD=("$PY"); STEPS_FILE=$STEPS; failure_summary_at_exit "$RUNS"; '
              'touch "$FAIL"; exit 3')
    r = bash_common(script, env={**os.environ, "PY": sys.executable, "STEPS": str(steps), "RUNS": str(runs),
                                 "FAIL": str(run / "failure.json")})
    assert r.returncode == 3, r.stderr
    out = r.stdout
    assert "===== 실패 요약 (pilot.sh, 종료 코드 3) =====" in out
    assert "마지막 단계 기록: 단계 3 Pilot, 종료 코드 3 (2026-12-11T02:00:00Z)" in out
    assert "fold0_seed2026_B" in out and "fold0_seed2026_A" not in out and "failure.json 1개" in out
    r = bash_common('SUMMARY_PY_CMD=(false); failure_summary_at_exit "$RUNS"; true', env={**os.environ, "RUNS": str(runs)})
    assert r.returncode == 0 and "실패 요약을 만들지 못했다" in r.stdout and "마지막 단계 기록: 없음" in r.stdout


def test_pilot_zip_is_written_under_partial_name_then_renamed(tmp_path):
    body = heredoc("pilot.sh", "partial = zip_path")
    runs = tmp_path / "runs_pilot"
    (runs / "pilot_p1" / "r").mkdir(parents=True)
    (runs / "pilot_p1" / "r" / "a.json").write_text("{}", encoding="utf-8")
    (runs / "pilot_p1" / "r" / "last.pt").write_bytes(b"pt" * 100)
    zp = tmp_path / "export" / "runs_pilot_20261211T000000Z.zip"
    zp.parent.mkdir()

    def call():
        return subprocess.run([sys.executable, "-", str(runs), str(zp)], input=body, capture_output=True, text=True)

    r = call()
    assert r.returncode == 0, r.stderr
    assert sorted(p.name for p in zp.parent.iterdir()) == [zp.name]  # 임시 이름이 남지 않는다
    with zipfile.ZipFile(zp) as zf:
        assert sorted(zf.namelist()) == ["runs_pilot/pilot_p1/r/a.json", "runs_pilot/pilot_p1/r/last.pt"]
    before = zp.read_bytes()
    r = call()
    assert r.returncode != 0 and "덮어쓰지 않는다" in r.stderr and zp.read_bytes() == before


def test_pilot_report_summary_lists_not_passed_items(tmp_path):
    """pilot.sh 단계 5 뒤의 요약은 보고서의 pass가 아닌 판정만 출력하고 종료 코드 0으로 끝난다 (멈추지 않는다)."""
    body = heredoc("pilot.sh", 'report["judged"]')
    rp = tmp_path / "pilot_report.json"
    rp.write_text(json.dumps({"judged": [
        {"id": "pair_check", "title": "대조", "status": "pass", "detail": "ok"},
        {"id": "timing_recorded", "title": "시간", "status": "fail", "detail": "VRAM 없음"}]}), encoding="utf-8")
    for code, want in (("1", "[fail] timing_recorded: 시간. VRAM 없음"), ("0", "판정 항목이 모두 pass다")):
        r = subprocess.run([sys.executable, "-", str(rp), code], input=body, capture_output=True, text=True)
        assert r.returncode == 0 and want in r.stdout, r.stdout + r.stderr
        assert "pair_check" not in r.stdout


class Instance:
    """launch.sh를 돌리는 인스턴스 대역: WS와 PROC_DIR만 바꾼 common.sh와 launch.sh, 작업 스크립트 대역을 커밋한 저장소를
    <ws>/repo_<12>에 clone한다. 가짜 tmux를 PATH 앞에 둔다."""

    def __init__(self, tmp):
        tmp = tmp.resolve()
        self.ws = tmp / "ws"
        self.proc = tmp / "proc"
        self.tmux_dir = tmp / "tmux"
        self.log = tmp / "fake.log"
        self.log.write_text("", encoding="utf-8")
        self.bin = tmp / "bin"
        write_exec(self.bin / "tmux", FAKE_TMUX)
        src = tmp / "src"
        (src / "scripts" / "remote").mkdir(parents=True)
        common = text("common.sh")
        assert common.count("\nWS=/workspace\n") == 1 and len(re.findall(r"(?m)^PROC_DIR=/proc ", common)) == 1
        common = common.replace("\nWS=/workspace\n", f"\nWS={self.ws}\n")
        common = re.sub(r"(?m)^PROC_DIR=/proc ", f"PROC_DIR={self.proc} ", common)
        (src / "scripts" / "remote" / "common.sh").write_text(common, encoding="utf-8")
        shutil.copy2(REMOTE / "launch.sh", src / "scripts" / "remote" / "launch.sh")
        for job in ("pilot", "final_cv", "evaluate"):
            write_exec(src / "scripts" / "remote" / f"{job}.sh", JOB_STUB.format(job=job))
        git(src, "init", "-q")
        git(src, "add", "-A")
        git(src, "commit", "-q", "-m", "init")
        self.commit = git(src, "rev-parse", "HEAD")
        self.repo = self.ws / f"repo_{self.commit[:12]}"
        self.ws.mkdir()
        git(tmp, "clone", "-q", str(src), str(self.repo))

    def run(self, *args, cwd=None, **extra):
        env = {k: v for k, v in os.environ.items() if k != "TMUX"}  # 이 컴퓨터의 tmux 안에서 돌려도 같게
        env.update(PATH=f"{self.bin}{os.pathsep}{os.environ['PATH']}", FAKE_TMUX_DIR=str(self.tmux_dir),
                   FAKE_LOG=str(self.log), **extra)
        return subprocess.run([BASH, str(self.repo / "scripts" / "remote" / "launch.sh"), *args], capture_output=True,
                              text=True, env=env,
                              cwd=cwd or self.repo)

    def states(self):
        d = self.ws / "logs"
        return sorted(d.glob("job_*.json")) if d.is_dir() else []

    def tmux_calls(self, sub):
        return [ln for ln in self.log.read_text(encoding="utf-8").splitlines() if ln.startswith(f"tmux {sub}")]


@pytest.fixture
def inst(tmp_path):
    i = Instance(tmp_path)
    fake_proc(i.proc, {77: ["sleep", "100"], 78: ["/usr/bin/python3", "-m", "http.server"]})
    return i


@pytest.mark.parametrize("code", [0, 3])
def test_launch_records_job_state_and_exit_code(inst, code):
    r = inst.run("pilot", STUB_EXIT=str(code))
    assert r.returncode == 0, r.stdout + r.stderr
    (state,) = inst.states()
    assert re.fullmatch(r"job_pilot_\d{8}T\d{6}Z\.json", state.name)
    st = json.loads(state.read_text(encoding="utf-8"))
    assert st["format"] == "tone_emotion_remote_job_v1" and st["job"] == "pilot" and st["status"] == "finished"
    assert st["exit_code"] == code and st["signal"] is None and st["commit"] == inst.commit
    assert st["tmux_session"] == "tone_pilot" and st["state_file"] == str(state) and st["repo"] == str(inst.repo)
    assert st["script"] == "scripts/remote/pilot.sh" and st["started_at"] and st["ended_at"]
    assert not list((inst.ws / "logs").glob(".*"))  # 임시 파일이 남지 않는다
    assert "stub pilot args [] in " + str(inst.repo) in (inst.tmux_dir / "out" / "tone_pilot.out").read_text(encoding="utf-8")
    assert f"세션이 이미 끝났다: 상태 finished, 종료 코드 {code}" in r.stdout
    (new,) = inst.tmux_calls("new-session")
    assert f"-s tone_pilot -c {inst.repo} " in new and "launch.sh __run pilot " in new


@pytest.mark.parametrize("job,cond", [("final_p1", "p1"), ("final_p2", "p2")])
def test_launch_final_jobs_pass_condition(inst, job, cond):
    """final_p1, final_p2는 같은 final_cv.sh를 조건 인자 하나로 부른다. 상태 파일의 script에 인자가 남는다."""
    r = inst.run(job)
    assert r.returncode == 0, r.stdout + r.stderr
    (state,) = inst.states()
    st = json.loads(state.read_text(encoding="utf-8"))
    assert st["job"] == job and st["script"] == f"scripts/remote/final_cv.sh {cond}" and st["exit_code"] == 0
    assert st["tmux_session"] == f"tone_{job}" and re.fullmatch(rf"job_{job}_\d{{8}}T\d{{6}}Z\.json", state.name)
    out = (inst.tmux_dir / "out" / f"tone_{job}.out").read_text(encoding="utf-8")
    assert f"stub final_cv args [{cond}] in " in out


def test_launch_refuses_existing_session_and_never_overwrites_state(inst):
    r = inst.run("final_p1", FAKE_TMUX_KEEP="1")
    assert r.returncode == 0 and "돌고 있다. 다시 붙기: tmux attach -t tone_final_p1" in r.stdout
    (first,) = inst.states()
    before = first.read_bytes()
    for job in ("final_p1", "final_p2", "pilot", "evaluate"):  # 작업 세션이 하나라도 있으면 어느 작업도 시작하지 않는다
        r = inst.run(job)
        assert r.returncode != 0 and "tmux 세션 tone_final_p1가 이미 있다" in r.stderr
    assert inst.states() == [first] and first.read_bytes() == before
    assert len(inst.tmux_calls("new-session")) == 1


@pytest.mark.parametrize("argv", [TRAIN_ARGV, ["python", "scripts/run_pair.py", "--fold", "0"],
                                  ["/ws/.venv/bin/python", "/ws/repo_x/scripts/run_final_cv.py"],
                                  ["python", "-m", "src.evaluate", "predict"],
                                  ["bash", "scripts/remote/pilot.sh"]])
def test_launch_refuses_while_job_process_runs(inst, argv):
    fake_proc(inst.proc, {4242: argv})
    r = inst.run("evaluate")
    assert r.returncode != 0 and "프로세스가 돌고 있다" in r.stderr and "4242 " in r.stderr
    assert inst.states() == [] and inst.tmux_calls("new-session") == []


def test_launch_refuses_without_proc_bad_job_or_wrong_folder(inst):
    shutil.rmtree(inst.proc)
    r = inst.run("pilot")
    assert r.returncode != 0 and "확인할 수 없다" in r.stderr
    fake_proc(inst.proc, {})
    for args in ((), ("train",), ("final_cv",), ("pilot", "extra")):
        r = inst.run(*args)
        assert r.returncode != 0 and ("사용법" in r.stderr or "모른다" in r.stderr), args
    r = inst.run("pilot", cwd=inst.repo / "scripts")
    assert r.returncode != 0 and "저장소 루트에서 실행한다" in r.stderr
    assert inst.states() == [] and inst.tmux_calls("new-session") == []


def test_launch_marks_launch_failed_when_tmux_fails(inst):
    r = inst.run("pilot", FAKE_TMUX_FAIL="1")
    assert r.returncode != 0 and "띄우지 못했다" in r.stderr
    (state,) = inst.states()
    st = json.loads(state.read_text(encoding="utf-8"))
    assert st["status"] == "launch_failed" and st["exit_code"] is None and st["ended_at"]


def test_launch_repeated_keeps_old_states_and_warns_on_stale_running(inst):
    stale = job_state_file(inst.ws / "logs", "pilot", "20261201T000000Z", "running")
    stale_bytes = stale.read_bytes()
    r1 = inst.run("pilot")
    assert r1.returncode == 0 and "running인데 세션이 없다" in r1.stderr
    r2 = inst.run("pilot", STUB_EXIT="1")
    assert r2.returncode == 0, r2.stderr
    states = inst.states()
    assert len(states) == 3 and states[0] == stale and stale.read_bytes() == stale_bytes
    codes = [json.loads(p.read_text(encoding="utf-8"))["exit_code"] for p in states[1:]]
    assert codes == [0, 1]


def test_launch_runner_refuses_outside_tmux_or_wrong_state(inst):
    state = job_state_file(inst.ws / "logs", "pilot", "20261201T000000Z", "finished", 0)
    before = state.read_bytes()
    r = inst.run("__run", "pilot", str(state))
    assert r.returncode != 0 and "tmux 안에서" in r.stderr
    r = inst.run("__run", "pilot", str(state), TMUX="fake")
    assert r.returncode != 0 and "running 기록이 아니다" in r.stderr
    assert state.read_bytes() == before and "stub" not in r.stdout


def status_remote(remote):
    """status.sh가 읽을 가짜 인스턴스 상태."""
    ws = remote.ws
    write_exec(remote.bin / "tmux", FAKE_TMUX)
    write_exec(remote.bin / "nvidia-smi", FAKE_NVIDIA_SMI)
    write_exec(ws / "tools" / "uv-0.13.13" / "uv", FAKE_UV)
    (remote.tmp / "tmux" / "sessions").mkdir(parents=True)
    (remote.tmp / "tmux" / "sessions" / "tone_pilot").write_text("", encoding="utf-8")
    logs = ws / "logs"
    job_state_file(logs, "pilot", "20261211T010000Z", "finished", 1)
    job_state_file(logs, "final_p1", "20261211T020000Z", "running")
    (logs / "pilot_20261211T010000Z_steps.tsv").write_text(
        "utc\tstep\texit_code\n2026-12-11T01:10:00Z\t단계 2 pytest\t0\n2026-12-11T02:00:00Z\t단계 3 Pilot\t3\n",
        encoding="utf-8")
    (logs / "pilot_20261211T010000Z.log").write_text("a\nb\n[pilot.sh] 멈춤: 단계 3\n", encoding="utf-8")
    failure_tree(ws / "runs_pilot")
    write_json_file(ws / "runs" / "final_p1" / "final_cv_status.json", {
        "updated_at": "2026-12-11T03:00:00Z", "all_complete": False, "counts": {"complete": 2, "failed": 0},
        "invocation": {"exit_code": 3, "dry_run": False, "stop": {"reason": "pair_failed", "pair": [0, 2026]}},
        "environment": {"check": {"ok": True, "problems": []}}})
    (ws / "export").mkdir()
    (ws / "export" / "runs_pilot_20261211T030000Z.zip").write_bytes(b"zip" * 10)
    (ws / "export" / ".final_cv_final_p1_x.zip.20261211T030000Z.9.partial").write_bytes(b"part")
    proc = fake_proc(remote.tmp / "proc", {4242: TRAIN_ARGV, 77: ["sleep", "100"]})
    return dict(FAKE_TMUX_DIR=str(remote.tmp / "tmux"), FAKE_PROC=str(proc), FAKE_PY=sys.executable,
                TONE_FAKE_API_KEY=SECRET_VALUE)


def test_status_shows_jobs_processes_gpu_steps_and_failures(remote):
    env = status_remote(remote)
    before = remote.files()
    r = remote.run("status.sh", SSH_TARGET, **env)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "__tone_remote_end__" not in out and SECRET_VALUE not in out + r.stderr
    assert f"JSON을 읽는 Python: {sys.executable}" in out
    assert "tone_pilot: 1 windows" in out
    assert re.search(r"pilot: finished, 종료 코드 1, .*커밋 cccccccccccc, tmux tone_pilot 있음", out)
    assert re.search(r"final_p1: running, 종료 코드 없음, .*tmux tone_final_p1 없음", out)
    assert "경고: 상태는 running인데 tmux 세션 tone_final_p1가 없다" in out
    assert "final_p2: 상태 파일 없음" in out and "evaluate: 상태 파일 없음" in out
    assert "4242 /workspace/repo_x/.venv/bin/python -m src.train --fold 0 --seed 2026 --model B" in out
    assert "sleep 100" not in out
    assert "0, NVIDIA GeForce RTX 3090, 97 %, 21000 MiB, 24576 MiB" in out
    assert "compute: GPU 1, pid 4243, python, 20000 MiB" in out
    assert "pilot: pilot_20261211T010000Z_steps.tsv, 기록된 단계 2개, 마지막 단계 3 Pilot, 종료 코드 3" in out
    assert "[pilot.sh] 멈춤: 단계 3" in out and "setup: 단계 기록 없음" in out
    assert "커밋 bbbbbbbbbbbb, run group pilot_p1, fold 0, seed 2026, 모델 B" in out
    assert "원인: where loss, epoch 2, step 7" in out and "total nan" in out
    assert "모드 train, 종료 코드 3 (학습 프로세스 A 0, B 3)" in out
    assert "쌍별 상태 {'complete': 2}, all_complete False" in out and "종료 코드 3" in out
    assert "멈춘 이유: pair_failed" in out and "본 실행 p1 (run group final_p1)" in out
    assert "본 실행 p2 (run group final_p2)" in out
    for c in ("p1", "p2"):  # 가짜 ssh가 /workspace를 임시 폴더로 바꾼다
        assert re.search(rf"게이트 파일 \S*/logs/final_{c}_gate\.json: 없음", out), c
    assert "runs_pilot_20261211T030000Z.zip  30 bytes" in out and "쓰는 중인 임시 파일(.partial) 1개" in out
    assert "MELD 캐시 폴더" in out and "없음 (P1과 P2 게이트 전에는 없어야 한다)" in out
    assert "원격 상태를 끝까지 읽었다" in out
    assert remote.files() == before  # 읽기만 한다
    (call,) = remote.calls("ssh")
    assert call.startswith("ssh root@example.test | bash -s -- ")


def test_status_ssh_failure_is_reported_as_unknown(remote):
    env = status_remote(remote)
    fail = remote.tmp / "ssh_fail"
    fail.write_text("1", encoding="utf-8")
    r = remote.run("status.sh", SSH_TARGET, FAKE_SSH_FAIL=str(fail), **env)
    assert r.returncode == 75
    assert "원격 상태 미확인: ssh가 종료 코드 255로 끝났다" in r.stderr and "원격 작업이 죽었다는 뜻이 아니다" in r.stderr
    assert "finished" not in r.stdout and remote.calls("ssh") == []
    r = remote.run("status.sh", SSH_TARGET, **env)  # 다음 번에는 읽는다
    assert r.returncode == 0, r.stderr


def test_status_without_uv_python_still_reports(remote):
    env = status_remote(remote)
    (remote.ws / "tools" / "uv-0.13.13" / "uv").write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
    r = remote.run("status.sh", SSH_TARGET, **env)
    assert r.returncode == 0, r.stderr
    assert "커밋 bbbbbbbbbbbb, run group pilot_p1" in r.stdout  # 이 컴퓨터의 python3로 읽는다 (인스턴스에는 없다)


def export_zips(remote, names):
    d = remote.ws / "export"
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        (d / n).write_bytes(f"zip {n}\n".encode() * 50)
    return d


def ledger_lines(dest):
    p = dest / "pulled_exports.sha256"
    return p.read_text(encoding="utf-8").splitlines() if p.exists() else []


@needs_rsync
def test_pull_exports_fetches_finished_zips_and_is_idempotent(remote):
    d = export_zips(remote, ["runs_pilot_20261211T030000Z.zip", "final_cv_final_p1_fold0_seed2026_complete.zip"])
    (d / ".final_cv_final_p1_fold1_seed2026_complete.zip.20261211T040000Z.7.partial").write_bytes(b"half")
    (d / "notes.txt").write_bytes(b"x")
    (d / "bad name.zip").write_bytes(b"x")
    dest = remote.tmp / "pulled"
    r = remote.run("pull_exports.sh", SSH_TARGET, str(dest))
    assert r.returncode == 0, r.stdout + r.stderr
    got = remote.files(dest)
    assert sorted(got) == ["final_cv_final_p1_fold0_seed2026_complete.zip", "pulled_exports.sha256",
                           "runs_pilot_20261211T030000Z.zip"]
    for n in ("runs_pilot_20261211T030000Z.zip", "final_cv_final_p1_fold0_seed2026_complete.zip"):
        assert got[n] == (d / n).read_bytes()
    assert sorted(ledger_lines(dest)) == sorted(f"{sha(got[n])}  {n}" for n in got if n.endswith(".zip"))
    assert len(remote.calls("rsync")) == 2 and "새로 가져옴 2개" in r.stdout
    r = remote.run("pull_exports.sh", SSH_TARGET, str(dest))  # 다시 돌려도 같다
    assert r.returncode == 0 and "새로 가져옴 0개, 이미 같은 파일 2개" in r.stdout and len(remote.calls("rsync")) == 2
    assert remote.files(dest) == got
    export_zips(remote, ["final_cv_final_p1_fold1_seed2026_complete.zip"])  # 새 zip만 가져온다
    r = remote.run("pull_exports.sh", SSH_TARGET, str(dest))
    assert r.returncode == 0 and "새로 가져옴 1개, 이미 같은 파일 2개" in r.stdout and len(remote.calls("rsync")) == 3
    assert len(ledger_lines(dest)) == 3
    subprocess.run(["shasum", "-a", "256", "-c", "pulled_exports.sha256"], cwd=dest, capture_output=True, check=True)
    assert (d / "notes.txt").exists() and len(list(d.iterdir())) == 6  # 인스턴스의 파일은 그대로다


@needs_rsync
def test_pull_exports_refuses_different_local_file(remote):
    export_zips(remote, ["runs_pilot_20261211T030000Z.zip"])
    dest = remote.tmp / "pulled"
    dest.mkdir()
    (dest / "runs_pilot_20261211T030000Z.zip").write_bytes(b"other")
    r = remote.run("pull_exports.sh", SSH_TARGET, str(dest))
    assert r.returncode == 1 and "덮어쓰지 않았다" in r.stderr
    assert (dest / "runs_pilot_20261211T030000Z.zip").read_bytes() == b"other" and ledger_lines(dest) == []
    assert remote.calls("rsync") == []


@needs_rsync
def test_pull_exports_ssh_failure_and_dest_checks(remote):
    export_zips(remote, ["runs_pilot_20261211T030000Z.zip"])
    fail = remote.tmp / "ssh_fail"
    fail.write_text("1", encoding="utf-8")
    dest = remote.tmp / "pulled"
    r = remote.run("pull_exports.sh", SSH_TARGET, str(dest), FAKE_SSH_FAIL=str(fail))
    assert r.returncode == 75 and "원격 상태 미확인" in r.stderr and remote.calls("rsync") == []
    r = remote.run("pull_exports.sh", SSH_TARGET, str(remote.repo / "pulled"))
    assert r.returncode == 1 and ".gitignore" in r.stderr and not (remote.repo / "pulled").exists()
    for bad in (["--watch", "0"], ["--watch", "x"], ["--watch"], ["--every", "5"]):
        r = remote.run("pull_exports.sh", SSH_TARGET, str(dest), *bad)
        assert r.returncode == 1, bad
    assert remote.calls("ssh") == []


@needs_rsync
@pytest.mark.parametrize("end", ["gate", "job_finished", "p2_gate"])
def test_pull_exports_watch_retries_ssh_and_stops_after_end(remote, end):
    export_zips(remote, ["final_cv_final_p1_fold0_seed2026_complete.zip"])
    logs = remote.ws / "logs"
    if end == "gate":
        write_json_file(logs / "final_p1_gate.json", json.loads(gate()))
    elif end == "p2_gate":
        write_json_file(logs / "final_p2_gate.json", json.loads(gate(condition="p2")))
    else:
        job_state_file(logs, "final_p1", "20261211T010000Z", "finished", 0)
    job_state_file(logs, "pilot", "20261211T000000Z", "running")  # 다른 작업은 보지 않는다
    fail = remote.tmp / "ssh_fail"
    fail.write_text("2", encoding="utf-8")
    dest = remote.tmp / "pulled"
    r = remote.run("pull_exports.sh", SSH_TARGET, str(dest), "--watch", "1", FAKE_SSH_FAIL=str(fail))
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stderr.count("원격 상태 미확인") == 2 and r.stderr.count("1초 뒤에 다시 시도한다") == 2
    assert "한 번 더 가져온다" in r.stdout and "마지막으로 한 번 더 가져왔다" in r.stdout
    assert len(remote.calls("ssh")) == 2 and len(remote.calls("rsync")) == 1
    assert len(ledger_lines(dest)) == 1


@needs_rsync
@pytest.mark.parametrize("p1_done", [False, True])
def test_pull_exports_watch_keeps_going_while_final_job_runs(remote, p1_done):
    """본 실행 작업(final_p1, final_p2)이 하나라도 running이면 P1 게이트가 있어도 계속 가져온다."""
    export_zips(remote, ["final_cv_final_p1_fold0_seed2026_complete.zip"])
    logs = remote.ws / "logs"
    if p1_done:
        job_state_file(logs, "final_p1", "20261211T010000Z", "finished", 0)
        write_json_file(logs / "final_p1_gate.json", json.loads(gate()))
    job_state_file(logs, "final_p2" if p1_done else "final_p1", "20261211T020000Z", "running")
    dest = remote.tmp / "pulled"
    with pytest.raises(subprocess.TimeoutExpired):
        subprocess.run([BASH, str(remote.repo / "scripts" / "remote" / "pull_exports.sh"), SSH_TARGET, str(dest),
                        "--watch", "1"], capture_output=True, text=True, env=remote.env(), cwd=remote.tmp, timeout=3)
    assert len(remote.calls("ssh")) >= 2 and len(remote.calls("rsync")) == 1
