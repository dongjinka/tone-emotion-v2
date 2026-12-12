"""설정 파일 읽기와 경로, 해시, 산출물 쓰기 도우미.

값은 configs/(입력 조건 P1은 v2_p1.yaml, P2는 v2_p2.yaml)에 두고 코드에는 흩어 두지 않는다. 이 모듈은 값을 읽고 서로
맞는지만 확인한다. 기본 설정은 주 조건 P1의 configs/v2_p1.yaml이다.
"""
import hashlib
import json
import os
import platform
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/v2_p1.yaml"


def load_config(path=DEFAULT_CONFIG):
    """yaml을 dict로 읽고 파생 값이 맞는지 확인한다."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    validate(cfg)
    return cfg


def validate(cfg):
    """설정 값 사이의 관계. 어기면 ValueError."""
    a, f, m, lab = cfg["audio"], cfg["features"], cfg["model"], cfg["labels"]
    checks = [
        ("max_samples = max_seconds * sample_rate",
         a["max_samples"] == round(a["max_seconds"] * a["sample_rate"])),
        ("n_frames = max_samples // hop_length + 1", f["n_frames"] == a["max_samples"] // f["hop_length"] + 1),
        ("win_length <= n_fft", f["win_length"] <= f["n_fft"]),
        ("f_max <= sample_rate / 2", f["f_max"] <= a["sample_rate"] / 2),
        ("labels.num_classes = model.num_classes = len(codes)",
         lab["num_classes"] == m["num_classes"] == len(lab["codes"]) == len(lab["class_names"])),
        ("지원하는 정의 (hann_periodic, center, reflect, htk, norm 없음, onesided, normalized 아님)",
         (f["window"], f["center"], f["pad_mode"], f["mel_scale"], f["mel_norm"], f["onesided"], f["normalized"])
         == ("hann_periodic", True, "reflect", "htk", None, True, False)),
        ("실제 프레임 규칙 (STFT 출력 프레임 전부)", f["real_frame_rule"] == "stft_output"),
        ("dtype float32", f["dtype"] == "float32"),
        ("정규화는 전역 scalar, ddof 0", cfg["normalization"]["per_mel_bin"] is False
         and cfg["normalization"]["ddof"] == 0),
    ]
    bad = [name for name, ok in checks if not ok]
    if bad:
        raise ValueError(f"설정 값이 서로 맞지 않는다: {bad}")
    if (cfg.get("input") or {}).get("kind", "logmel") == "ast_fbank":  # E3-T (design.md 14.4절)
        from src.input_ast import ast_settings
        ast_settings(cfg)


def data_root(cfg):
    """원본 데이터 루트. 환경변수(기본 DATA_ROOT)가 있으면 그 값, 없으면 저장소 기준 ../data."""
    env = os.environ.get(cfg["data"]["root_env"])
    return Path(env).resolve() if env else (REPO / cfg["data"]["root_default"]).resolve()


def cache_dir(cfg):
    """log-mel 캐시 위치. 환경변수(기본 LOGMEL_CACHE_DIR)가 있으면 그 값, 없으면 저장소 기준 cache.dir."""
    env = os.environ.get(cfg["cache"]["dir_env"])
    return Path(env).resolve() if env else (REPO / cfg["cache"]["dir"]).resolve()


def repo_path(rel):
    """저장소 기준 상대 경로를 절대 경로로."""
    return REPO / rel


def canonical_json(obj):
    """해시용 JSON 바이트. 키 정렬, 공백 없음."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def json_bytes(obj):
    """산출물용 JSON 바이트 (들여쓰기 1, 끝 줄바꿈). 같은 객체면 같은 바이트다."""
    return (json.dumps(obj, ensure_ascii=False, indent=1) + "\n").encode("utf-8")


def write_or_check(files):
    """산출물 쓰기. files: {경로: 바이트}. 돌려주는 값은 {경로: 새로 썼으면 True, 같은 내용이 이미 있으면 False}.

    내용이 다른 파일이 하나라도 이미 있으면 아무것도 쓰지 않고 FileExistsError를 낸다 (덮어쓰지 않는다).
    """
    files = {Path(p): b for p, b in files.items()}
    differ = [str(p) for p, b in files.items() if p.exists() and p.read_bytes() != b]
    if differ:
        raise FileExistsError(f"이미 있고 내용이 다른 파일이 있어 아무것도 쓰지 않았다: {differ}")
    done = {}
    for p, b in files.items():
        done[p] = not p.exists()
        if done[p]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
    return done


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            b = fp.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def feature_config(cfg):
    """캐시 내용을 정하는 설정(audio, features). 경로는 넣지 않는다. input.kind가 ast_fbank(E3-T)면 audio와 ast_fbank."""
    if (cfg.get("input") or {}).get("kind", "logmel") == "ast_fbank":
        return {"audio": dict(cfg["audio"]), "ast_fbank": dict(cfg["ast_fbank"])}
    return {"audio": dict(cfg["audio"]), "features": dict(cfg["features"])}


def feature_config_hash(cfg):
    return sha256_bytes(canonical_json(feature_config(cfg)))


def input_kind(cfg):
    """모델 입력 종류 (input.kind). 키가 없으면 logmel (v2 설정). waveform은 E3-W (docs/design.md 14.3절)."""
    return (cfg.get("input") or {}).get("kind", "logmel")


def package_versions():
    import numpy
    import torch
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": numpy.__version__}


def set_cpu_threads(n=1):
    """torch 스레드 수. interop 스레드는 한 번만 정할 수 있어 이미 정했으면 넘어간다."""
    import torch
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
