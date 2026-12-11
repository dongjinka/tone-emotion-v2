"""L. MELD test 평가 목록과 캐시 생성 (scripts/build_meld_list.py, scripts/build_meld_cache.py).

합성 MELD(라벨 8행, WAV 8개)로 규칙(라벨 매핑, surprise 제외, 결함 제외, 숫자 순 정렬, 길이 보고)과 덮어쓰지 않기를 본다.
원본 MELD test가 있으면 고정 기대값(2,294개와 클래스별 개수, 잘리는 발화 수)을 검증 모드로 대조한다 (파일을 쓰지 않는다).
"""
import csv
import hashlib
import importlib.util
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from src.audio_features import LogMelCache
from src.config import REPO, data_root, feature_config_hash, repo_path, sha256_file
from src.meld import load_meld_list


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"meld_script_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BL = load_script("build_meld_list")
BC = load_script("build_meld_cache")

# (dialogue, utterance, emotion, speaker, 초)
ROWS = [(0, 0, "neutral", "Joey", 1.0), (0, 1, "joy", "Ross", 5.0), (1, 0, "surprise", "Joey", 1.0),
        (1, 1, "anger", "Ross", 1.0), (2, 0, "sadness", "Joey", 2.0), (10, 0, "fear", "Monica", 1.5),
        (2, 1, "disgust", "Ross", 0.7), (3, 0, "neutral", "Joey", 0.3)]
EXCLUDED = "dia1_utt1.wav"  # 결함 목록에 넣는다 (anger)


def write_wav(path, n, seed):
    x = np.random.default_rng(seed).integers(-3000, 3000, n).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(x.tobytes())


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "MELD/labels").mkdir(parents=True)
    (root / "MELD/test_audio").mkdir(parents=True)
    with open(root / "MELD/labels/test_sent_emo.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(["Sr No.", "Utterance", "Speaker", "Emotion", "Sentiment", "Dialogue_ID", "Utterance_ID", "Season",
                    "Episode", "StartTime", "EndTime"])
        for i, (d, u, e, s, _) in enumerate(ROWS):
            w.writerow([i + 1, "text, with comma", s, e, "neutral", d, u, 1, 1, "0", "0"])
    sha = {}
    for i, (d, u, _, _, sec) in enumerate(ROWS):
        name = f"dia{d}_utt{u}.wav"
        write_wav(root / "MELD/test_audio" / name, int(sec * 16000), i)
        sha[name] = hashlib.sha256((root / "MELD/test_audio" / name).read_bytes()).hexdigest()
    sha_list = tmp_path / "meld_test_sha256.txt"
    sha_list.write_text("".join(f"{h}  {n}\n" for n, h in sha.items()), encoding="utf-8")
    excl = tmp_path / "exclusions_meld_test.csv"
    excl.write_text(f"file,emotion,rule,sha256,duplicate_group\n{EXCLUDED},anger,silence,{sha[EXCLUDED]},\n",
                    encoding="utf-8")
    monkeypatch.setattr(BL, "N_LABEL_ROWS", 8)
    monkeypatch.setattr(BL, "N_EXCLUDED_LABEL", 1)
    monkeypatch.setattr(BL, "N_FINAL", 6)
    monkeypatch.setattr(BL, "FINAL_CLASS_COUNTS", {"anger": 0, "disgust": 1, "fear": 1, "happiness": 1, "neutral": 2,
                                                   "sadness": 1})
    out = tmp_path / "out"
    kw = dict(root=root, out_root=out, sha_list=sha_list, exclusions=excl)
    return {"root": root, "out": out, "sha_list": sha_list, "excl": excl, "kw": kw, "sha": sha}


def test_list_rules_and_no_overwrite(fake, cfg):
    kw, out = fake["kw"], fake["out"]
    lp, mp = out / cfg["evaluation"]["meld_list"], out / cfg["evaluation"]["meld_meta"]
    assert BL.main([], **kw) == 1 and not out.exists()  # 검증 모드는 쓰지 않는다
    assert BL.main(["--write"], **kw) == 0
    with open(lp, newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert [r["clip_id"] for r in rows] == ["dia0_utt0", "dia0_utt1", "dia2_utt0", "dia2_utt1", "dia3_utt0",
                                             "dia10_utt0"]
    names = cfg["labels"]["class_names"]
    assert [names[int(r["label_id"])] for r in rows] == ["neutral", "happiness", "sadness", "disgust", "neutral", "fear"]
    assert [r["meld_speaker"] for r in rows] == ["Joey", "Ross", "Joey", "Ross", "Joey", "Monica"]
    assert rows[1]["n_samples"] == "80000"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    assert meta["counts"]["final"] == 6 and meta["counts"]["excluded_label_space"] == 1
    assert meta["counts"]["excluded_defects_in_label_space"] == 1
    assert meta["length"]["n_truncated"] == 1 and meta["length"]["n_truncated_by_class"]["happiness"] == 1
    assert meta["length"]["n_shorter_than_0_5s"] == 1
    assert meta["outputs_sha256"][lp.name] == sha256_file(lp)
    assert load_meld_list(cfg, lp, mp).clip_ids[0] == "dia0_utt0"
    assert BL.main([], **kw) == 0  # 다시 계산한 내용과 같다
    assert BL.main(["--write"], **kw) == 0  # 같은 내용이면 쓰지 않고 통과
    lp.write_bytes(lp.read_bytes() + b"x\n")
    changed = lp.read_bytes()
    assert BL.main(["--write"], **kw) == 1 and lp.read_bytes() == changed  # 덮어쓰지 않는다
    assert BL.main([], **kw) == 1


def test_list_stops_on_bad_input(fake, tmp_path):
    kw = dict(fake["kw"])
    bad = tmp_path / "bad_sha.txt"
    bad.write_text(fake["sha_list"].read_text(encoding="utf-8").replace(fake["sha"]["dia2_utt0.wav"], "0" * 64),
                   encoding="utf-8")
    kw["sha_list"] = bad
    assert BL.main(["--write"], **kw) == 1 and not fake["out"].exists()
    lab = fake["root"] / "MELD/labels/test_sent_emo.csv"
    lab.write_text(lab.read_text(encoding="utf-8").replace(",sadness,", ",contempt,"), encoding="utf-8")
    assert BL.main(["--write"], **fake["kw"]) == 1 and not fake["out"].exists()


def test_cache_from_list(fake, cfg, tmp_path):
    kw, out = fake["kw"], fake["out"]
    assert BL.main(["--write"], **kw) == 0
    lp, mp = out / cfg["evaluation"]["meld_list"], out / cfg["evaluation"]["meld_meta"]
    cdir = tmp_path / "meld_cache"
    args = dict(root=fake["root"], sha_list=fake["sha_list"], list_path=lp, meta_path=mp)
    assert BC.main(["--out", str(cdir)], **args) == 0
    cache = LogMelCache(cdir, cfg, sha256_file(lp))
    assert len(cache) == 6 and cache.meta["n_truncated"] == 1 and cache.meta["manifest_kind"] == "meld_test_eval_list"
    assert cache.feature_config_sha256 == feature_config_hash(cfg)
    assert cache.get("dia0_utt1").shape == (cfg["features"]["n_mels"], cfg["features"]["n_frames"])
    before = (cdir / "logmel.npy").read_bytes()
    assert BC.main(["--out", str(cdir)], **args) == 1 and (cdir / "logmel.npy").read_bytes() == before


def test_real_meld_list_matches_documented_counts(cfg):
    """원본 MELD test로 다시 계산한 평가 목록이 문서의 개수와 같다 (검증만. 파일을 쓰지 않는다)."""
    root = data_root(cfg)
    if not (root / BL.LABEL_CSV).is_file():
        pytest.skip(f"MELD test 원본이 없다 ({root})")
    list_bytes, meta = BL.build(cfg, root, repo_path(BL.SHA_LIST), repo_path(BL.EXCLUSIONS))
    assert meta["counts"]["final"] == 2294
    assert meta["counts"]["final_by_class"] == {"anger": 338, "disgust": 67, "fear": 50, "happiness": 393,
                                                "neutral": 1242, "sadness": 204}
    assert meta["length"]["n_truncated"] == 497 and meta["length"]["n_shorter_than_0_5s"] == 71
    assert meta["length"]["seconds_min"] == 0.128
    assert list_bytes.count(b"\n") == 2295
