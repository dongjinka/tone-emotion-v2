"""N. RAVDESS zero-shot 평가 (scripts/build_ravdess_list.py, build_ravdess_cache.py, eval_ravdess.py, design.md 13.2절 E2).

목록과 캐시: 합성 RAVDESS(배우 2명 x 60개, 48 kHz WAV, 2채널 하나, 4.5초를 넘는 파일 하나)로 이름 해석, 6감정 대응, calm과
  surprised 제외 개수, strong 부분집합, 순서, 검증 모드와 --write의 덮어쓰지 않기, 잘못된 입력에서 멈추기, 캐시가 손으로 다시
  계산한 전처리(resample_poly, int16 반올림, 앞 4.5초, LogMel)와 같은지 본다.
평가: test_speaker_probe.py의 합성 world(화자 9명, fold 3개, seed 2개, Tiny 모델을 src/train.py로 2 epoch 학습한 실행 12개와
  verify, predictions_meta.json)에 합성 RAVDESS 목록(배우 3명 x 12개)과 캐시를 더해 scripts/eval_ravdess.py를 돌린다.
  보는 것: 예측이 fold train 통계로 정규화한 입력의 Tiny 출력과 같다, 모델별 지표가 scikit-learn과 같다, seed 평균과 B - A,
  배우 bootstrap(손으로 다시 계산한 값, 같은 입력이면 같은 값), 바이트 단위 재현, 덮어쓰지 않기, --out 없으면 쓰지 않기,
  smoke, 관문 실패(실행 없음, best.pt 없음, 덜 끝남, test 평가 전, best.pt가 예측 뒤 바뀜, 설정 다름), last.pt가 없어도 돈다,
  학습 커밋과 다른 추론 함수에서 멈추고 다른 함수의 변경은 막지 않는다, MELD와 CREMA-D 예측을 읽지 않는다.
원본 RAVDESS와 실제 캐시가 있으면 고정 개수(1,056개, strong 576개, 잘리는 clip 26개)를 대조한다 (파일을 쓰지 않는다).
"""
import ast
import copy
import csv
import hashlib
import importlib.util
import json
import math
import shutil
import tokenize
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.signal import resample_poly
from sklearn.metrics import f1_score

import src.evaluate as E
import src.meld
import src.train as T
import test_speaker_probe as TSP
from src.audio_features import (DATA_FILE, CacheMismatchError, CacheWriter, LogMel, LogMelCache, crop,
                                n_stft_frames)
from src.config import REPO, data_root, feature_config, feature_config_hash, sha256_bytes, sha256_file
from src.dataset import make_input
from src.eval_stats import bootstrap_indices
from test_train import fstring_311_problems

SPEC = importlib.util.spec_from_file_location("eval_ravdess", REPO / "scripts" / "eval_ravdess.py")
ER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ER)
BL, BC = ER.BL, ER.BC  # eval_ravdess가 import한 모듈 그대로 (상수를 바꾸면 세 스크립트에 함께 적용된다)

GROUP, SEEDS, COMMIT = TSP.GROUP, TSP.SEEDS, TSP.COMMIT
OUT_NAME = "rav.json"
OUT_FILES = ("rav.json", "rav_predictions.csv", "rav_by_model.csv", "rav_summary.csv")
CLASS_TO_EMOTION = {v: k for k, v in BL.LABEL_MAP.items()}
CODE_OF = {v: k for k, v in BL.EMOTIONS.items()}


@pytest.fixture(autouse=True)
def _current_commit(monkeypatch):
    TSP.fake_commit(monkeypatch)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def listing(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*"))


# ---------- 목록과 캐시 (합성 RAVDESS) ----------
def write_wav48(path, x):
    """x: int16 [n] 또는 [n, 2]."""
    x = np.asarray(x, dtype="<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1 if x.ndim == 1 else x.shape[1])
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(x.tobytes())


LONG = "03-01-05-02-01-01-01"    # angry strong, 4.6초 (16 kHz로 73,600개라 잘린다)
STEREO = "03-01-03-01-02-02-02"  # happy, 두 채널이 같은 2채널


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path / "data"
    rng = np.random.default_rng(0)
    signals = {}
    for a in ("01", "02"):
        d = root / "RAVDESS" / f"Actor_{a}"
        d.mkdir(parents=True)
        for k, (e, i, s, r) in enumerate(sorted(BL.expected_combos())):
            cid = f"03-01-{e}-{i}-{s}-{r}-{a}"
            n = 220800 if cid == LONG else 4800 + 480 * k
            x = rng.integers(-8000, 8000, n).astype("<i2")
            signals[cid] = x
            write_wav48(d / f"{cid}.wav", np.stack([x, x], 1) if cid == STEREO else x)
    for name, v in (("N_ACTORS", 2), ("N_FILES", 120), ("N_EXCLUDED_LABEL", 32), ("N_FINAL", 88), ("N_STRONG", 48),
                    ("FINAL_CLASS_COUNTS", {"anger": 16, "disgust": 16, "fear": 16, "happiness": 16, "neutral": 8,
                                            "sadness": 16})):
        monkeypatch.setattr(BL, name, v)
    out = tmp_path / "out"
    return {"root": root, "out": out, "signals": signals, "list": out / BL.LIST_PATH, "meta": out / BL.META_PATH}


def test_parse_name_and_label_map(cfg):
    assert BL.parse_name("03-01-05-02-01-02-14.wav") == {"modality": "03", "vocal": "01", "emotion_code": "05",
                                                         "intensity": "02", "statement": "01", "repetition": "02",
                                                         "actor": "14"}
    for bad in ("03-01-05-02-01-02-14.WAV", "02-01-05-02-01-02-14.wav", "03-02-05-02-01-02-14.wav",
                "03-01-09-01-01-01-01.wav", "03-01-01-02-01-01-01.wav", "03-01-05-03-01-01-01.wav", "x.wav"):
        with pytest.raises(BL.BuildError):
            BL.parse_name(bad)
    m = BL.check_label_map(cfg)
    names = cfg["labels"]["class_names"]
    assert m == {"angry": names.index("anger"), "disgust": names.index("disgust"), "fearful": names.index("fear"),
                 "happy": names.index("happiness"), "neutral": names.index("neutral"), "sad": names.index("sadness")}
    assert set(BL.EXCLUDED_EMOTIONS) == {"calm", "surprised"} and len(BL.expected_combos()) == 60
    assert BL.is_strong("angry", "02") and BL.is_strong("neutral", "01") and not BL.is_strong("sad", "01")
    assert [BL.target_length(n, cfg) for n in (1, 3, 4, 216000, 216001)] == [1, 1, 2, 72000, 72001]


def test_list_rules_counts_and_no_overwrite(fake, cfg):
    kw = dict(root=fake["root"], out_root=fake["out"])
    assert BL.main([], **kw) == 1 and not fake["out"].exists()  # 검증 모드는 쓰지 않는다
    assert BL.main(["--write"], **kw) == 0
    rows = read_csv(fake["list"])
    meta = json.loads(fake["meta"].read_text(encoding="utf-8"))
    assert len(rows) == 88 and tuple(rows[0]) == BL.COLUMNS
    assert {r["emotion_code"] for r in rows} == {"01", "03", "04", "05", "06", "07"}  # calm(02), surprised(08) 제외
    names = cfg["labels"]["class_names"]
    for r in rows:
        assert names[int(r["label_id"])] == BL.LABEL_MAP[BL.EMOTIONS[r["emotion_code"]]] and r["ravdess_emotion"] == \
            BL.EMOTIONS[r["emotion_code"]]
        assert r["clip_id"].split("-")[2:] == [r["emotion_code"], r["intensity"], r["statement"], r["repetition"],
                                               r["actor"]]
        assert r["strong_subset"] == ("1" if r["intensity"] == "02" or r["ravdess_emotion"] == "neutral" else "0")
        assert r["wav_sha256"] == sha256_file(fake["root"] / r["wav_path"])
    assert [(r["actor"], r["clip_id"]) for r in rows] == sorted((r["actor"], r["clip_id"]) for r in rows)
    st = next(r for r in rows if r["clip_id"] == STEREO)
    assert st["channels"] == "2" and st["n_samples"] == str(len(fake["signals"][STEREO]))
    c = meta["counts"]
    assert (c["files"], c["excluded_label_space"], c["final"], c["strong"], c["actors"]) == (120, 32, 88, 48, 2)
    assert c["files_by_emotion_code"] == {k: (8 if k == "01" else 16) for k in BL.EMOTIONS}
    assert c["stereo_files"] == [STEREO] and c["stereo_in_final"] == [STEREO]
    assert meta["length"]["n_truncated"] == 1 and meta["length"]["n_truncated_by_class"]["anger"] == 1
    assert meta["outputs_sha256"] == {fake["list"].name: sha256_file(fake["list"])}
    lines = "".join(f"{sha256_file(p)}  {p.relative_to(fake['root']).as_posix()}\n"
                    for p in sorted((fake["root"] / "RAVDESS").rglob("*.wav")))
    assert list(meta["inputs_sha256"].values())[0] == sha256_bytes(lines.encode("utf-8"))  # 1,440개 전체 목록의 sha256
    rl = BL.load_ravdess_list(cfg, fake["list"], fake["meta"])
    assert len(rl) == 88 and sum(rl.strong) == 48 and rl.actor[0] == "01"
    assert BL.main([], **kw) == 0  # 다시 계산한 내용과 같다
    assert BL.main(["--write"], **kw) == 0  # 같은 내용이면 쓰지 않고 통과
    fake["list"].write_bytes(fake["list"].read_bytes() + b"x\n")
    changed = fake["list"].read_bytes()
    assert BL.main(["--write"], **kw) == 1 and fake["list"].read_bytes() == changed  # 덮어쓰지 않는다
    assert BL.main([], **kw) == 1
    with pytest.raises(ValueError, match="sha256"):
        BL.load_ravdess_list(cfg, fake["list"], fake["meta"])


def _extra_file(root):
    write_wav48(root / "RAVDESS/Actor_01/03-01-01-02-01-01-01.wav", np.zeros(4800, dtype="<i2"))  # neutral strong


def _missing_file(root):
    (root / "RAVDESS/Actor_02/03-01-04-01-01-01-02.wav").unlink()


def _stereo_differs(root):
    x = np.ones((4800, 2), dtype="<i2")
    x[0, 1] = 2
    write_wav48(root / f"RAVDESS/Actor_02/{STEREO}.wav", x)


def _wrong_rate(root):
    p = root / "RAVDESS/Actor_01/03-01-06-01-01-01-01.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(np.zeros(4800, dtype="<i2").tobytes())


def _actor_mismatch(root):
    p = root / "RAVDESS/Actor_01/03-01-06-01-01-01-01.wav"
    p.rename(p.with_name("03-01-06-01-01-01-02.wav"))


def _extra_folder(root):
    (root / "RAVDESS/Actor_25").mkdir()


@pytest.mark.parametrize("edit", [_extra_file, _missing_file, _stereo_differs, _wrong_rate, _actor_mismatch,
                                  _extra_folder])
def test_list_stops_on_bad_input(fake, edit, capsys):
    edit(fake["root"])
    assert BL.main(["--write"], root=fake["root"], out_root=fake["out"]) == 1
    assert not fake["out"].exists()
    assert "아무것도 쓰지 않았다" in capsys.readouterr().err


def manual_input(x_int16, cfg):
    """손으로 쓴 전처리: 48 kHz int16 -> resample_poly(1, 3) -> 반올림, int16 -> /32768 -> 앞 4.5초 -> LogMel."""
    y = resample_poly(np.asarray(x_int16, dtype=np.float64), 1, 3)
    q = np.clip(np.rint(y), -32768, 32767).astype(np.int16).astype(np.float32) / np.float32(32768.0)
    return LogMel(cfg)(q[:cfg["audio"]["max_samples"]])


def test_cache_matches_manual_preprocessing_and_no_overwrite(fake, cfg, tmp_path):
    assert BL.main(["--write"], root=fake["root"], out_root=fake["out"]) == 0
    cdir = tmp_path / "rcache"
    args = dict(root=fake["root"], list_path=fake["list"], meta_path=fake["meta"])
    assert BC.main(["--out", str(cdir)], **args) == 0
    rl = BL.load_ravdess_list(cfg, fake["list"], fake["meta"])
    cache = LogMelCache(cdir, cfg, rl.sha256)
    assert cache.clip_ids == list(rl.clip_ids) and cache.feature_config_sha256 == feature_config_hash(cfg)
    m = cache.meta
    assert (m["n_truncated"], m["manifest_kind"], m["resample"]["up"], m["resample"]["down"]) == (1, BL.LIST_KIND, 1, 3)
    assert m["manifest_meta_sha256"] == sha256_file(fake["meta"]) and m["source_sample_rate"] == 48000
    assert m["feature_code_sha256"] == BL.code_digests(BC.FEATURE_CODE, BL.worktree_source)
    for cid in (LONG, STEREO, rl.clip_ids[0], rl.clip_ids[-1]):
        want = manual_input(fake["signals"][cid], cfg)
        assert np.array_equal(cache.get(cid), want), cid
        r = cache.row(cid)
        assert r.n_samples == math.ceil(len(fake["signals"][cid]) / 3) and r.n_real == want.shape[1]
        assert r.wav_sha256 == sha256_file(fake["root"] / rl.wav_path[rl.clip_ids.index(cid)])  # 48 kHz 원본
    assert cache.row(LONG).truncated and cache.get(LONG).shape[1] == cfg["features"]["n_frames"]
    before = (cdir / DATA_FILE).read_bytes()
    assert BC.main(["--out", str(cdir)], **args) == 1 and (cdir / DATA_FILE).read_bytes() == before
    # 같은 입력이면 바이트 단위로 같다
    again = tmp_path / "again"
    assert BC.main(["--out", str(again)], **args) == 0
    assert all((again / n).read_bytes() == (cdir / n).read_bytes() for n in ("logmel.npy", "index.csv", "meta.json"))


def test_cache_stops_when_wav_changed(fake, cfg, tmp_path):
    assert BL.main(["--write"], root=fake["root"], out_root=fake["out"]) == 0
    write_wav48(fake["root"] / "RAVDESS/Actor_02/03-01-07-02-02-02-02.wav", np.zeros(4800, dtype="<i2"))
    cdir = tmp_path / "rcache"
    with pytest.raises(CacheMismatchError, match="sha256"):
        BC.main(["--out", str(cdir)], root=fake["root"], list_path=fake["list"], meta_path=fake["meta"])
    assert not any((cdir / n).exists() for n in ("logmel.npy", "index.csv", "meta.json"))


def test_to_target_rate_length_and_clipping(cfg):
    x = np.tile(np.array([32767, 32767, 32767, -32768, -32768, -32768], dtype=np.int16), 200)  # 가득 찬 사각파
    y, n_clipped = BC.to_target_rate(x, cfg)
    assert len(y) == math.ceil(len(x) / 3) and y.dtype == np.float32
    assert n_clipped > 0 and y.max() <= 32767 / 32768 and y.min() >= -1.0
    y0, n0 = BC.to_target_rate(np.zeros(7, dtype=np.int16), cfg)
    assert len(y0) == 3 and n0 == 0 and not y0.any()


def test_source_digests_are_function_level():
    a = "import os\n\nX = 1\n\n\ndef f(x):\n    return x\n\n\nclass K:\n    pass\n"
    b = a.replace("X = 1", "X = 2") + "\n\ndef g():\n    pass\n"
    da, db = BL.source_digests(a, ("f", "K", "h")), BL.source_digests(b, ("f", "K", "h"))
    assert da == db and da["h"] is None and da["f"] is not None  # 다른 줄과 새 함수는 지문을 바꾸지 않는다
    assert BL.source_digests(a.replace("return x", "return -x"), ("f",))["f"] != da["f"]
    assert BL.source_digests(a, None) == {"*": hashlib.sha256(a.encode("utf-8")).hexdigest()}
    assert BL.code_digests({"p": ("f",), "q": None}, lambda p: a if p == "p" else None) == {"p": {"f": da["f"]},
                                                                                         "q": None}


# ---------- 평가 (합성 world) ----------
def write_ravdess_inputs(w, rng):
    """배우 3명 x 12개 목록, meta, 캐시(전처리 함수 지문 포함)."""
    names = w.cfg["labels"]["class_names"]
    rows, arrays = [], {}
    for a in ("01", "02", "03"):
        for j in range(12):
            emo = CLASS_TO_EMOTION[names[j % 6]]
            inten = "01" if emo == "neutral" or j < 6 else "02"
            st = "01" if j < 6 else "02"
            cid = f"03-01-{CODE_OF[emo]}-{inten}-{st}-01-{a}"
            n_real = (1, 60, 451, 300, 451, 17)[j % 6]
            arrays[cid] = rng.normal(-30.0 + 3 * int(a), 11.0, size=(w.cfg["features"]["n_mels"], n_real)).astype(
                np.float32)
            rows.append([cid, f"RAVDESS/Actor_{a}/{cid}.wav", a, CODE_OF[emo], emo, j % 6, inten, st, "01",
                         int(BL.is_strong(emo, inten)), 1, 48000, "1.0", "0" * 64])
    w.rlist = w.root / "ravdess_list.csv"
    w.rlist.write_bytes(BL.csv_bytes(BL.COLUMNS, rows))
    w.rmeta = w.root / "ravdess_meta.json"
    w.rmeta.write_text(json.dumps({"outputs_sha256": {w.rlist.name: sha256_file(w.rlist)},
                                   "counts": {"final": len(rows), "strong": sum(r[9] for r in rows)}}), encoding="utf-8")
    w.rcache = w.root / "ravdess_cache"
    hop = w.cfg["features"]["hop_length"]
    cw = CacheWriter(w.rcache, w.cfg["features"]["n_mels"], sum(x.shape[1] for x in arrays.values()))
    for r in rows:
        x = arrays[r[0]]
        n_used = max(1, (x.shape[1] - 1) * hop)
        assert n_stft_frames(n_used, hop) == x.shape[1]
        cw.add(r[0], x, n_used, n_used, False, "0" * 64, hop)
    cw.finish({"feature_config": feature_config(w.cfg), "feature_config_sha256": feature_config_hash(w.cfg),
               "manifest_sha256": sha256_file(w.rlist), "manifest_kind": BL.LIST_KIND,
               "selection": {"limit": None, "partial": False, "rule": "테스트용 합성 캐시"},
               "feature_code_sha256": BL.code_digests(BC.FEATURE_CODE, BL.worktree_source)})
    w.rarrays = arrays
    w.rrows = rows


def sources(w):
    return ER.RavdessSources(manifest_path=w.manifest_path, folds_dir=w.folds_dir, cache_dir=w.cache_dir,
                             stats_path=w.stats_path, verify_meta=False, ravdess_list=w.rlist, ravdess_meta=w.rmeta,
                             ravdess_cache_dir=w.rcache)


@pytest.fixture(scope="module")
def world(tmp_path_factory, cfg):
    """test_speaker_probe.py와 같은 실행 기록 12개(Tiny, CPU, 2 epoch, verify, predictions_meta.json)와 합성 RAVDESS."""
    root = tmp_path_factory.mktemp("ravdess_world")
    w = TSP.World(root, cfg)
    w.runs = root / "runs"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(T, "build_model", TSP.tiny_factory)
        mp.setattr(TSP.VC, "build_model", TSP.tiny_factory)
        TSP.fake_commit(mp)
        for f, s, m in E.expected_runs(w.cfg):
            code = T.main(["--fold", str(f), "--seed", str(s), "--model", m, "--run-group", GROUP, "--device", "cpu",
                           "--no-pretrained", "--config", str(w.cfg_path), "--plans-dir", str(w.plans),
                           "--runs-dir", str(w.runs)], sources=w.train_sources())
            assert code == 0
            code = TSP.VC.main([str(w.runs / GROUP / T.run_name(f, s, m)), "--device", "cpu", "--config",
                                str(w.cfg_path), "--plans-dir", str(w.plans)], sources=w.train_sources())
            assert code == TSP.VC.EXIT_PASS
    gate = E.check_runs_complete(w.cfg, w.cfg_bytes, w.runs / GROUP)
    assert gate["problems"] == []
    TSP.write_predictions_meta(w, w.runs)
    write_ravdess_inputs(w, np.random.default_rng(5))
    return w


@pytest.fixture
def use_tiny(monkeypatch):
    monkeypatch.setattr(E, "build_model", TSP.tiny_factory)
    TSP.Tiny.calls = []


def run_eval(world, runs, out=None, config=None, extra=()):
    args = ["--runs-dir", str(runs), "--run-group", GROUP, "--config", str(config or world.cfg_path), "--device", "cpu",
            *extra]
    if out is not None:
        args += ["--out", str(out)]
    return ER.main(args, sources=sources(world))


def fresh_runs(world, tmp_path):
    dst = tmp_path / "runs"
    shutil.copytree(world.runs, dst)
    return dst


@pytest.fixture(scope="module")
def evaluated(world, tmp_path_factory):
    out = tmp_path_factory.mktemp("evaluated") / OUT_NAME
    with pytest.MonkeyPatch.context() as mp:
        TSP.fake_commit(mp)
        mp.setattr(E, "build_model", TSP.tiny_factory)
        TSP.Tiny.calls = []
        assert run_eval(world, world.runs, out=out) == ER.EXIT_OK
        calls = list(TSP.Tiny.calls)
    return out, calls


def test_writes_outputs_with_hashes_and_no_absolute_paths(world, evaluated):
    out, calls = evaluated
    assert calls and all(c[:4] == (2, [], torch.float32, False) and c[4] is False for c in calls)  # x, n_real, eval 모드
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["format"] == ER.RAVDESS_FORMAT and res["run_group"] == GROUP
    for key, name in zip(("predictions", "by_model", "summary"), OUT_FILES[1:]):
        assert res["outputs"][key]["name"] == name and res["outputs"][key]["sha256"] == sha256_file(out.parent / name)
    assert res["counts"] == {"clips": 36, "strong": 21, "actors": 3, "by_class": {c: 6 for c in world.cfg["labels"]
                                                                                   ["class_names"]},
                             "strong_by_class": {"anger": 3, "disgust": 3, "fear": 3, "happiness": 3, "neutral": 6,
                                                 "sadness": 3},
                             "n_truncated": 0, "n_truncated_strong": 0, "models": 12}
    g = world.runs / GROUP
    assert res["inputs"]["best_pt_sha256"] == {T.run_name(f, s, m): sha256_file(g / T.run_name(f, s, m) / T.CKPT_DIR / T.BEST)
                                               for f, s, m in E.expected_runs(world.cfg)}
    assert res["inputs"]["ravdess_list_sha256"] == sha256_file(world.rlist)
    assert res["inputs"]["predictions_meta_sha256"] == sha256_file(g / "evaluation" / E.PRED_META)
    assert res["definition"]["bootstrap"]["clusters"] == ["01", "02", "03"]
    assert res["code"]["commit"] == COMMIT and res["code"]["changed_inference_code"] is None  # 가짜 커밋이라 확인 못 함
    text = "".join((out.parent / n).read_text(encoding="utf-8") for n in OUT_FILES)
    assert str(world.root) not in text and str(out.parent) not in text and str(REPO) not in text


def test_predictions_match_tiny_on_fold_train_normalized_input(world, evaluated):
    out, _ = evaluated
    rows = read_csv(out.with_name("rav_predictions.csv"))
    runs = E.expected_runs(world.cfg)
    assert len(rows) == 36 * len(runs)
    assert [(int(r["seed"]), r["model"], int(r["fold"])) for r in rows[::36]] == sorted((s, m, f) for f, s, m in runs)
    ids = [r[0] for r in world.rrows]
    for k in range(0, len(rows), 36):
        assert [r["clip_id"] for r in rows[k:k + 36]] == ids
        assert [int(r["label_id"]) for r in rows[k:k + 36]] == [r[5] for r in world.rrows]
    f, s, m = 2, 2027, "B"
    best = T.load_checkpoint(world.runs / GROUP / T.run_name(f, s, m) / T.CKPT_DIR / T.BEST)
    net = TSP.Tiny(m, s)
    net.load_state_dict(best["model_state"])
    net.eval()
    st = world.stats_dicts[f]
    x = torch.stack([make_input(world.rarrays[c], st["mean"], st["std"], 451, 0.0) for c in ids])
    bs = world.cfg["runtime"]["eval_batch_size"]
    with torch.no_grad():
        logits = torch.cat([net(x[i:i + bs], None) for i in range(0, len(ids), bs)]).numpy()
    got = [r for r in rows if (int(r["fold"]), int(r["seed"]), r["model"]) == (f, s, m)]
    prob = np.array([[float(r[f"prob_{c}"]) for c in world.cfg["labels"]["class_names"]] for r in got])
    np.testing.assert_allclose(prob, E.softmax64(logits), rtol=0, atol=1e-12)
    assert [int(r["pred_label_id"]) for r in got] == logits.argmax(1).tolist()
    other = world.stats_dicts[0]  # 다른 fold 통계면 입력이 달라진다 (위 대조가 의미 있음)
    assert (other["mean"], other["std"]) != (st["mean"], st["std"])


def _uar(y, p):
    present = sorted(set(y))
    return float(np.mean([np.mean(p[y == c] == c) for c in present]))


def test_by_model_and_summary_match_sklearn_and_means(world, evaluated):
    out, _ = evaluated
    preds = read_csv(out.with_name("rav_predictions.csv"))
    by_model = read_csv(out.with_name("rav_by_model.csv"))
    summary = read_csv(out.with_name("rav_summary.csv"))
    strong = {r[0] for r in world.rrows if r[9] == 1}
    vals = {}
    for subset in ER.SUBSETS:
        for f, s, m in E.expected_runs(world.cfg):
            rs = [r for r in preds if (int(r["fold"]), int(r["seed"]), r["model"]) == (f, s, m)
                  and (subset == "ravdess" or r["clip_id"] in strong)]
            y = np.array([int(r["label_id"]) for r in rs])
            p = np.array([int(r["pred_label_id"]) for r in rs])
            row = next(r for r in by_model if (r["subset"], int(r["fold"]), int(r["seed"]), r["model"]) == (subset, f, s, m))
            want = {"macro_f1": f1_score(y, p, labels=list(range(6)), average="macro", zero_division=0),
                    "uar": _uar(y, p), "accuracy": float(np.mean(y == p))}
            assert int(row["n"]) == len(rs)
            for k, v in want.items():
                assert math.isclose(float(row[k]), v, rel_tol=1e-12, abs_tol=1e-12), (subset, f, s, m, k)
            vals[(subset, f, s, m)] = want
    folds = range(3)
    for subset in ER.SUBSETS:
        for metric in ("macro_f1", "uar", "accuracy"):
            seed_val = {(s, m): np.mean([vals[(subset, f, s, m)][metric] for f in folds]) for s in SEEDS for m in "AB"}

            def pick(model, seed):
                return next(r for r in summary if (r["dataset"], r["metric"], r["model"], r["seed"])
                            == (subset, metric, model, str(seed)))
            for s in SEEDS:
                for m in "AB":
                    assert math.isclose(float(pick(m, s)["value"]), seed_val[(s, m)], abs_tol=1e-12)
                assert math.isclose(float(pick("B_minus_A", s)["value"]), seed_val[(s, "B")] - seed_val[(s, "A")],
                                    abs_tol=1e-12)
            d = [seed_val[(s, "B")] - seed_val[(s, "A")] for s in SEEDS]
            mean = pick("B_minus_A", "mean")
            assert math.isclose(float(mean["value"]), np.mean(d), abs_tol=1e-12) and mean["n_resamples"] == "10000"
            assert float(mean["ci_low"]) <= float(mean["ci_high"]) and mean["primary"] == "0"
            assert math.isclose(float(pick("B_minus_A", "std_ddof1")["value"]), np.std(d, ddof=1), abs_tol=1e-12)
            mv = [vals[(subset, f, s, "B")][metric] - vals[(subset, f, s, "A")][metric] for s in SEEDS for f in folds]
            assert math.isclose(float(pick("B_minus_A", "models_std_ddof1")["value"]), np.std(mv, ddof=1), abs_tol=1e-12)
            assert pick("A", "n_models")["value"] == "6"
    res = json.loads(out.read_text(encoding="utf-8"))
    r = res["results"]["ravdess"]["macro_f1"]["B_minus_A"]
    srow = next(x for x in summary if (x["dataset"], x["metric"], x["model"], x["seed"])
                == ("ravdess", "macro_f1", "B_minus_A", "mean"))
    assert (r["mean"], r["ci_low"], r["ci_high"]) == (float(srow["value"]), float(srow["ci_low"]), float(srow["ci_high"]))
    assert {x["metric"] for x in summary} == {"macro_f1", "uar", "accuracy", *(f"recall_{c}" for c in
                                                                               world.cfg["labels"]["class_names"])}


def test_actor_bootstrap_matches_manual_resampling_and_is_deterministic(world):
    """compute_metrics를 배우 9명(이름 순서가 숫자 순서와 같지 않게 섞은 입력)으로 직접 불러, 같은 추출로 scikit-learn에서
    다시 계산한 seed 평균 B - A의 백분위수와 대조한다. 배우 순서 규칙(sorted, key=str)이 어긋나면 값이 달라진다."""
    from types import SimpleNamespace
    cfg = copy.deepcopy(world.cfg)
    R = 300
    cfg["evaluation"]["bootstrap_resamples"] = R
    rng = np.random.default_rng(3)
    actors = ["07", "02", "11", "01", "05", "10", "03", "09", "04"]
    actor = [a for a in actors for _ in range(12)]
    label = [j % 6 for _ in actors for j in range(12)]
    strong = [j % 2 == 0 for _ in actors for j in range(12)]
    rl = SimpleNamespace(actor=tuple(actor), label=tuple(label), strong=tuple(strong))
    acc = {a: rng.uniform(0.1, 0.9) for a in actors}  # 배우마다 정확도를 다르게 해 추출 순서가 값에 드러나게 한다
    preds = {k: np.array([y if rng.random() < acc[a] else rng.integers(0, 6) for a, y in zip(actor, label)])
             for k in E.expected_runs(cfg)}
    summary, model_rows, brief, info = ER.compute_metrics(cfg, rl, preds)
    again = ER.compute_metrics(cfg, rl, {k: v.copy() for k, v in preds.items()})
    assert json.dumps(again) == json.dumps((summary, model_rows, brief, info))  # 같은 입력이면 같은 값
    order = sorted(actors, key=str)
    assert info["clusters"] == order and info["n_clusters"] == 9 and info["resamples"] == R
    idx = bootstrap_indices(9, R, cfg["evaluation"]["bootstrap_seed"])
    y = np.array(label)
    actor_rows = {i: np.flatnonzero(np.array(actor) == a) for i, a in enumerate(order)}
    for subset, mask in (("ravdess", np.ones(len(y), dtype=bool)), ("ravdess_strong", np.array(strong))):
        for metric in ("macro_f1", "accuracy"):
            diffs = []
            for r in range(R):
                ii = np.concatenate([actor_rows[a][mask[actor_rows[a]]] for a in idx[r]])
                if metric == "macro_f1":
                    per = {k: f1_score(y[ii], p[ii], labels=list(range(6)), average="macro", zero_division=0)
                           for k, p in preds.items()}
                else:
                    per = {k: float(np.mean(y[ii] == p[ii])) for k, p in preds.items()}
                d = [np.mean([per[(f, s, "B")] for f in range(3)]) - np.mean([per[(f, s, "A")] for f in range(3)])
                     for s in SEEDS]
                diffs.append(np.mean(d))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            got = brief[subset][metric]["B_minus_A"]
            assert math.isclose(got["ci_low"], lo, abs_tol=1e-12) and math.isclose(got["ci_high"], hi, abs_tol=1e-12)


def test_deterministic_bytes(world, evaluated, tmp_path, use_tiny):
    out, _ = evaluated
    again = tmp_path / "again" / OUT_NAME
    assert run_eval(world, world.runs, out=again) == ER.EXIT_OK
    for n in OUT_FILES:
        assert (again.parent / n).read_bytes() == (out.parent / n).read_bytes(), n


def test_refuses_to_overwrite(world, evaluated, use_tiny, capsys):
    out, _ = evaluated
    before = [(out.parent / n).read_bytes() for n in OUT_FILES]
    assert run_eval(world, world.runs, out=out) == ER.EXIT_REFUSED
    assert [(out.parent / n).read_bytes() for n in OUT_FILES] == before
    assert "덮어쓰지 않는다" in capsys.readouterr().err
    assert TSP.Tiny.calls == []


def test_refuses_when_only_one_csv_exists(world, tmp_path, use_tiny):
    out = tmp_path / OUT_NAME
    (tmp_path / "rav_summary.csv").write_text("x\n", encoding="utf-8")
    assert run_eval(world, world.runs, out=out) == ER.EXIT_REFUSED
    assert listing(tmp_path) == ["rav_summary.csv"] and TSP.Tiny.calls == []


def test_without_out_writes_nothing(world, tmp_path, use_tiny, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before_runs, before_tmp = listing(world.runs), listing(tmp_path)
    assert run_eval(world, world.runs) == ER.EXIT_OK
    assert listing(world.runs) == before_runs and listing(tmp_path) == before_tmp
    assert "RAVDESS zero-shot" in capsys.readouterr().out


def test_smoke_predicts_one_run_and_writes_nothing(world, tmp_path, use_tiny, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before = listing(world.runs)
    assert run_eval(world, world.runs, extra=["--smoke"]) == ER.EXIT_OK
    assert len(TSP.Tiny.calls) == math.ceil(36 / world.cfg["runtime"]["eval_batch_size"])  # 실행 하나의 batch 수
    out = capsys.readouterr().out
    assert "smoke" in out and "fold0_seed2026_A" in out and "B-A" not in out
    assert listing(world.runs) == before and listing(tmp_path) == []
    assert run_eval(world, world.runs, out=tmp_path / OUT_NAME, extra=["--smoke"]) == ER.EXIT_REFUSED
    assert listing(tmp_path) == []


def test_runs_without_last_pt(world, tmp_path, use_tiny):
    runs = fresh_runs(world, tmp_path)
    last = sorted((runs / GROUP).glob(f"*/{T.CKPT_DIR}/{T.LAST}"))
    assert len(last) == 12
    for p in last:
        p.unlink()
    assert run_eval(world, runs, out=tmp_path / "o" / OUT_NAME) == ER.EXIT_OK


def _drop_run(g):
    shutil.rmtree(g / T.run_name(2, 2027, "B"))


def _drop_best(g):
    (g / T.run_name(0, 2026, "A") / T.CKPT_DIR / T.BEST).unlink()


def _stopped(g):
    p = g / T.run_name(1, 2026, "B") / T.RUN_META
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["sessions"][-1]["end"] = {"status": "stopped_after_epoch", "last_epoch": 1}
    p.write_text(json.dumps(meta), encoding="utf-8")


def _no_evaluation(g):
    (g / "evaluation" / E.PRED_META).unlink()


def _best_changed_after_prediction(g):
    p = g / "evaluation" / E.PRED_META
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["runs"][3]["best_sha256"] = "0" * 64
    p.write_text(json.dumps(meta), encoding="utf-8")


@pytest.mark.parametrize("edit,msg", [(_drop_run, "fold 2 seed 2027"), (_drop_best, "best.pt"),
                                      (_stopped, "fold 1 seed 2026"), (_no_evaluation, "predictions_meta.json가 없다"),
                                      (_best_changed_after_prediction, "test 예측 때와 다르다")])
def test_gate_refuses_before_opening_models(world, tmp_path, use_tiny, capsys, edit, msg):
    runs = fresh_runs(world, tmp_path)
    edit(runs / GROUP)
    out = tmp_path / "o" / OUT_NAME
    assert run_eval(world, runs, out=out) == ER.EXIT_NOT_READY
    assert not out.parent.exists()
    assert msg in capsys.readouterr().err
    assert TSP.Tiny.calls == []


def test_refuses_config_different_from_run_copies(world, tmp_path, use_tiny, capsys):
    other = tmp_path / "other.yaml"
    other.write_bytes(world.cfg_bytes + b"# other\n")
    assert run_eval(world, world.runs, out=tmp_path / "o" / OUT_NAME, config=other) == ER.EXIT_NOT_READY
    assert not (tmp_path / "o").exists() and "설정 sha256" in capsys.readouterr().err


def _fake_git(monkeypatch, change=None):
    """학습 커밋의 소스를 지금 작업 트리 소스(change가 있으면 바꾼 것)로 흉내 낸다."""
    real = T._git

    def git(*args):
        if args[0] == "show" and args[1].startswith(f"{COMMIT}:"):
            path = args[1].split(":", 1)[1]
            text = (REPO / path).read_text(encoding="utf-8")
            return change(path, text) if change else text
        return real(*args)

    monkeypatch.setattr(T, "_git", git)


def test_code_check_passes_when_functions_match_and_ignores_other_changes(world, tmp_path, use_tiny, monkeypatch):
    def change(p, t):  # 다른 함수가 생겨도 막지 않는다 (src/models.py는 파일 전체를 대조하므로 그대로 둔다)
        return t if p == "src/models.py" else t + "\n\ndef unrelated_new_function():\n    pass\n"

    _fake_git(monkeypatch, change)
    out = tmp_path / OUT_NAME
    assert run_eval(world, world.runs, out=out) == ER.EXIT_OK
    code = json.loads(out.read_text(encoding="utf-8"))["code"]
    assert code["changed_inference_code"] == [] and code["changed_feature_code"] == []


@pytest.mark.parametrize("path,old,new,where", [
    ("src/dataset.py", "def make_input(raw, mean, std, n_frames, pad_value):",
     "def make_input(raw, mean, std, n_frames, pad_value=0.0):", "src/dataset.py:make_input"),
    ("src/audio_features.py", "class LogMel:", "class LogMel(object):", "캐시 src/audio_features.py:LogMel"),
    ("src/models.py", "import math", "import math  # 바뀜", "src/models.py:*")])
def test_code_check_refuses_changed_inference_or_feature_code(world, tmp_path, use_tiny, monkeypatch, capsys, path, old,
                                                              new, where):
    def change(p, t):
        if p == path:
            assert old in t
            return t.replace(old, new, 1)
        return t

    _fake_git(monkeypatch, change)
    out = tmp_path / OUT_NAME
    assert run_eval(world, world.runs, out=out) == ER.EXIT_REFUSED
    assert not out.exists() and where in capsys.readouterr().err
    assert TSP.Tiny.calls == []


def test_never_reads_meld_or_cremad_predictions(world, monkeypatch, use_tiny):
    def boom(*a, **k):
        raise AssertionError("MELD, CREMA-D 예측, CREMA-D Dataset을 열었다")

    for mod, name in ((E, "EvalData"), (E, "load_meld_list"), (E, "meld_cache_dir"), (E, "load_predictions"),
                      (E, "_read_csv"), (E, "read_agreement"), (E, "CremaLogMelDataset"), (src.meld, "load_meld_list"),
                      (src.meld, "meld_cache_dir")):
        monkeypatch.setattr(mod, name, boom)
    seen = []
    real_get = LogMelCache.get

    def get(self, clip_id):
        seen.append((self.dir, clip_id))
        return real_get(self, clip_id)

    monkeypatch.setattr(LogMelCache, "get", get)
    assert run_eval(world, world.runs) == ER.EXIT_OK
    assert {d for d, _ in seen} == {world.rcache}  # CREMA-D 캐시의 clip은 읽지 않는다 (sha256 대조만)
    assert sorted(c for _, c in seen) == sorted([r[0] for r in world.rrows] * 12)


# ---------- 원본 데이터 ----------
def test_real_ravdess_list_matches_documented_counts(cfg):
    """원본 RAVDESS로 다시 계산한 목록이 문서의 개수와 같고, 고정 목록이 있으면 바이트 단위로 같다 (쓰지 않는다)."""
    root = data_root(cfg)
    if not (root / BL.AUDIO_ROOT / "Actor_01").is_dir():
        pytest.skip(f"RAVDESS 원본이 없다 ({root})")
    list_bytes, meta = BL.build(cfg, root)
    c = meta["counts"]
    assert (c["files"], c["excluded_label_space"], c["final"], c["strong"], c["actors"]) == (1440, 384, 1056, 576, 24)
    assert c["final_by_class"] == {"anger": 192, "disgust": 192, "fear": 192, "happiness": 192, "neutral": 96,
                                   "sadness": 192}
    assert c["strong_by_class"] == {k: 96 for k in cfg["labels"]["class_names"]}
    assert meta["length"]["n_truncated"] == 26 and len(c["stereo_files"]) == 5 and len(c["stereo_in_final"]) == 2
    files = BL.outputs(list_bytes, meta)
    for rel, b in files.items():
        if (REPO / rel).is_file():
            assert (REPO / rel).read_bytes() == b, rel


def test_real_ravdess_cache_matches_list(cfg):
    d = BL.ravdess_cache_dir()
    if not (d / "meta.json").is_file() or not (REPO / BL.LIST_PATH).is_file():
        pytest.skip(f"RAVDESS 캐시가 없다 ({d})")
    rl = BL.load_ravdess_list(cfg)
    cache = LogMelCache(d, cfg, rl.sha256)
    assert cache.clip_ids == list(rl.clip_ids) and len(cache) == 1056
    assert cache.meta["n_truncated"] == 26 and cache.feature_config_sha256 == feature_config_hash(cfg)
    assert [r.wav_sha256 for r in cache.rows] == list(rl.wav_sha256)


def test_scripts_parse_as_python_311():
    for name in ("build_ravdess_list", "build_ravdess_cache", "eval_ravdess"):
        text = (REPO / "scripts" / f"{name}.py").read_text(encoding="utf-8")
        ast.parse(text, feature_version=(3, 11))
        if hasattr(tokenize, "FSTRING_START"):
            assert fstring_311_problems(text) == [], name
