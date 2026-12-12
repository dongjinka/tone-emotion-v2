"""E3-L. 발화 단위 음량 정규화 (docs/design.md 14.5, src/level_norm.py).

  1. 바닥값이 아닌 bin에 상수 dB 이득을 더해도 centering한 값은 같다 (함수, CREMA-D Dataset, MELD Dataset).
  2. v2 설정은 예전과 바이트 단위로 같게 동작한다 (Dataset 출력 = make_input, make_input 고정값, v2 통계 파일 키).
  3. 통계와 설정의 level이 짝이 아니면 Dataset과 학습이 받지 않는다.
나머지: m의 규칙(바닥값 판정, m = 0), fold 통계, 설정 파일의 차이, 합성 데이터로 A와 B smoke 1 step.
"""
import copy
import dataclasses
import hashlib
import json
import random

import numpy as np
import pytest
import torch
import yaml
from test_train import Synth, fix_commit, meta, run_dir, train

import src.train as T
from src.audio_features import (CacheMismatchError, LeakageError, LogMelCache, NormStats, compute_norm_stats,
                                load_norm_stats)
from src.config import REPO, cache_dir, feature_config_hash, load_config, repo_path
from src.dataset import CremaLogMelDataset, load_folds, make_input
from src.level_norm import (LEVEL_NONE, LEVEL_UTTERANCE_MEAN, UtteranceCenter, center_of, check_stats,
                            compute_level_norm_stats, floor_db, input_transform, level_of, level_settings,
                            settings_sha256, utterance_mean)
from src.meld import MeldList, MeldLogMelDataset
from src.models import build_model

FLOOR, ATOL, N_FRAMES = -100.0, 1e-6, 451
E3L = REPO / "configs/e3_l.yaml"


@pytest.fixture(scope="module")
def cfg_l():
    return load_config(E3L)


@pytest.fixture(autouse=True)
def keep_global_rng():
    """학습 smoke가 바꾼 전역 RNG 상태를 테스트가 끝나면 되돌린다 (tests/test_train.py와 같다)."""
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    yield
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])


def with_floor(arrays, seed=1):
    """clip마다 bin 일부를 바닥값(-100)으로 바꾼 사본. 첫 clip(n_real 1)은 모든 bin이 바닥값이다."""
    rng = np.random.default_rng(seed)
    out = {}
    for i, (c, a) in enumerate(arrays.items()):
        b = a.copy()
        if i == 0:
            b[:] = np.float32(FLOOR)
        else:
            b[rng.random(b.shape) < 0.05] = np.float32(FLOOR)
        out[c] = b
    return out


def gained(arrays, gains):
    """바닥값이 아닌 bin에 clip별 상수 dB 이득을 더한 사본 (float64에서 더해 float32로 쓴다)."""
    out = {}
    for c, a in arrays.items():
        x = a.astype(np.float64)
        keep = x > FLOOR + ATOL
        x[keep] += gains[c]
        out[c] = x.astype(np.float32)
    return out


def write_cache(array_cache, d, cfg, world, arrays):
    array_cache(d, cfg, world.manifest.sha256, [(c, arrays[c]) for c in world.manifest.clip_ids])
    return LogMelCache(d, cfg, world.manifest.sha256)


def level_stats(cache, world, cfg, fold_id=0):
    return compute_level_norm_stats(cache, world.folds[fold_id], world.manifest, cfg)


MELD_LIST_SHA256 = "e" * 64


def meld_setup(array_cache, d, cfg, arrays, ids):
    """(평가 목록, 캐시). 목록은 MeldLogMelDataset이 쓰는 필드만 채우고, 캐시는 그 clip만 담는다 (meta의 manifest_sha256
    자리에 목록 sha256). MELD와 RAVDESS가 이 Dataset을 쓴다."""
    array_cache(d, cfg, MELD_LIST_SHA256, [(c, arrays[c]) for c in ids])
    n = len(ids)
    lst = MeldList(path=None, sha256=MELD_LIST_SHA256, clip_ids=tuple(ids), wav_path=("x",) * n,
                   label=tuple(i % 6 for i in range(n)), dialogue_id=tuple(range(n)), meld_speaker=("s",) * n, meta={})
    return lst, LogMelCache(d, cfg, MELD_LIST_SHA256)


# ---------- m의 규칙 ----------
def test_floor_value_is_logmel_floor(cfg_l):
    """캐시의 바닥값(LogMel의 float32 10 log10(1e-10))이 floor_db와 같고 허용 오차 안에서 바닥값으로 판정된다."""
    f = cfg_l["features"]
    logmel_floor = np.float32(f["log_multiplier"] * torch.log10(torch.zeros(1).clamp_min(f["log_floor"])).item())
    assert floor_db(cfg_l) == FLOOR and float(logmel_floor) == FLOOR
    assert level_settings(cfg_l) == {"level": LEVEL_UTTERANCE_MEAN, "floor_db": FLOOR, "floor_atol": ATOL}
    m, n = utterance_mean(np.full((128, 3), logmel_floor), FLOOR, ATOL)
    assert (m, n) == (0.0, 0)


def test_utterance_mean_rule():
    raw = np.array([[FLOOR, FLOOR + 5e-7, FLOOR + 2e-6, -20.0, -40.0]])
    m, n = utterance_mean(raw, FLOOR, ATOL)
    assert n == 3 and m == pytest.approx((FLOOR + 2e-6 - 20.0 - 40.0) / 3, abs=1e-12)  # 바닥값 + atol 이하는 뺀다
    y = UtteranceCenter(FLOOR, ATOL)(raw)
    assert y.dtype == np.float64 and y.shape == raw.shape
    np.testing.assert_array_equal(y, raw - m)  # 바닥값 bin에서도 m을 뺀다
    all_floor = np.full((128, 4), FLOOR, dtype=np.float32)
    assert utterance_mean(all_floor, FLOOR, ATOL) == (0.0, 0)
    np.testing.assert_array_equal(UtteranceCenter(FLOOR, ATOL)(all_floor), all_floor)  # m = 0


# ---------- 1. 상수 이득 불변 ----------
@pytest.mark.parametrize("g", [-30.0, -7.5, 0.5, 12.0, 25.0])
def test_constant_gain_leaves_centered_nonfloor_unchanged(g):
    rng = np.random.default_rng(3)
    raw = rng.normal(-25.0, 12.0, size=(128, 200)).clip(-99.0, 60.0)
    raw[rng.random(raw.shape) < 0.1] = FLOOR
    keep = raw > FLOOR + ATOL
    center = UtteranceCenter(FLOOR, ATOL)
    raw_g = np.where(keep, raw + g, raw)
    m, _ = utterance_mean(raw, FLOOR, ATOL)
    m_g, _ = utterance_mean(raw_g, FLOOR, ATOL)
    assert m_g == pytest.approx(m + g, abs=1e-9)
    np.testing.assert_allclose(center(raw_g)[keep], center(raw)[keep], rtol=0, atol=1e-9)
    np.testing.assert_allclose(center(raw_g)[~keep], FLOOR - m_g, rtol=0, atol=1e-9)  # 바닥값 bin은 -100 - m
    r32, g32 = raw.astype(np.float32), raw_g.astype(np.float32)  # 캐시는 float32다
    np.testing.assert_allclose(center(g32)[keep], center(r32)[keep], rtol=0, atol=1e-4)


def test_gain_invariance_through_crema_and_meld_datasets(world, cfg, cfg_l, array_cache, tmp_path):
    """clip마다 다른 상수 이득을 더한 캐시에서도 E3-L Dataset 출력이 같다 (각 캐시의 fold 통계로). v2에서는 달라진다."""
    assert min(float(a.min()) for a in world.arrays.values()) > FLOOR + 1  # 합성 world에는 바닥값 bin이 없다
    rng = np.random.default_rng(7)
    gains = {c: float(rng.uniform(-20.0, 20.0)) for c in world.manifest.clip_ids}
    base = LogMelCache(world.cache_dir, cfg, world.manifest.sha256)
    loud = write_cache(array_cache, tmp_path / "loud", cfg, world, gained(world.arrays, gains))
    fold = world.folds[0]
    st_b, st_l = level_stats(base, world, cfg_l), level_stats(loud, world, cfg_l)
    assert st_l.mean == pytest.approx(st_b.mean, abs=1e-4) and st_l.std == pytest.approx(st_b.std, rel=1e-5)
    for role in ("train", "val", "test"):
        db = CremaLogMelDataset(cfg_l, fold, role, world.manifest, base, st_b)
        dl = CremaLogMelDataset(cfg_l, fold, role, world.manifest, loud, st_l)
        for i in range(len(db)):
            assert db[i]["n_real"] == dl[i]["n_real"]
            torch.testing.assert_close(dl[i]["x"], db[i]["x"], rtol=0, atol=2e-5)
    ids = world.clips(0, "test")
    lb, cb = meld_setup(array_cache, tmp_path / "meld_base", cfg, world.arrays, ids)
    ll, cl = meld_setup(array_cache, tmp_path / "meld_loud", cfg, gained(world.arrays, gains), ids)
    mb, ml = MeldLogMelDataset(cfg_l, lb, cb, st_b, 0), MeldLogMelDataset(cfg_l, ll, cl, st_l, 0)
    for i in range(len(ids)):
        torch.testing.assert_close(ml[i]["x"], mb[i]["x"], rtol=0, atol=2e-5)
    v2b = CremaLogMelDataset(cfg, fold, "val", world.manifest, base, compute_norm_stats(base, fold, world.manifest))
    v2l = CremaLogMelDataset(cfg, fold, "val", world.manifest, loud, compute_norm_stats(loud, fold, world.manifest))
    assert not torch.allclose(v2b[0]["x"], v2l[0]["x"], atol=1e-2)  # v2 입력은 이득을 그대로 담는다


# ---------- 2. v2 설정은 그대로 ----------
MAKE_INPUT_SHA256 = "da26d6d97e9cbfb84acad00b0fc76c87fa7b240ae1c727828c955c7571f916a7"  # 커밋 d5ccc8b의 make_input 출력


def test_make_input_output_unchanged():
    raw = ((np.arange(128 * 37, dtype=np.float64).reshape(128, 37) * 7.31) % 97.0 - 60.0).astype(np.float32)
    raw[5, :] = FLOOR
    x = make_input(raw, -24.87375620477041, 14.606126297693995, N_FRAMES, 0.0)
    assert x.shape == (1, 128, N_FRAMES) and x.dtype == torch.float32
    assert hashlib.sha256(x.numpy().tobytes()).hexdigest() == MAKE_INPUT_SHA256


@pytest.mark.parametrize("config", ["v2_p1.yaml", "v2_p2.yaml", "e1_p1.yaml"])
def test_v2_configs_have_no_level_and_datasets_equal_make_input(world, array_cache, tmp_path, config):
    """기존 설정은 level이 none이고 Dataset 출력이 make_input(raw, ...)과 비트 단위로 같다 (바닥값 bin이 있어도)."""
    c = load_config(REPO / "configs" / config)
    assert level_of(c) == LEVEL_NONE and level_settings(c) is None and center_of(c) is None
    T.check_train_config(c)
    arrays = with_floor(world.arrays)
    cache = write_cache(array_cache, tmp_path / "floor", c, world, arrays)
    st = compute_norm_stats(cache, world.folds[0], world.manifest)
    assert (st.normalization_level, st.level_settings_sha256) == (LEVEL_NONE, None)
    for role in ("train", "val", "test"):
        ds = CremaLogMelDataset(c, world.folds[0], role, world.manifest, cache, st)
        assert ds.level is None
        for i in range(len(ds)):
            it = ds[i]
            assert torch.equal(it["x"], make_input(arrays[it["clip_id"]], st.mean, st.std, N_FRAMES, 0.0))
    ids = world.clips(0, "test")
    md = MeldLogMelDataset(c, *meld_setup(array_cache, tmp_path / "meld", c, arrays, ids), st, 0)
    assert md.level is None
    for i, cid in enumerate(ids):
        assert torch.equal(md[i]["x"], make_input(arrays[cid], st.mean, st.std, N_FRAMES, 0.0))


def test_v2_stats_dict_and_file_keys_unchanged(world, cfg):
    """v2 통계의 to_dict에는 E3-L 키가 없고, 고정된 v2 통계 파일은 level none으로 읽히며 다시 쓰면 같은 내용이다."""
    st = compute_norm_stats(LogMelCache(world.cache_dir, cfg, world.manifest.sha256), world.folds[0], world.manifest)
    d = st.to_dict()
    assert "normalization_level" not in d and "level_settings_sha256" not in d
    assert list(d) == [k for k in NormStats.__dataclass_fields__ if k not in ("normalization_level",
                                                                              "level_settings_sha256")]
    for rel in ("outputs/stage1/norm_stats.json", "outputs/stage1/e1/norm_stats.json"):
        doc = json.loads(repo_path(rel).read_text(encoding="utf-8"))
        for e in doc["folds"]:
            got = load_norm_stats(repo_path(rel), e["fold_id"])
            assert (got.normalization_level, got.level_settings_sha256) == (LEVEL_NONE, None)
            assert got.to_dict() == {k: v for k, v in e.items() if k not in ("n_val_clips", "n_test_clips")}


# ---------- 3. 통계와 설정의 짝 ----------
def test_stats_level_mismatch_refused(world, cfg, cfg_l, array_cache, tmp_path):
    arrays = with_floor(world.arrays)
    cache = write_cache(array_cache, tmp_path / "floor", cfg, world, arrays)
    fold = world.folds[0]
    lst, mcache = meld_setup(array_cache, tmp_path / "meld", cfg, arrays, world.clips(0, "test"))
    st_v2 = compute_norm_stats(cache, fold, world.manifest)
    st_l = level_stats(cache, world, cfg_l)
    other = copy.deepcopy(cfg_l)
    other["normalization"]["level_floor_atol"] = 1e-3
    assert settings_sha256(other) != settings_sha256(cfg_l)
    for c, st in ((cfg_l, st_v2), (cfg, st_l), (other, st_l)):
        with pytest.raises(CacheMismatchError, match="level"):
            check_stats(c, st)
        with pytest.raises(CacheMismatchError, match="level"):
            CremaLogMelDataset(c, fold, "val", world.manifest, cache, st)
        with pytest.raises(CacheMismatchError, match="level"):
            MeldLogMelDataset(c, lst, mcache, st, 0)
    assert input_transform(cfg, st_v2) is None
    assert input_transform(cfg_l, st_l) == UtteranceCenter(FLOOR, ATOL)


def test_level_stats_json_roundtrip(world, cfg, cfg_l, tmp_path):
    cache = LogMelCache(world.cache_dir, cfg, world.manifest.sha256)
    st = level_stats(cache, world, cfg_l, 1)
    d = st.to_dict()
    assert d["normalization_level"] == LEVEL_UTTERANCE_MEAN and d["level_settings_sha256"] == settings_sha256(cfg_l)
    p = tmp_path / "norm_stats.json"
    p.write_text(json.dumps({"folds": [dict(d, n_val_clips=5, n_test_clips=10)]}))
    assert load_norm_stats(p, 1) == st


@pytest.mark.parametrize("value,ok", [("utterance_mean", True), ("none", True), ("loudness", False),
                                      ("UTTERANCE_MEAN", False), (None, False)])
def test_check_train_config_level(cfg_l, value, ok):
    c = copy.deepcopy(cfg_l)
    c["normalization"]["level"] = value
    if ok:
        T.check_train_config(c)
    else:
        with pytest.raises(T.RunError, match="normalization.level"):
            T.check_train_config(c)


@pytest.mark.parametrize("atol", ["없음", -1e-6, float("nan"), True, "1e-6"])
def test_check_train_config_floor_atol(cfg_l, atol):
    c = copy.deepcopy(cfg_l)
    if atol == "없음":
        del c["normalization"]["level_floor_atol"]
    else:
        c["normalization"]["level_floor_atol"] = atol
    with pytest.raises(T.RunError, match="normalization.level"):
        T.check_train_config(c)


# ---------- fold 통계와 Dataset ----------
def test_level_stats_match_direct_and_keep_leakage_checks(world, cfg, cfg_l, array_cache, tmp_path):
    arrays = with_floor(world.arrays)
    cache = write_cache(array_cache, tmp_path / "floor", cfg, world, arrays)
    center = UtteranceCenter(FLOOR, ATOL)
    for f in (0, 1):
        st = level_stats(cache, world, cfg_l, f)
        train = world.clips(f, "train")
        v = np.concatenate([center(arrays[c]).ravel() for c in train])
        assert st.mean == pytest.approx(v.mean(), rel=1e-9) and st.std == pytest.approx(v.std(), rel=1e-9)
        assert (st.raw_min, st.raw_max) == pytest.approx((v.min(), v.max()), rel=1e-12)
        assert st.complete and st.n_values == v.size and st.n_clips == len(train)
        assert st.clip_list_sha256 == compute_norm_stats(cache, world.folds[f], world.manifest).clip_list_sha256
    train, val = world.clips(0, "train"), world.clips(0, "val")
    with pytest.raises(LeakageError):
        compute_level_norm_stats(cache, world.folds[0], world.manifest, cfg_l, train + val[:1])
    assert not compute_level_norm_stats(cache, world.folds[0], world.manifest, cfg_l, train[:3]).complete
    with pytest.raises(ValueError, match="none"):
        compute_level_norm_stats(cache, world.folds[0], world.manifest, cfg)


def test_level_dataset_inputs(world, cfg, cfg_l, array_cache, tmp_path):
    """실제 프레임 = (raw - m - mean) / std, 패딩 0, n_real 그대로. train 정규화 값은 평균 0, 표준편차 1. 바닥값만 있는
    clip은 m = 0. 학습과 test(OOF)는 CremaLogMelDataset, MELD와 RAVDESS는 MeldLogMelDataset이 같은 규칙을 쓴다."""
    arrays = with_floor(world.arrays)
    cache = write_cache(array_cache, tmp_path / "floor", cfg, world, arrays)
    st = level_stats(cache, world, cfg_l)
    all_floor = world.manifest.clip_ids[0]
    vals = []
    for role in ("train", "val", "test"):
        ds = CremaLogMelDataset(cfg_l, world.folds[0], role, world.manifest, cache, st)
        assert ds.level == UtteranceCenter(FLOOR, ATOL)
        for i in range(len(ds)):
            it = ds[i]
            raw, n = arrays[it["clip_id"]], it["n_real"]
            m, k = utterance_mean(raw, FLOOR, ATOL)
            assert n == raw.shape[1] and (it["x"][:, :, n:] == 0).all()
            want = (raw.astype(np.float64) - m - st.mean) / st.std
            np.testing.assert_allclose(it["x"][0, :, :n].numpy(), want, rtol=0, atol=1e-5)
            if it["clip_id"] == all_floor:
                assert (m, k) == (0.0, 0)
            if role == "train":
                vals.append(it["x"][0, :, :n].numpy().astype(np.float64).ravel())
    v = np.concatenate(vals)
    assert abs(v.mean()) < 1e-5 and abs(v.std() - 1.0) < 1e-5
    ids = world.clips(0, "test")
    md = MeldLogMelDataset(cfg_l, *meld_setup(array_cache, tmp_path / "meld", cfg, arrays, ids), st, 0)
    cd = CremaLogMelDataset(cfg_l, world.folds[0], "test", world.manifest, cache, st)
    for i in range(len(ids)):
        assert torch.equal(md[i]["x"], cd[i]["x"])


# ---------- 설정 파일 ----------
def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_e3l_config_differs_from_v2_p1_only_where_design_says(cfg, cfg_l):
    """design.md 14.5: v2 P1과 같고 입력 정규화만 다르다. 14.2: seed 2026 하나. 통계 위치만 따로 둔다."""
    a, b = _flat(cfg), _flat(cfg_l)
    diff = {k for k in a.keys() | b.keys() if a.get(k, "없음") != b.get(k, "없음")}
    assert diff == {"normalization.level", "normalization.level_floor_atol", "cache.stage1_dir", "training.seeds"}
    assert (b["normalization.level"], b["normalization.level_floor_atol"]) == (LEVEL_UTTERANCE_MEAN, ATOL)
    assert b["cache.stage1_dir"] == "outputs/stage1/e3_l" and b["training.seeds"] == [2026]
    assert feature_config_hash(cfg_l) == feature_config_hash(cfg)  # 기존 log-mel 캐시를 그대로 쓴다
    T.check_train_config(cfg_l)


def test_e3l_ab_same_initial_weights_as_v2_p1(cfg, cfg_l):
    """level은 모델에 들어가지 않는다. A와 B의 백본과 분류 헤드 초기값이 같고 v2 P1과도 같다."""
    a, b = build_model("A", cfg_l, 2026, pretrained=False), build_model("B", cfg_l, 2026, pretrained=False)
    ha, hb = T.init_hashes(a, "A"), T.init_hashes(b, "B")
    assert ha["backbone_classifier"] == hb["backbone_classifier"]
    assert ha["backbone_classifier"] == T.init_hashes(build_model("A", cfg, 2026, pretrained=False), "A")[
        "backbone_classifier"]


def test_ravdess_code_check_covers_level_norm():
    """RAVDESS 평가의 학습 커밋 대조(scripts/eval_ravdess.py INFERENCE_CODE)가 level_norm의 추론 함수를 모두 본다."""
    import test_ravdess_eval as TR
    names = TR.ER.INFERENCE_CODE["src/level_norm.py"]
    used = {"input_transform", "check_stats", "center_of", "level_settings", "level_of", "floor_db", "settings_sha256",
            "UtteranceCenter", "utterance_mean"}
    assert set(names) == used
    digests = TR.BL.source_digests((REPO / "src/level_norm.py").read_text(encoding="utf-8"), names)
    assert all(v is not None for v in digests.values())


# ---------- 학습 경로 (합성 world, ResNet18 사전학습 없음, smoke 1 step) ----------
@pytest.fixture(scope="module")
def synth_l(cfg, tmp_path_factory):
    s = Synth(tmp_path_factory.mktemp("synth_l"), cfg)
    s._variant("e2l", "e2", normalization={"level": LEVEL_UTTERANCE_MEAN, "level_floor_atol": ATOL})
    w = s.world
    cache = LogMelCache(w.cache_dir, s.dicts["e2l"], w.manifest.sha256)
    s.level_stats_path = s.root / "norm_stats_l.json"
    s.level_stats_path.write_text(json.dumps({"folds": [
        compute_level_norm_stats(cache, w.folds[f], w.manifest, s.dicts["e2l"]).to_dict() for f in (0, 1)]}),
        encoding="utf-8")
    return s


def test_e3l_ab_smoke_and_mismatched_stats_exit_2(synth_l, tmp_path, monkeypatch, capsys):
    fix_commit(monkeypatch)
    src_l = dataclasses.replace(synth_l.sources, stats_path=synth_l.level_stats_path)
    data = T.Data(synth_l.dicts["e2l"], 0, 2026, synth_l.plans["e2l"], torch.device("cpu"), 0, src_l)
    it = data.train_ds[0]
    raw = data.cache.get(it["clip_id"])
    m, _ = utterance_mean(raw, FLOOR, ATOL)
    np.testing.assert_allclose(it["x"][0, :, :it["n_real"]].numpy(),
                               (raw.astype(np.float64) - m - data.stats.mean) / data.stats.std, rtol=0, atol=1e-5)
    for m_type in "AB":
        assert train(synth_l, tmp_path, m_type, "e2l", "--smoke-steps", "1", sources=src_l) == T.EXIT_OK
    a, b = (run_dir(tmp_path, m) / T.SMOKE_DIR for m in "AB")
    assert T.check_pair(a, b) == []
    ma, mb = meta(a), meta(b)
    assert ma["model"]["init_sha256"]["backbone_classifier"] == mb["model"]["init_sha256"]["backbone_classifier"]
    assert ma["norm_stats"]["mean"] == data.stats.mean and yaml.safe_load(
        (a / T.CONFIG_COPY).read_text(encoding="utf-8"))["normalization"]["level"] == LEVEL_UTTERANCE_MEAN
    capsys.readouterr()
    # E3-L 설정에 v2 통계, v2 설정에 E3-L 통계: 학습을 시작하지 않는다 (종료 코드 2)
    assert train(synth_l, tmp_path / "x", "A", "e2l", "--smoke-steps", "1") == T.EXIT_RUN_ERROR
    assert "level" in capsys.readouterr().err
    assert train(synth_l, tmp_path / "y", "A", "e2", "--smoke-steps", "1", sources=src_l) == T.EXIT_RUN_ERROR
    assert "level" in capsys.readouterr().err
    assert not (tmp_path / "x").exists() and not (tmp_path / "y").exists()


# ---------- 전체 캐시 (있을 때만) ----------
def test_e3l_stats_file_matches_full_cache_if_present(cfg_l, real_manifest):
    """고정한 outputs/stage1/e3_l/norm_stats.json이 전체 캐시에서 다시 계산한 값과 같다."""
    d = cache_dir(cfg_l)
    path = repo_path(cfg_l["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["normalization_level"]["settings_sha256"] == settings_sha256(cfg_l)
    assert {k: doc["normalization_level"][k] for k in ("level", "floor_db", "floor_atol")} == level_settings(cfg_l)
    if not (d / "meta.json").is_file():
        pytest.skip(f"전체 캐시가 없다 ({d})")
    cache = LogMelCache(d, cfg_l, real_manifest.sha256)
    if cache.partial:
        pytest.skip("시험용 캐시다")
    memo = {}
    for fold in load_folds(cfg_l, real_manifest):
        st = load_norm_stats(path, fold.fold_id)
        assert st.normalization_level == LEVEL_UTTERANCE_MEAN and st.complete
        assert st == compute_level_norm_stats(cache, fold, real_manifest, cfg_l, memo=memo)
