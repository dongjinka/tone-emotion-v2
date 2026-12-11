"""B. fold train 정규화 통계, 정규화와 패딩, 캐시 쓰기와 읽기."""
import hashlib
import json
import math
import shutil

import numpy as np
import pytest
import torch

from src.audio_features import (DATA_FILE, INDEX_FILE, META_FILE, CacheMismatchError, LeakageError, LogMelCache,
                                build_cache, compute_norm_stats, load_norm_stats)
from src.config import cache_dir, load_config, repo_path
from src.dataset import CremaLogMelDataset, ManifestError, load_folds

N_FRAMES = 451


def direct(arrays):
    v = np.concatenate([a.ravel() for a in arrays]).astype(np.float64)
    return v.mean(), v.std(ddof=0), v


def open_cache(world, cfg):
    return LogMelCache(world.cache_dir, cfg, world.manifest.sha256)


# ---------- 통계 ----------
@pytest.mark.parametrize("fold_id", [0, 1])
def test_stats_match_direct_concat(world, cfg, fold_id):
    cache = open_cache(world, cfg)
    st = compute_norm_stats(cache, world.folds[fold_id], world.manifest)
    train = world.clips(fold_id, "train")
    mu, sd, v = direct([world.arrays[c] for c in train])
    assert st.mean == pytest.approx(mu, rel=1e-9) and st.std == pytest.approx(sd, rel=1e-9)
    assert st.n_values == v.size and st.n_clips == len(train) and st.complete
    assert st.n_real_frames == sum(world.arrays[c].shape[1] for c in train)
    assert st.n_pad_frames == sum(N_FRAMES - world.arrays[c].shape[1] for c in train)
    assert (st.raw_min, st.raw_max) == (v.min(), v.max())
    assert st.clip_list_sha256 == hashlib.sha256(("\n".join(sorted(train)) + "\n").encode()).hexdigest()
    assert st.fold_id == fold_id


def test_padding_not_in_stats(world, cfg):
    """패딩 프레임은 통계에 들어가지 않는다. 패딩(0 또는 -100 dB 바닥)을 넣은 값과 다르고 실제 프레임만의 값과 같다."""
    cache = open_cache(world, cfg)
    st = compute_norm_stats(cache, world.folds[0], world.manifest)
    train = world.clips(0, "train")
    mu, sd, _ = direct([world.arrays[c] for c in train])
    for pad in (0.0, -100.0):
        padded = [np.pad(world.arrays[c], ((0, 0), (0, N_FRAMES - world.arrays[c].shape[1])), constant_values=pad)
                  for c in train]
        mu_p, sd_p, _ = direct(padded)
        assert not math.isclose(st.mean, mu_p, rel_tol=1e-3) and not math.isclose(st.std, sd_p, rel_tol=1e-3)
    assert st.mean == pytest.approx(mu, rel=1e-9) and st.std == pytest.approx(sd, rel=1e-9)


@pytest.mark.parametrize("role", ["val", "test"])
def test_val_or_test_clip_raises(world, cfg, role):
    cache = open_cache(world, cfg)
    train, other = world.clips(0, "train"), world.clips(0, role)
    with pytest.raises(LeakageError):
        compute_norm_stats(cache, world.folds[0], world.manifest, train + other[:1])
    with pytest.raises(LeakageError):
        compute_norm_stats(cache, world.folds[0], world.manifest, other)


def test_bad_clip_lists_raise(world, cfg):
    cache = open_cache(world, cfg)
    train = world.clips(0, "train")
    with pytest.raises(ManifestError):
        compute_norm_stats(cache, world.folds[0], world.manifest, train + ["0000_NOT_IN_MANIFEST"])
    with pytest.raises(ValueError):
        compute_norm_stats(cache, world.folds[0], world.manifest, train + train[:1])
    with pytest.raises(ValueError):
        compute_norm_stats(cache, world.folds[0], world.manifest, [])
    st = compute_norm_stats(cache, world.folds[0], world.manifest, train[:4])
    assert not st.complete and st.n_clips == 4


# ---------- 정규화와 패딩 ----------
@pytest.mark.parametrize("role", ["train", "val", "test"])
def test_dataset_applies_train_stats_and_zero_padding(world, cfg, role):
    cache = open_cache(world, cfg)
    st = compute_norm_stats(cache, world.folds[0], world.manifest)
    ds = CremaLogMelDataset(cfg, world.folds[0], role, world.manifest, cache, st)
    assert ds.clip_ids == world.clips(0, role)
    n_full = 0
    for i in range(len(ds)):
        it = ds[i]
        c, x, n = it["clip_id"], it["x"], it["n_real"]
        raw = world.arrays[c]
        assert x.shape == (1, 128, N_FRAMES) and x.dtype == torch.float32 and n == raw.shape[1]
        assert (x[:, :, n:] == 0).all()  # 패딩은 정규화 뒤 정확히 0
        want = (raw.astype(np.float64) - st.mean) / st.std  # val, test에도 train 통계
        np.testing.assert_allclose(x[0, :, :n].numpy(), want, rtol=0, atol=1e-5)
        if n == N_FRAMES:  # 패딩 열이 없고 451개 열 전부가 정규화 값이다
            n_full += 1
            np.testing.assert_allclose(x[0].numpy(), want, rtol=0, atol=1e-5)
        assert it["label"].dtype == torch.long and int(it["label"]) == world.manifest.label_of(c)
        assert int(it["speaker_id"]) == int(world.manifest.speaker_of(c))
    assert n_full > 0


def test_normalized_train_mean0_std1(world, cfg):
    cache = open_cache(world, cfg)
    st = compute_norm_stats(cache, world.folds[0], world.manifest)
    ds = CremaLogMelDataset(cfg, world.folds[0], "train", world.manifest, cache, st)
    v = np.concatenate([ds[i]["x"][0, :, :ds[i]["n_real"]].numpy().ravel() for i in range(len(ds))]).astype(np.float64)
    assert abs(v.mean()) < 1e-5 and abs(v.std() - 1.0) < 1e-5


def test_dataset_rejects_mismatches(world, cfg):
    cache = open_cache(world, cfg)
    st0 = compute_norm_stats(cache, world.folds[0], world.manifest)
    st1 = compute_norm_stats(cache, world.folds[1], world.manifest)
    with pytest.raises(ValueError):  # 다른 fold의 통계
        CremaLogMelDataset(cfg, world.folds[0], "val", world.manifest, cache, st1)
    part = compute_norm_stats(cache, world.folds[0], world.manifest, world.clips(0, "train")[:3])
    with pytest.raises(ValueError):  # train 일부로만 계산한 통계
        CremaLogMelDataset(cfg, world.folds[0], "train", world.manifest, cache, part)
    CremaLogMelDataset(cfg, world.folds[0], "train", world.manifest, cache, part, allow_incomplete_stats=True)
    with pytest.raises(LeakageError):  # 역할 밖 clip
        CremaLogMelDataset(cfg, world.folds[0], "train", world.manifest, cache, st0,
                           clip_ids=world.clips(0, "val")[:1])
    with pytest.raises(ManifestError):  # manifest 밖 clip
        CremaLogMelDataset(cfg, world.folds[0], "train", world.manifest, cache, st0, clip_ids=["0000_NOPE_XX"])
    with pytest.raises(KeyError):
        cache.get("0000_NOPE_XX")
    with pytest.raises(ValueError):
        CremaLogMelDataset(cfg, world.folds[0], "dev", world.manifest, cache, st0)


def test_dataset_rejects_stats_from_other_cache_build(world, cfg, array_cache, tmp_path):
    """설정과 manifest는 같고 데이터만 다른 캐시의 통계, 데이터 sha256을 확인하지 않고 연 캐시는 받지 않는다."""
    cache_a = open_cache(world, cfg)
    array_cache(tmp_path / "cache_b", cfg, world.manifest.sha256,
                [(c, world.arrays[c] + np.float32(1)) for c in world.manifest.clip_ids])
    cache_b = LogMelCache(tmp_path / "cache_b", cfg, world.manifest.sha256)
    st_a = compute_norm_stats(cache_a, world.folds[0], world.manifest)
    st_b = compute_norm_stats(cache_b, world.folds[0], world.manifest)
    CremaLogMelDataset(cfg, world.folds[0], "val", world.manifest, cache_b, st_b)
    with pytest.raises(CacheMismatchError):
        CremaLogMelDataset(cfg, world.folds[0], "val", world.manifest, cache_b, st_a)
    unverified = LogMelCache(world.cache_dir, cfg, world.manifest.sha256, verify_data=False)
    assert not unverified.data_verified and cache_a.data_verified
    with pytest.raises(CacheMismatchError):
        CremaLogMelDataset(cfg, world.folds[0], "val", world.manifest, unverified, st_a)


# ---------- 캐시 ----------
def test_cache_roundtrip_and_meta(world, cfg):
    cache = open_cache(world, cfg)
    assert cache.clip_ids == list(world.manifest.clip_ids)
    for c in world.manifest.clip_ids:
        got = cache.get(c)
        assert got.dtype == np.float32 and got.flags.c_contiguous
        np.testing.assert_array_equal(got, world.arrays[c])
    cache.verify_clip_stats()
    meta = json.loads((world.cache_dir / META_FILE).read_text())
    assert meta["n_clips"] == len(world.arrays) and meta["n_frames_total"] == sum(a.shape[1] for a in world.arrays.values())
    assert np.load(world.cache_dir / DATA_FILE, mmap_mode="r").shape == (meta["n_frames_total"], 128)


def test_cache_bytes_deterministic(tmp_path, cfg, array_cache):
    rng = np.random.default_rng(5)
    items = [(f"9001_X_{i}", rng.normal(size=(128, n)).astype(np.float32)) for i, n in enumerate((3, 450, 17))]
    array_cache(tmp_path / "a", cfg, "m" * 64, items)
    array_cache(tmp_path / "b", cfg, "m" * 64, items)
    for n in (DATA_FILE, INDEX_FILE, META_FILE):
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes()
    with pytest.raises(FileExistsError):  # 덮어쓰지 않는다
        array_cache(tmp_path / "a", cfg, "m" * 64, items)


def test_cache_open_checks(world, cfg, tmp_path):
    with pytest.raises(CacheMismatchError):  # manifest sha256이 다르다
        LogMelCache(world.cache_dir, cfg, "0" * 64)
    other = load_config()
    other["features"] = dict(other["features"], n_fft=512)
    with pytest.raises(CacheMismatchError):  # 전처리 설정이 다르다
        LogMelCache(world.cache_dir, other, world.manifest.sha256)
    bad = tmp_path / "bad"
    shutil.copytree(world.cache_dir, bad)
    b = bytearray((bad / DATA_FILE).read_bytes())
    b[-1] ^= 1
    (bad / DATA_FILE).write_bytes(bytes(b))
    with pytest.raises(CacheMismatchError):  # 데이터 sha256
        LogMelCache(bad, cfg, world.manifest.sha256)
    shutil.copy(world.cache_dir / DATA_FILE, bad / DATA_FILE)
    (bad / INDEX_FILE).write_text((bad / INDEX_FILE).read_text().replace(",450,", ",449,", 1))
    with pytest.raises(CacheMismatchError):  # 색인 sha256
        LogMelCache(bad, cfg, world.manifest.sha256)


def test_norm_stats_json_roundtrip(world, cfg, tmp_path):
    cache = open_cache(world, cfg)
    st = compute_norm_stats(cache, world.folds[1], world.manifest)
    p = tmp_path / "norm_stats.json"
    p.write_text(json.dumps({"folds": [dict(st.to_dict(), n_val_clips=5, n_test_clips=10)]}))
    assert load_norm_stats(p, 1) == st


# ---------- 원본 WAV로 만든 작은 캐시 (없으면 skip) ----------
def test_real_mini_cache(cfg, real_root, real_manifest, manifest_durations, tmp_path):
    fold = load_folds(cfg, real_manifest)[0]
    tr = real_manifest.clips_of(sorted(fold.train)[:2])[:3]
    va = real_manifest.clips_of(sorted(fold.val)[:1])[:2]
    long_clip = max(manifest_durations, key=manifest_durations.get)
    picks = sorted(set(tr + va + [long_clip]))
    sha = {ln.split("  ")[1][:-4]: ln.split("  ")[0]
           for ln in repo_path("splits/cremad_sha256.txt").read_text().splitlines()}
    fields = {"manifest_sha256": real_manifest.sha256, "selection": {"limit": len(picks), "partial": True, "rule": "테스트"}}
    clips = [(c, real_root / real_manifest.wav_of(c)) for c in picks]
    m1 = build_cache(tmp_path / "a", clips, cfg, sha, fields)
    build_cache(tmp_path / "b", clips, cfg, sha, fields)
    for n in (DATA_FILE, INDEX_FILE, META_FILE):
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes()
    assert m1["n_clips"] == len(picks) and m1["n_truncated"] == 1
    with pytest.raises(CacheMismatchError):  # WAV sha256이 고정 목록과 다르면 멈춘다
        build_cache(tmp_path / "c", clips, cfg, dict(sha, **{picks[0]: "0" * 64}), fields)
    assert not (tmp_path / "c" / META_FILE).exists() and not any((tmp_path / "c").glob("*.tmp"))
    cache = LogMelCache(tmp_path / "a", cfg, real_manifest.sha256)
    assert cache.partial
    cache.verify_clip_stats()
    ids = [c for c in real_manifest.clips_of(fold.train) if c in cache]
    st = compute_norm_stats(cache, fold, real_manifest, ids)
    assert not st.complete
    with pytest.raises(CacheMismatchError):  # 전체 train을 요구하면 캐시에 없는 clip 때문에 멈춘다
        compute_norm_stats(cache, fold, real_manifest)
    ds = CremaLogMelDataset(cfg, fold, "val", real_manifest, cache, st, clip_ids=[c for c in va if c in cache],
                            allow_incomplete_stats=True)
    it = ds[0]
    assert it["x"].shape == (1, 128, 451) and torch.isfinite(it["x"]).all()
    assert (it["x"][:, :, it["n_real"]:] == 0).all()


# ---------- 전체 캐시 (있을 때만) ----------
def test_full_cache_if_present(cfg, real_manifest):
    d = cache_dir(cfg)
    if not (d / META_FILE).is_file():
        pytest.skip(f"전체 캐시가 없다 ({d})")
    cache = LogMelCache(d, cfg, real_manifest.sha256)
    assert not cache.partial and cache.clip_ids == list(real_manifest.clip_ids)
    # 원본에서 확인한 값: 실제 프레임 1,722,342개, 잘린 clip 16개
    assert cache.meta["n_frames_total"] == 1722342 and cache.meta["n_truncated"] == 16
    assert cache.meta["n_used_max"] == cfg["audio"]["max_samples"]
    assert all(r.n_real == N_FRAMES for r in cache.rows if r.truncated)
    stats_path = repo_path(cfg["cache"]["stage1_dir"]) / "norm_stats.json"
    if stats_path.is_file():
        for fold in load_folds(cfg, real_manifest):
            assert load_norm_stats(stats_path, fold.fold_id) == compute_norm_stats(cache, fold, real_manifest)
