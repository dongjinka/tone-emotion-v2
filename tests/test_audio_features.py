"""A. WAV 읽기, log-mel, 필터뱅크, 실제 프레임 수."""
import hashlib
import math
import wave

import numpy as np
import pytest
import torch

from src.audio_features import (LogMel, Moments, WavFormatError, crop, hz_to_mel_htk, mel_filterbank, mel_to_hz_htk,
                                merge_all, n_stft_frames, read_wav, wav_header)
from src.config import repo_path

SR = 16000


def sine(f0, n, amp=0.5):
    return (amp * np.sin(2 * np.pi * f0 * np.arange(n) / SR)).astype(np.float32)


def noise(n, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, n).astype(np.float32)


def power_bound_db(cfg, peak=1.0):
    """|x| <= peak일 때 mel 값의 상한. mel <= sum_k |X_k|^2 <= n_fft * sum(w^2) * peak^2 (필터 가중치 <= 1)."""
    w = torch.hann_window(cfg["features"]["win_length"], periodic=True, dtype=torch.float64)
    return 10 * math.log10(cfg["features"]["n_fft"] * float((w ** 2).sum()) * peak ** 2)


# ---------- 필터뱅크 ----------
def test_filterbank_shape_no_empty(cfg):
    f = cfg["features"]
    fb = mel_filterbank(f["n_fft"], f["n_mels"], cfg["audio"]["sample_rate"], f["f_min"], f["f_max"])
    assert fb.shape == (128, 513) and fb.dtype == torch.float32
    assert (fb >= 0).all() and float(fb.max()) <= 1.0
    assert [i for i in range(128) if float(fb[i].max()) == 0.0] == []


def test_filterbank_nfft400_empty_rows(cfg):
    """같은 코드에 n_fft 400을 넣으면 빈 필터가 정확히 0, 3, 6, 13번이다 (Decision Log 7절의 전제)."""
    f = cfg["features"]
    fb = mel_filterbank(400, f["n_mels"], cfg["audio"]["sample_rate"], f["f_min"], f["f_max"])
    assert fb.shape == (128, 201)
    assert [i for i in range(128) if float(fb[i].max()) == 0.0] == [0, 3, 6, 13]


def test_filterbank_matches_htk_triangles(cfg):
    """float64로 따로 계산한 HTK 삼각 필터(정규화 없음)와 같다."""
    f = cfg["features"]
    n_fft, n_mels = f["n_fft"], f["n_mels"]
    fb = mel_filterbank(n_fft, n_mels, SR, f["f_min"], f["f_max"]).double().numpy()
    freqs = np.linspace(0, SR / 2, n_fft // 2 + 1)
    m = np.linspace(2595 * np.log10(1 + f["f_min"] / 700), 2595 * np.log10(1 + f["f_max"] / 700), n_mels + 2)
    hz = 700 * (10 ** (m / 2595) - 1)
    ref = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, c, hi = hz[i], hz[i + 1], hz[i + 2]
        ref[i] = np.maximum(0, np.minimum((freqs - lo) / (c - lo), (hi - freqs) / (hi - c)))
    np.testing.assert_allclose(fb, ref, atol=1e-4)
    assert hz_to_mel_htk(700.0) == pytest.approx(2595 * math.log10(2))
    assert mel_to_hz_htk(hz_to_mel_htk(1234.5)) == pytest.approx(1234.5)


# ---------- log-mel ----------
@pytest.mark.parametrize("kind,n", [("sine", 36000), ("noise", 16001), ("noise", 72000), ("silence", 8000)])
def test_logmel_shape_finite_range(cfg, kind, n):
    x = {"sine": lambda: sine(1000, n), "noise": lambda: noise(n), "silence": lambda: np.zeros(n, np.float32)}[kind]()
    m = LogMel(cfg)(x)
    assert m.shape == (128, n // 160 + 1) and m.dtype == np.float32
    assert np.isfinite(m).all()
    floor_db = cfg["features"]["log_multiplier"] * math.log10(cfg["features"]["log_floor"])
    assert m.min() >= floor_db - 1e-4
    assert m.max() <= power_bound_db(cfg, float(np.abs(x).max()) if x.any() else 1.0) + 1e-3
    if kind == "silence":
        assert (m == np.float32(-100.0)).all()
    else:
        assert m.max() > 0


@pytest.mark.parametrize("f0", [250, 1000, 2000, 4000, 7000])
def test_sine_peak_mel_bin(cfg, f0):
    """순음의 시간 평균 log-mel 최대 bin이 HTK 눈금에서 그 주파수를 중심으로 하는 필터 (반올림 차이 1 bin 허용)."""
    f = cfg["features"]
    m = LogMel(cfg)(sine(f0, 36000))
    step = hz_to_mel_htk(f["f_max"]) / (f["n_mels"] + 1)
    expected = round(hz_to_mel_htk(f0) / step) - 1
    assert abs(int(np.argmax(m.mean(axis=1))) - expected) <= 1


@pytest.mark.parametrize("n", [513, 1600, 16000, 16001, 35999, 71999, 72000])
def test_logmel_frames_equal_torch_stft(cfg, n):
    """실제 프레임 수는 같은 파라미터로 직접 부른 torch.stft의 프레임 수와 같다 (L % 160 == 0 포함)."""
    f = cfg["features"]
    spec = torch.stft(torch.from_numpy(noise(n, seed=n)), n_fft=f["n_fft"], hop_length=f["hop_length"],
                      win_length=f["win_length"], window=torch.hann_window(f["win_length"], periodic=True),
                      center=True, pad_mode="reflect", onesided=True, return_complex=True)
    assert LogMel(cfg)(noise(n, seed=n)).shape[1] == spec.shape[1] == n_stft_frames(n, f["hop_length"])


def numpy_reference_logmel(x, cfg):
    """torch 없이 float64로 따로 계산한 정의: reflect 패딩 n_fft // 2, 주기적 Hann(win)을 n_fft 가운데에 둠,
    rfft 파워, HTK 삼각 필터(정규화 없음), 10 * log10(max(mel, 1e-10)), 프레임 L // hop + 1개 전부."""
    f = cfg["features"]
    n_fft, win, hop, n_mels = f["n_fft"], f["win_length"], f["hop_length"], f["n_mels"]
    w = np.zeros(n_fft)
    left = (n_fft - win) // 2
    w[left:left + win] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win) / win)
    xp = np.pad(x.astype(np.float64), (n_fft // 2, n_fft // 2), mode="reflect")
    frames = np.stack([xp[i * hop:i * hop + n_fft] * w for i in range(len(x) // hop + 1)])
    p = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    freqs = np.linspace(0, SR / 2, n_fft // 2 + 1)
    hz = 700 * (10 ** (np.linspace(0, 2595 * np.log10(1 + f["f_max"] / 700), n_mels + 2) / 2595) - 1)
    fb = np.stack([np.maximum(0, np.minimum((freqs - hz[i]) / (hz[i + 1] - hz[i]), (hz[i + 2] - freqs) / (hz[i + 2] - hz[i + 1])))
                   for i in range(n_mels)])
    return (10 * np.log10(np.maximum(p @ fb.T, 1e-10))).T


@pytest.mark.parametrize("n", [16000, 16001, 35999])
def test_logmel_matches_numpy_reference(cfg, n):
    """대칭 Hann 창(약 0.3 dB 차이)이나 다른 패딩 방식(수 dB 차이)이면 실패한다."""
    rng = np.random.default_rng(n)
    x = (rng.uniform(-1, 1, n) * np.linspace(0.01, 1, n)).astype(np.float32)
    got, ref = LogMel(cfg)(x), numpy_reference_logmel(x, cfg)
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 5e-3


# ---------- 길이 ----------
@pytest.mark.parametrize("n,n_used,truncated,n_real", [
    (513, 513, False, 4),
    (1000, 1000, False, 7),
    (1600, 1600, False, 11),
    (16000, 16000, False, 101),
    (35999, 35999, False, 225),
    (71999, 71999, False, 450),
    (72000, 72000, False, 451),
    (72001, 72000, True, 451),         # 앞 72,000 샘플만 쓴다
    (80000, 72000, True, 451),
])
def test_crop_and_frame_counts(cfg, n, n_used, truncated, n_real):
    x = noise(n, seed=1)
    used, cut = crop(x, cfg["audio"]["max_samples"])
    assert len(used) == n_used and cut is truncated
    np.testing.assert_array_equal(used, x[:n_used])  # 앞에서부터 자른다. 짧으면 패딩하지 않는다
    assert n_stft_frames(n_used, 160) == n_real
    assert LogMel(cfg)(used).shape == (128, n_real)
    assert n_real <= cfg["features"]["n_frames"]


def test_too_short_raises(cfg):
    with pytest.raises(ValueError):
        LogMel(cfg)(noise(512))


# ---------- WAV ----------
def write_wav(path, x_int16, sr=SR, ch=1, sw=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(x_int16.tobytes())


def test_read_wav_synthetic(tmp_path, cfg):
    xi = np.array([0, 1, -1, 32767, -32768, 1234, -4321], dtype="<i2")
    p = tmp_path / "a.wav"
    write_wav(p, xi)
    x, digest = read_wav(p, cfg["audio"])
    assert x.dtype == np.float32
    np.testing.assert_array_equal(x, xi.astype(np.float64) / 32768.0)
    assert digest == hashlib.sha256(p.read_bytes()).hexdigest()
    assert wav_header(p) == (SR, 1, 2, len(xi))


@pytest.mark.parametrize("sr,ch,sw", [(8000, 1, 2), (SR, 2, 2), (SR, 1, 1)])
def test_read_wav_wrong_format(tmp_path, cfg, sr, ch, sw):
    p = tmp_path / "bad.wav"
    data = np.zeros(100 * ch, dtype="<i2" if sw == 2 else "u1")
    write_wav(p, data, sr=sr, ch=ch, sw=sw)
    with pytest.raises(WavFormatError):
        read_wav(p, cfg["audio"])


# ---------- 충분통계 ----------
def test_moments_merge_matches_direct():
    rng = np.random.default_rng(3)
    parts = [rng.normal(rng.uniform(-80, 10), rng.uniform(1, 20), size=(128, rng.integers(1, 451))).astype(np.float32)
             for _ in range(20)]
    m = merge_all(Moments.of(p) for p in parts)
    allv = np.concatenate([p.ravel() for p in parts]).astype(np.float64)
    assert m.n == allv.size
    assert m.mean == pytest.approx(allv.mean(), rel=1e-12)
    assert m.std == pytest.approx(allv.std(ddof=0), rel=1e-12)
    assert (m.min, m.max) == (allv.min(), allv.max())


# ---------- 원본 WAV (없으면 skip) ----------
def test_real_wav_clips(cfg, real_root, real_manifest, manifest_durations):
    sha = dict(line.split("  ")[::-1] for line in repo_path("splits/cremad_sha256.txt").read_text().splitlines())
    long_clip = max(manifest_durations, key=manifest_durations.get)
    picks = list(real_manifest.clip_ids[:3]) + [long_clip]
    lm = LogMel(cfg)
    for c in picks:
        p = real_root / real_manifest.wav_of(c)
        x, digest = read_wav(p, cfg["audio"])
        assert digest == sha[f"{c}.wav"]
        assert len(x) == wav_header(p)[3] and np.abs(x).max() <= 1.0
        used, cut = crop(x, cfg["audio"]["max_samples"])
        m = lm(used)
        assert m.shape == (128, len(used) // 160 + 1) and np.isfinite(m).all()
        assert -100.0 <= m.min() and m.max() <= power_bound_db(cfg)
        if c == long_clip:
            assert manifest_durations[c] > 4.5 and cut and len(used) == 72000 and m.shape[1] == 451
        else:
            assert not cut
