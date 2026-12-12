"""WAV 읽기, log-mel, 정규화 전 log-mel 캐시, fold train 정규화 통계.

기준은 docs/design.md 3절이다 (v1에서 가져와 고정한 전처리. 16 kHz, mel 128, hop 160, 451 프레임).

전처리 순서
  1. 16 kHz mono 16-bit WAV를 stdlib wave와 numpy로 읽어 int16 / 32768.0 = float32 파형을 만든다.
     리샘플링, VAD, 공백 제거, 음량과 peak 정규화, 증강은 하지 않는다. 형식이 다르면 오류를 낸다.
  2. max_samples(72,000)를 넘으면 앞에서부터 그만큼만 쓴다. 짧으면 파형을 패딩하지 않는다.
  3. 사용한 파형 길이 L에 대해 log-mel을 계산한다. 정의는 torchaudio.transforms.MelSpectrogram 기본값과 같다
     (주기적 Hann 창, center=True, reflect, power 2.0, HTK mel, 필터 정규화 없음). torchaudio 없이 torch.stft로 구현한다.
  4. 실제 프레임은 log-mel 출력의 프레임 전부다. 잘라내지 않는다. n_real은 출력 배열의 shape[-1]이며
     center=True에서는 L // hop + 1이다 (L = 72,000이면 451).
  5. 실제 프레임을 캐시에 쓴다. 정규화, 패딩, 3채널 복제는 src/dataset.py가 한다.

캐시 (디렉터리 하나)
  logmel.npy  모든 clip의 실제 프레임을 이어 붙인 [전체 프레임 수, n_mels] float32 (little endian, memmap으로 읽는다).
              clip 하나는 행 [row_start, row_start + n_real)이고 전치하면 [n_mels, n_real]이다.
  index.csv   clip별 행 위치, 길이, WAV sha256, 충분통계(값 개수, 평균, 편차 제곱합, min, max). 처리 순서(manifest 순)
  meta.json   전처리 설정과 그 해시, manifest sha256, 데이터와 색인 sha256, 개수, 패키지 버전. 시각은 넣지 않는다
같은 입력이면 세 파일이 바이트 단위로 같다. 읽는 쪽은 설정 해시와 manifest sha256이 현재 것과 다르면 예외를 낸다.
"""
import csv
import hashlib
import io
import json
import math
import os
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from src.config import feature_config, feature_config_hash, json_bytes, sha256_bytes, sha256_file

CACHE_FORMAT = "logmel_real_frames_v2"
DATA_FILE, INDEX_FILE, META_FILE = "logmel.npy", "index.csv", "meta.json"
INDEX_COLUMNS = ("clip_id", "row_start", "n_real", "n_samples", "n_used", "truncated", "wav_sha256", "n_values",
                 "mean", "m2", "min", "max")


class WavFormatError(ValueError):
    """WAV 형식이 설정과 다르다."""


class CacheMismatchError(RuntimeError):
    """캐시가 현재 설정, manifest, 파일 내용과 맞지 않는다."""


class LeakageError(RuntimeError):
    """train이 아닌 clip이 정규화 통계에 들어오려 한다."""


# ---------- WAV ----------
def wav_header(path):
    """(sample rate, 채널 수, sample width, 프레임 수). data chunk는 읽지 않는다."""
    with wave.open(str(path), "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()


def check_format(got, audio, name):
    want = (audio["sample_rate"], audio["channels"], audio["sample_width"])
    if tuple(got) != want:
        raise WavFormatError(f"{name}: 형식 (sr, 채널, sample width) {tuple(got)}가 설정 {want}와 다르다")


def read_wav(path, audio):
    """WAV 하나 -> (float32 파형 [n], 파일 sha256). int16 / int16_scale."""
    b = Path(path).read_bytes()
    with wave.open(io.BytesIO(b)) as w:
        got = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        n = w.getnframes()
        raw = w.readframes(n)
    check_format(got, audio, Path(path).name)
    if len(raw) != n * audio["sample_width"] * audio["channels"]:
        raise WavFormatError(f"{Path(path).name}: data 길이 {len(raw)} 바이트가 헤더 프레임 수 {n}와 맞지 않는다")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(audio["int16_scale"])
    return x, hashlib.sha256(b).hexdigest()


def crop(x, max_samples):
    """앞에서부터 max_samples까지. (사용할 파형, 잘렸는지). 짧으면 그대로 둔다 (패딩하지 않는다)."""
    return x[:max_samples], len(x) > max_samples


# ---------- 프레임 수 ----------
def n_stft_frames(n_used, hop):
    """center=True STFT가 내는 프레임 수 = n_used // hop + 1. 캐시를 쓰기 전에 전체 크기를 정하고 출력과 대조하는 데 쓴다."""
    return n_used // hop + 1


# ---------- mel 필터뱅크 ----------
def hz_to_mel_htk(f):
    return 2595.0 * math.log10(1.0 + f / 700.0)


def mel_to_hz_htk(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def mel_filterbank(n_fft, n_mels, sample_rate, f_min, f_max):
    """HTK mel 삼각 필터 [n_mels, n_fft // 2 + 1] float32. 정규화 없음.

    torchaudio.functional.melscale_fbanks(mel_scale="htk", norm=None)와 같은 계산 순서로 만든다.
    주파수 축은 linspace(0, sample_rate // 2, n_fft // 2 + 1)이다.
    """
    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs, dtype=torch.float32)
    m_pts = torch.linspace(hz_to_mel_htk(f_min), hz_to_mel_htk(f_max), n_mels + 2, dtype=torch.float32)
    f_pts = mel_to_hz_htk(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)          # [n_freqs, n_mels + 2]
    down = (-1.0 * slopes[:, :-2]) / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    fb = torch.max(torch.zeros(1), torch.min(down, up))           # [n_freqs, n_mels]
    return fb.T.contiguous()


# ---------- log-mel ----------
class LogMel:
    """float32 파형 [L] -> 정규화 전 log-mel [n_mels, n_real] (numpy float32). STFT 출력 프레임을 모두 돌려준다."""

    def __init__(self, cfg):
        a, f = cfg["audio"], cfg["features"]
        self.sr, self.n_fft, self.win, self.hop = a["sample_rate"], f["n_fft"], f["win_length"], f["hop_length"]
        self.power, self.mult, self.floor = f["power"], f["log_multiplier"], f["log_floor"]
        self.pad_mode = f["pad_mode"]
        self.window = torch.hann_window(self.win, periodic=True, dtype=torch.float32)
        self.fb = mel_filterbank(self.n_fft, f["n_mels"], self.sr, f["f_min"], f["f_max"])  # [n_mels, n_freqs]
        self._fb_t = self.fb.T.contiguous()                                                # [n_freqs, n_mels]

    def __call__(self, x):
        """n_real = 출력의 shape[1] = L // hop + 1. 프레임을 잘라내지 않는다."""
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 1:
            raise ValueError(f"파형은 1차원이어야 한다: shape {x.shape}")
        if len(x) <= self.n_fft // 2:
            raise ValueError(f"파형 {len(x)} 샘플은 reflect 패딩({self.n_fft // 2})보다 짧다")
        spec = torch.stft(torch.from_numpy(x), n_fft=self.n_fft, hop_length=self.hop, win_length=self.win,
                          window=self.window, center=True, pad_mode=self.pad_mode, normalized=False,
                          onesided=True, return_complex=True)
        p = spec.abs().pow(self.power)                                   # [n_freqs, frames]
        mel = torch.matmul(p.transpose(0, 1), self._fb_t).transpose(0, 1)  # [n_mels, frames]
        out = self.mult * torch.log10(mel.clamp_min(self.floor))
        if out.shape[1] != n_stft_frames(len(x), self.hop):
            raise RuntimeError(f"STFT 프레임 수 {out.shape[1]}가 예상 {n_stft_frames(len(x), self.hop)}와 다르다")
        return out.contiguous().numpy()


# ---------- 충분통계 ----------
@dataclass(frozen=True)
class Moments:
    """값 개수, 평균, 편차 제곱합(m2), min, max. float64."""
    n: int
    mean: float
    m2: float
    min: float
    max: float

    @staticmethod
    def of(arr):
        x = np.asarray(arr, dtype=np.float64).ravel()
        if x.size == 0:
            raise ValueError("빈 배열")
        mu = float(x.mean())
        return Moments(int(x.size), mu, float(np.sum((x - mu) ** 2)), float(x.min()), float(x.max()))

    def merge(self, o):
        """두 묶음을 합친다 (Chan 등의 병렬 공식)."""
        n = self.n + o.n
        d = o.mean - self.mean
        return Moments(n, self.mean + d * o.n / n, self.m2 + o.m2 + d * d * self.n * o.n / n,
                       min(self.min, o.min), max(self.max, o.max))

    @property
    def std(self):
        """모집단 표준편차 (ddof=0)."""
        return math.sqrt(self.m2 / self.n)


def merge_all(moments):
    it = iter(moments)
    acc = next(it, None)
    if acc is None:
        raise ValueError("합칠 통계가 없다")
    for m in it:
        acc = acc.merge(m)
    return acc


# ---------- 캐시 쓰기 ----------
def _num(x):
    return repr(float(x))


class CacheWriter:
    """clip을 순서대로 받아 logmel.npy에 이어 쓴다. 임시 파일에 쓰고 finish에서 이름을 바꾼다."""

    def __init__(self, out_dir, n_mels, total_frames):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        present = [n for n in (DATA_FILE, INDEX_FILE, META_FILE) if (self.out / n).exists()]
        if present:
            raise FileExistsError(f"{self.out}에 이미 캐시 파일이 있다 {present}. 덮어쓰지 않는다")
        self.n_mels, self.total = n_mels, total_frames
        self.tmp = {n: self.out / (n + ".tmp") for n in (DATA_FILE, INDEX_FILE, META_FILE)}
        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            buf, {"descr": "<f4", "fortran_order": False, "shape": (total_frames, n_mels)})
        self.header_len = len(buf.getvalue())
        self.fp = open(self.tmp[DATA_FILE], "wb")
        self.h = hashlib.sha256()
        self._write(buf.getvalue())
        self.rows, self.row = [], 0
        self.acc = None

    def _write(self, b):
        self.fp.write(b)
        self.h.update(b)

    def add(self, clip_id, logmel, n_samples, n_used, truncated, wav_sha256, hop):
        """logmel: [n_mels, n_real] float32. n_real(shape[1])이 n_used // hop + 1과 다르면 예외."""
        if logmel.dtype != np.float32 or logmel.ndim != 2 or logmel.shape[0] != self.n_mels:
            raise ValueError(f"{clip_id}: log-mel 형식 {logmel.dtype} {logmel.shape}")
        n_real = logmel.shape[1]
        if n_real != n_stft_frames(n_used, hop):
            raise ValueError(f"{clip_id}: log-mel 프레임 수 {n_real}가 {n_used} // {hop} + 1과 다르다")
        if not np.isfinite(logmel).all():
            raise ValueError(f"{clip_id}: log-mel에 NaN이나 Inf가 있다")
        if self.row + n_real > self.total:
            raise ValueError(f"{clip_id}: 예정한 전체 프레임 수 {self.total}를 넘는다")
        self._write(np.ascontiguousarray(logmel.T, dtype="<f4").tobytes())
        m = Moments.of(logmel)
        self.acc = m if self.acc is None else self.acc.merge(m)
        self.rows.append([clip_id, self.row, n_real, n_samples, n_used, int(truncated), wav_sha256, m.n,
                          _num(m.mean), _num(m.m2), _num(m.min), _num(m.max)])
        self.row += n_real

    def abort(self):
        self.fp.close()
        for p in self.tmp.values():
            p.unlink(missing_ok=True)

    def finish(self, meta_fields):
        """파일을 닫고 sha256과 개수를 meta에 넣어 쓴 뒤 이름을 바꾼다. meta dict를 돌려준다."""
        self.fp.close()
        if self.row != self.total:
            self.abort()
            raise RuntimeError(f"쓴 프레임 {self.row}가 예정 {self.total}와 다르다")
        size = self.tmp[DATA_FILE].stat().st_size
        if size != self.header_len + self.total * self.n_mels * 4:
            self.abort()
            raise RuntimeError(f"{DATA_FILE} 크기 {size}가 예상과 다르다")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(INDEX_COLUMNS)
        w.writerows(self.rows)
        index_bytes = buf.getvalue().encode("utf-8")
        self.tmp[INDEX_FILE].write_bytes(index_bytes)
        n_used = [r[4] for r in self.rows]
        meta = {
            "note": "정규화 전 log-mel 캐시 (실제 프레임만). src/audio_features.py가 만든다. 시각과 경로는 넣지 않는다",
            "cache_format": CACHE_FORMAT,
            "layout": f"{DATA_FILE}: [전체 실제 프레임 수, n_mels] float32 little endian. clip은 {INDEX_FILE}의 "
                      "행 [row_start, row_start + n_real)이며 전치하면 [n_mels, n_real]. 색인은 처리 순서(manifest 순)",
            **meta_fields,
            "files": {"data": DATA_FILE, "index": INDEX_FILE},
            "data_sha256": self.h.hexdigest(),
            "index_sha256": sha256_bytes(index_bytes),
            "n_clips": len(self.rows),
            "n_frames_total": self.total,
            "n_mels": self.n_mels,
            "n_truncated": sum(r[5] for r in self.rows),
            "n_used_max": max(n_used),
            "n_used_min": min(n_used),
            "describe_all_clips": {
                "note": "캐시에 든 모든 clip의 정규화 전 값 기술 통계. 데이터 감사용이며 정규화에 쓰지 않는다",
                "n_values": self.acc.n, "mean": self.acc.mean, "std": self.acc.std,
                "min": self.acc.min, "max": self.acc.max,
            },
        }
        self.tmp[META_FILE].write_bytes(json_bytes(meta))
        for n in (DATA_FILE, INDEX_FILE, META_FILE):
            os.replace(self.tmp[n], self.out / n)
        return meta


def build_cache(out_dir, clips, cfg, expected_sha256, meta_fields, progress=None):
    """clips: [(clip_id, WAV 절대 경로)] 순서대로 처리한다. expected_sha256: {clip_id: sha256}.

    WAV 헤더로 전체 프레임 수를 먼저 구한 뒤 clip을 하나씩 읽어 이어 쓴다 (한꺼번에 메모리에 올리지 않는다).
    WAV sha256이 기대값과 다르면 멈춘다. meta_fields는 meta.json에 그대로 넣는다.
    """
    a, f = cfg["audio"], cfg["features"]
    hop, max_n = f["hop_length"], a["max_samples"]
    total = 0
    for cid, path in clips:
        sr, ch, sw, n = wav_header(path)
        check_format((sr, ch, sw), a, cid)
        if n <= 0:
            raise WavFormatError(f"{cid}: 0 프레임")
        total += n_stft_frames(min(n, max_n), hop)
    lm = LogMel(cfg)
    fields = {"feature_config": feature_config(cfg), "feature_config_sha256": feature_config_hash(cfg),
              **meta_fields}
    writer = CacheWriter(out_dir, f["n_mels"], total)
    try:
        for i, (cid, path) in enumerate(clips):
            x, digest = read_wav(path, a)
            if cid not in expected_sha256:
                raise CacheMismatchError(f"{cid}: 기대 sha256이 없다")
            if digest != expected_sha256[cid]:
                raise CacheMismatchError(f"{cid}: WAV sha256 {digest}가 고정 목록 {expected_sha256[cid]}와 다르다")
            used, truncated = crop(x, max_n)
            writer.add(cid, lm(used), len(x), len(used), truncated, digest, hop)
            if progress:
                progress(i + 1, len(clips))
    except BaseException:
        writer.abort()
        raise
    return writer.finish(fields)


# ---------- 캐시 읽기 ----------
@dataclass(frozen=True)
class IndexRow:
    clip_id: str
    row_start: int
    n_real: int
    n_samples: int
    n_used: int
    truncated: bool
    wav_sha256: str
    moments: Moments


def _parse_index(text):
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or tuple(rows[0]) != INDEX_COLUMNS:
        raise CacheMismatchError(f"{INDEX_FILE} 열이 {INDEX_COLUMNS}와 다르다")
    out = []
    for r in rows[1:]:
        out.append(IndexRow(r[0], int(r[1]), int(r[2]), int(r[3]), int(r[4]), r[5] == "1", r[6],
                            Moments(int(r[7]), float(r[8]), float(r[9]), float(r[10]), float(r[11]))))
    return out


class LogMelCache:
    """정규화 전 log-mel 캐시 읽기. get(clip_id) -> [n_mels, n_real] float32.

    data_verified는 verify_data=True로 열어 logmel.npy의 sha256이 meta와 일치했을 때만 True다.
    """

    def __init__(self, cache_dir, cfg, manifest_sha256, verify_data=True):
        self.dir = Path(cache_dir)
        meta_path = self.dir / META_FILE
        if not meta_path.is_file():
            raise FileNotFoundError(f"캐시 meta가 없다: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        want_hash = feature_config_hash(cfg)
        problems = []
        if self.meta.get("cache_format") != CACHE_FORMAT:
            problems.append(f"cache_format {self.meta.get('cache_format')} != {CACHE_FORMAT}")
        if self.meta.get("feature_config_sha256") != want_hash:
            problems.append("전처리 설정 해시가 현재 설정과 다르다")
        if self.meta.get("manifest_sha256") != manifest_sha256:
            problems.append("manifest sha256이 현재 manifest와 다르다")
        if problems:
            raise CacheMismatchError(f"{self.dir}: " + "; ".join(problems) + ". 캐시를 다시 만들어야 한다")
        index_bytes = (self.dir / INDEX_FILE).read_bytes()
        if sha256_bytes(index_bytes) != self.meta["index_sha256"]:
            raise CacheMismatchError(f"{INDEX_FILE} sha256이 meta와 다르다")
        if verify_data and sha256_file(self.dir / DATA_FILE) != self.meta["data_sha256"]:
            raise CacheMismatchError(f"{DATA_FILE} sha256이 meta와 다르다")
        self.data_verified = bool(verify_data)
        self.rows = _parse_index(index_bytes.decode("utf-8"))
        self.by_id = {r.clip_id: r for r in self.rows}
        f = cfg["features"]
        self.n_mels, self.n_frames, self.hop = f["n_mels"], f["n_frames"], f["hop_length"]
        self.feature_config_sha256 = want_hash
        self.manifest_sha256 = manifest_sha256
        self.data_sha256 = self.meta["data_sha256"]
        self.partial = bool(self.meta.get("selection", {}).get("partial", False))
        self._check_index()
        self._mm = None

    def _check_index(self):
        pos = 0
        for r in self.rows:
            if r.row_start != pos or r.n_real != n_stft_frames(r.n_used, self.hop) or r.n_real > self.n_frames:
                raise CacheMismatchError(f"{r.clip_id}: 색인 행 위치나 프레임 수(n_used // hop + 1, 최대 n_frames)가 "
                                         "맞지 않는다")
            if r.moments.n != r.n_real * self.n_mels:
                raise CacheMismatchError(f"{r.clip_id}: 값 개수가 n_real * n_mels와 다르다")
            pos += r.n_real
        if len(self.by_id) != len(self.rows) or len(self.rows) != self.meta["n_clips"] \
                or pos != self.meta["n_frames_total"]:
            raise CacheMismatchError("색인의 clip 수나 전체 프레임 수가 meta와 다르다")

    def __getstate__(self):  # DataLoader worker로 넘길 때 memmap을 복사하지 않는다
        d = dict(self.__dict__)
        d["_mm"] = None
        return d

    def _data(self):
        if self._mm is None:
            mm = np.load(self.dir / DATA_FILE, mmap_mode="r")
            if mm.dtype != np.dtype("<f4") or mm.shape != (self.meta["n_frames_total"], self.n_mels):
                raise CacheMismatchError(f"{DATA_FILE} 형식 {mm.dtype} {mm.shape}가 meta와 다르다")
            self._mm = mm
        return self._mm

    def __contains__(self, clip_id):
        return clip_id in self.by_id

    def __len__(self):
        return len(self.rows)

    @property
    def clip_ids(self):
        return [r.clip_id for r in self.rows]

    def row(self, clip_id):
        if clip_id not in self.by_id:
            raise KeyError(f"캐시에 없는 clip: {clip_id}")
        return self.by_id[clip_id]

    def get(self, clip_id):
        """정규화 전 log-mel [n_mels, n_real] float32 (복사본)."""
        r = self.row(clip_id)
        return np.ascontiguousarray(self._data()[r.row_start:r.row_start + r.n_real].T)

    def verify_clip_stats(self, rtol=1e-12):
        """색인의 clip별 충분통계를 데이터에서 다시 계산해 대조한다. 다르면 예외."""
        for r in self.rows:
            m = Moments.of(self.get(r.clip_id))
            ok = (m.n == r.moments.n and m.min == r.moments.min and m.max == r.moments.max
                  and math.isclose(m.mean, r.moments.mean, rel_tol=rtol, abs_tol=1e-12)
                  and math.isclose(m.m2, r.moments.m2, rel_tol=rtol, abs_tol=1e-12))
            if not ok:
                raise CacheMismatchError(f"{r.clip_id}: 색인 통계가 데이터와 다르다")


# ---------- fold train 정규화 통계 ----------
def clip_list_sha256(clip_ids):
    """정렬한 clip_id를 줄바꿈으로 이어 쓴 UTF-8 바이트(끝 줄바꿈 포함)의 sha256."""
    return sha256_bytes(("\n".join(sorted(clip_ids)) + "\n").encode("utf-8"))


@dataclass(frozen=True)
class NormStats:
    """fold train 실제 프레임의 전역 scalar 평균과 표준편차(ddof=0)."""
    fold_id: int
    mean: float
    std: float
    n_clips: int
    n_real_frames: int
    n_values: int
    n_pad_frames: int
    raw_min: float
    raw_max: float
    clip_list_sha256: str
    complete: bool               # 계산에 쓴 clip이 그 fold의 train clip 전체인가 (--limit 캐시면 false)
    n_train_clips_in_fold: int
    feature_config_sha256: str
    manifest_sha256: str
    cache_data_sha256: str
    # E3-L (src/level_norm.py). none이면 파일에 쓰지 않고 없으면 none, None으로 읽는다 (v2 통계 파일은 바이트 그대로)
    normalization_level: str = "none"
    level_settings_sha256: str = None

    def to_dict(self):
        d = asdict(self)
        if self.normalization_level == "none" and self.level_settings_sha256 is None:
            del d["normalization_level"], d["level_settings_sha256"]
        return d

    @staticmethod
    def from_dict(d):
        """다른 키(참고용 val, test clip 수 등)는 무시한다. E3-L의 두 키는 없으면 기본값이다."""
        opt = ("normalization_level", "level_settings_sha256")
        return NormStats(**{k: d[k] for k in NormStats.__dataclass_fields__ if k not in opt or k in d})


def compute_norm_stats(cache, fold, manifest, clip_ids=None, moments_of=None):
    """fold의 train clip 실제 프레임으로 전역 평균과 표준편차를 계산한다.

    clip_ids가 None이면 그 fold의 train clip 전체를 쓴다. 들어온 clip 가운데 하나라도 manifest에 없거나
    fold의 train 화자가 아니면 예외를 낸다 (val, test clip은 LeakageError). 패딩 프레임은 캐시에 없으므로 들어가지 않는다.
    실제 오디오에서 나온 -100 dB(로그 바닥값) 프레임은 실제 프레임이므로 들어간다.
    clip별 (개수, 평균, 편차 제곱합)을 clip_id 순으로 float64에서 합친다.
    moments_of(clip_id)를 주면 clip별 충분통계를 색인 대신 그 함수에서 받는다 (E3-L, src/level_norm.py). None이면 v2 그대로다.
    fold: fold_id, train(화자 집합), role_of(화자). manifest: speaker_of(clip), clips_of(화자 집합), sha256.
    """
    train_all = manifest.clips_of(fold.train)
    ids = list(train_all if clip_ids is None else clip_ids)
    if not ids:
        raise ValueError(f"fold {fold.fold_id}: 통계를 계산할 clip이 없다")
    if len(set(ids)) != len(ids):
        raise ValueError(f"fold {fold.fold_id}: clip 목록에 중복이 있다")
    bad = [(c, fold.role_of(manifest.speaker_of(c))) for c in ids if manifest.speaker_of(c) not in fold.train]
    if bad:
        raise LeakageError(f"fold {fold.fold_id}: train이 아닌 clip {len(bad)}개가 통계에 들어오려 한다 "
                           f"(예: {bad[:3]})")
    held = [c for c in ids if c in getattr(manifest, "held_out", ())]
    if held:
        raise LeakageError(f"fold {fold.fold_id}: E1 평가 문장 clip {len(held)}개가 통계에 들어오려 한다 (예: {held[:3]})")
    if manifest.sha256 != cache.manifest_sha256:
        raise CacheMismatchError("manifest와 캐시의 manifest sha256이 다르다")
    missing = [c for c in ids if c not in cache]
    if missing:
        raise CacheMismatchError(f"fold {fold.fold_id}: 캐시에 없는 clip {len(missing)}개 (예: {missing[:3]})")
    ids = sorted(ids)
    rows = [cache.row(c) for c in ids]
    m = merge_all(r.moments if moments_of is None else moments_of(r.clip_id) for r in rows)
    std = m.std
    if not (math.isfinite(m.mean) and math.isfinite(std) and std > 0):
        raise ValueError(f"fold {fold.fold_id}: 통계가 비정상이다 (평균 {m.mean}, 표준편차 {std})")
    n_real = sum(r.n_real for r in rows)
    return NormStats(
        fold_id=fold.fold_id, mean=m.mean, std=std, n_clips=len(ids), n_real_frames=n_real, n_values=m.n,
        n_pad_frames=len(ids) * cache.n_frames - n_real, raw_min=m.min, raw_max=m.max,
        clip_list_sha256=clip_list_sha256(ids), complete=set(ids) == set(train_all),
        n_train_clips_in_fold=len(train_all), feature_config_sha256=cache.feature_config_sha256,
        manifest_sha256=cache.manifest_sha256, cache_data_sha256=cache.data_sha256)


def load_norm_stats(path, fold_id):
    """scripts/compute_norm_stats.py가 쓴 norm_stats.json에서 fold 하나."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    hits = [f for f in d["folds"] if f["fold_id"] == fold_id]
    if len(hits) != 1:
        raise KeyError(f"{path}에 fold {fold_id}가 {len(hits)}개 있다")
    return NormStats.from_dict(hits[0])


__all__ = ["CACHE_FORMAT", "CacheMismatchError", "CacheWriter", "LeakageError", "LogMel", "LogMelCache", "Moments",
           "NormStats", "WavFormatError", "build_cache", "clip_list_sha256", "compute_norm_stats",
           "crop", "load_norm_stats", "mel_filterbank", "merge_all", "n_stft_frames", "read_wav",
           "wav_header"]
