"""E3-T(docs/design.md 14.4절) AST 입력: Kaldi 방식 fbank, 정규화 전 fbank 캐시, 고정 정규화, Dataset.

설정의 input.kind가 ast_fbank일 때만 쓴다. log-mel 경로(src/audio_features.py, src/dataset.py, src/meld.py)는 바꾸지 않는다.

fbank (fbank 클래스 Fbank)
  고정 revision의 ASTFeatureExtractor가 torchaudio 없이 쓰는 numpy 경로와 같은 함수와 값이다 (transformers.audio_utils의
  window_function, mel_filter_bank, spectrogram). 16 kHz 파형(앞에서부터 audio.max_samples)에서 창 400 샘플(25 ms, 대칭 Hann),
  이동 160 샘플(10 ms), FFT 512, 프레임마다 DC 제거와 pre-emphasis 0.97, 파워 스펙트럼, Kaldi mel 128 bin(20 Hz ~ 8 kHz,
  mel 축에서 삼각형), 바닥값 float32 eps, 자연 로그. 프레임은 snip_edges 규칙이라 1 + (n - 400) // 160개다
  (72,000 샘플이면 448). dither는 쓰지 않는다. 파형에 2^15를 곱하지 않는다 (추출기와 같다).
  mel 필터 128개 가운데 저주파 필터 하나(index 3)는 FFT bin을 하나도 덮지 않아 값이 모두 0이다. 이 채널은 늘 log(eps)
  = -15.9424다. torchaudio.compliance.kaldi.fbank(사전학습 때 쓴 함수)도 같은 필터를 만들므로 사전학습 입력과 같다.
  transformers가 내는 경고("At least one mel filter has all zero values")는 이 사실이라 막고, 0인 필터 번호를 캐시 meta에 남긴다.
캐시 (AstCacheWriter, AstFbankCache)
  log-mel 캐시와 같은 세 파일 형식(src/audio_features.py의 CacheWriter, 색인 열, sha256, 덮어쓰지 않음)이다. 차이는
  cache_format(CACHE_FORMAT), 프레임 수 규칙(Kaldi), 전처리 설정 해시(src.config.feature_config가 audio와 ast_fbank 절을 쓴다).
  정규화 전 fbank의 실제 프레임만 넣는다.
정규화 (make_ast_input, FixedNorm)
  fold 통계가 없다. AudioSet 상수로 ASTFeatureExtractor와 같은 순서와 dtype으로 계산한다. 정규화 전 fbank [n_real, 128]를
  max_length(512) 프레임까지 padding_value(0)로 채운 뒤 float32 배열 전체에 (x - mean) / (std * 2)를 한다 (mean, std는
  파이썬 float, numpy 2의 규칙으로 결과가 float32). 패딩 칸 값은 0.467032다. 결과는 추출기 출력과 비트 단위로 같다
  (tests/test_ast.py). FixedNorm은 학습과 평가 코드가 읽는 통계 자리(fold_id, mean, std, 캐시와 manifest sha256)에 이 상수를
  둔다. clip 목록 sha256은 None이다 (어떤 clip으로도 계산하지 않았다).
Dataset (CremaAstDataset, MeldAstDataset)
  log-mel Dataset의 누수 검사(역할 화자, E1 평가 문장, test에 soft label 금지, 캐시 데이터 sha256 확인)를 그대로 물려받고
  입력만 바꾼다. 항목의 키와 x 배치는 log-mel과 같다: x [1, 128(mel), 512(시간)] float32. SpecAugment(src/augment.py)를
  그대로 쓰기 위해서다 (주파수 마스크는 mel 축, 시간 마스크는 [0, n_real) 프레임). AST가 받는 [시간, mel] 배치로는 모델
  (src/models_ast.py)이 바꾼다.
"""
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.audio_features import (DATA_FILE, INDEX_FILE, META_FILE, CacheMismatchError, CacheWriter, LogMelCache,
                                Moments, WavFormatError, _num, _parse_index, check_format, crop, read_wav, wav_header)
from src.config import feature_config, feature_config_hash, repo_path, sha256_bytes, sha256_file
from src.dataset import CremaLogMelDataset
from src.meld import MeldLogMelDataset

INPUT_KIND = "ast_fbank"
CACHE_FORMAT = "ast_fbank_real_frames_v1"
ZERO_FILTER_WARNING = "At least one mel filter has all zero values"
# 지원하는 정의. ast_fbank 절의 값이 이것과 다르면 ValueError (설정이 실제 계산과 다른 말을 하지 않게)
SUPPORTED = {
    "num_mel_bins": 128, "frame_length": 400, "hop_length": 160, "fft_length": 512, "window": "hann_symmetric",
    "preemphasis": 0.97, "remove_dc_offset": True, "power": 2.0, "mel_scale": "kaldi", "min_frequency": 20.0,
    "max_frequency": 8000.0, "mel_floor": 1.192092955078125e-07, "log": "natural", "snip_edges": True, "dither": 0.0,
    "max_length": 512, "padding_value": 0.0, "mean": -4.2677393, "std": 4.5689974,
}
# 캐시 내용을 정하는 함수. 소스 sha256을 캐시 meta(feature_code_sha256)에 남긴다 (scripts/eval_ravdess.py가 학습 커밋과 대조)
FEATURE_CODE = {
    "src/input_ast.py": ("ast_settings", "n_kaldi_frames", "Fbank", "AstCacheWriter", "build_ast_cache"),
    "src/audio_features.py": ("crop", "Moments", "CacheWriter", "_num"),
    "src/config.py": ("feature_config", "feature_config_hash", "canonical_json", "json_bytes"),
    "scripts/build_ravdess_cache.py": ("ratio", "to_target_rate", "read_clip"),
    "scripts/build_ravdess_list.py": ("target_length", "read_source", "mono_int16"),
}
# E3-T 추론 결과를 정하는 함수 (scripts/eval_ravdess.py의 INFERENCE_CODE에 더한다. None은 파일 전체)
INFERENCE_CODE = {
    "src/models_ast.py": None,
    "src/input_ast.py": ("ast_settings", "check_preprocessor_config", "make_ast_input", "AstFbankCache", "FixedNorm",
                         "fixed_norm", "_check_parts", "MeldAstDataset", "open_eval_cache", "fold_norms"),
}
# 고정 revision의 preprocessor_config.json과 같아야 하는 값 (설정 키: 파일 키)
PREPROCESSOR_KEYS = {"num_mel_bins": "num_mel_bins", "mean": "mean", "std": "std", "padding_value": "padding_value"}


def input_kind(cfg):
    """input.kind (없으면 logmel)."""
    return (cfg.get("input") or {}).get("kind", "logmel")


def is_ast(cfg):
    return input_kind(cfg) == INPUT_KIND


def ast_settings(cfg):
    """ast_fbank 절의 값 검사. 어기면 ValueError. 검사한 dict를 돌려준다."""
    s = cfg.get("ast_fbank")
    if not isinstance(s, dict):
        raise ValueError("input.kind가 ast_fbank이면 ast_fbank 절이 있어야 한다")
    if set(s) != set(SUPPORTED):
        raise ValueError(f"ast_fbank 절의 키 {sorted(s)}가 {sorted(SUPPORTED)}와 다르다")
    bad = [k for k, v in SUPPORTED.items() if type(s[k]) is not type(v) or s[k] != v]
    a = cfg["audio"]
    if a["sample_rate"] != 16000 or a["channels"] != 1:
        bad.append("audio.sample_rate 16000, channels 1")
    if s["max_frequency"] != a["sample_rate"] / 2:
        bad.append("max_frequency = sample_rate / 2")
    if n_kaldi_frames(a["max_samples"], s["frame_length"], s["hop_length"]) > s["max_length"]:
        bad.append("audio.max_samples의 프레임 수 <= max_length")
    if bad:
        raise ValueError(f"ast_fbank 설정이 지원하는 정의와 다르다: {bad}")
    return dict(s)


def n_kaldi_frames(n, frame_length, hop):
    """snip_edges 프레임 수 1 + (n - frame_length) // hop. n < frame_length면 0."""
    return 0 if n < frame_length else 1 + (n - frame_length) // hop


def check_preprocessor_config(cfg, path):
    """고정 revision의 preprocessor_config.json 값이 ast_fbank 절, audio.sample_rate와 같은지. 다르면 ValueError."""
    s, p = ast_settings(cfg), json.loads(Path(path).read_text(encoding="utf-8"))
    want = {f: s[k] for k, f in PREPROCESSOR_KEYS.items()}
    want.update({"sampling_rate": cfg["audio"]["sample_rate"], "do_normalize": True,
                 "feature_extractor_type": "ASTFeatureExtractor"})
    bad = {k: (p.get(k), v) for k, v in want.items() if p.get(k) != v}
    if bad:
        raise ValueError(f"{path}: preprocessor 설정이 ast_fbank 절과 다르다 (파일, 설정): {bad}")
    return p


# ---------- fbank ----------
class Fbank:
    """16 kHz float32 파형 [n] -> 정규화 전 fbank [n_frames, num_mel_bins] float32 (ASTFeatureExtractor numpy 경로)."""

    def __init__(self, cfg):
        from transformers.audio_utils import mel_filter_bank, window_function
        s = ast_settings(cfg)
        self.s, self.sr = s, cfg["audio"]["sample_rate"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.mel_filters = mel_filter_bank(
                num_frequency_bins=s["fft_length"] // 2 + 1, num_mel_filters=s["num_mel_bins"],
                min_frequency=s["min_frequency"], max_frequency=s["max_frequency"], sampling_rate=self.sr, norm=None,
                mel_scale=s["mel_scale"], triangularize_in_mel_space=True)
        other = [str(w.message) for w in caught if ZERO_FILTER_WARNING not in str(w.message)]
        for msg in other:  # 알려진 경고 말고는 그대로 다시 낸다
            warnings.warn(msg, stacklevel=2)
        self.zero_filters = [int(i) for i in np.flatnonzero(~self.mel_filters.any(axis=0))]
        self.window = window_function(s["frame_length"], "hann", periodic=False)

    def frames(self, n):
        return n_kaldi_frames(n, self.s["frame_length"], self.s["hop_length"])

    def __call__(self, waveform):
        from transformers.audio_utils import spectrogram
        s = self.s
        x = np.asarray(waveform)
        if x.ndim != 1 or x.dtype != np.float32:
            raise ValueError(f"파형은 1차원 float32여야 한다: {x.dtype} {x.shape}")
        if len(x) < s["frame_length"]:
            raise ValueError(f"파형 {len(x)} 샘플이 창 {s['frame_length']}보다 짧다")
        out = spectrogram(x, self.window, frame_length=s["frame_length"], hop_length=s["hop_length"],
                          fft_length=s["fft_length"], power=s["power"], center=False, preemphasis=s["preemphasis"],
                          mel_filters=self.mel_filters, log_mel="log", mel_floor=s["mel_floor"],
                          remove_dc_offset=s["remove_dc_offset"]).T
        if out.dtype != np.float32 or out.shape != (self.frames(len(x)), s["num_mel_bins"]):
            raise RuntimeError(f"fbank 형식 {out.dtype} {out.shape}가 예상과 다르다")
        if not np.isfinite(out).all():
            raise ValueError("fbank에 NaN이나 Inf가 있다")
        return np.ascontiguousarray(out)


def make_ast_input(raw, mean, std, max_length, padding_value):
    """정규화 전 fbank [n_mels, n_real] (캐시 get의 배치) -> 모델 입력 [1, n_mels, max_length] float32 tensor.

    ASTFeatureExtractor와 같은 순서와 dtype이다: [시간, mel] float32 배열을 max_length까지 padding_value로 채운 뒤
    (x - mean) / (std * 2). mean, std는 파이썬 float.
    """
    n_mels, n_real = raw.shape
    if raw.dtype != np.float32:
        raise ValueError(f"fbank dtype {raw.dtype} (float32여야 한다)")
    if not 1 <= n_real <= max_length:
        raise ValueError(f"실제 프레임 {n_real}가 1~{max_length} 밖이다")
    buf = np.full((max_length, n_mels), padding_value, dtype=np.float32)
    buf[:n_real] = raw.T
    out = (buf - mean) / (std * 2)
    if out.dtype != np.float32:
        raise RuntimeError(f"정규화 결과 dtype {out.dtype} (float32여야 한다)")
    return torch.from_numpy(np.ascontiguousarray(out.T)).unsqueeze(0)


# ---------- 캐시 쓰기와 만들기 ----------
class AstCacheWriter(CacheWriter):
    """CacheWriter와 같은 파일 형식. 프레임 수만 Kaldi 규칙으로 대조한다."""

    def __init__(self, out_dir, n_mels, total_frames, frame_length, hop):
        super().__init__(out_dir, n_mels, total_frames)
        self.frame_length, self.hop = frame_length, hop

    def add(self, clip_id, fbank_t, n_samples, n_used, truncated, wav_sha256):
        """fbank_t: [n_mels, n_real] float32 (Fbank 출력의 전치). n_real이 1 + (n_used - 400) // 160과 다르면 예외."""
        if fbank_t.dtype != np.float32 or fbank_t.ndim != 2 or fbank_t.shape[0] != self.n_mels:
            raise ValueError(f"{clip_id}: fbank 형식 {fbank_t.dtype} {fbank_t.shape}")
        n_real = fbank_t.shape[1]
        if n_real < 1 or n_real != n_kaldi_frames(n_used, self.frame_length, self.hop):
            raise ValueError(f"{clip_id}: fbank 프레임 수 {n_real}가 1 + ({n_used} - {self.frame_length}) // "
                             f"{self.hop}와 다르다")
        if not np.isfinite(fbank_t).all():
            raise ValueError(f"{clip_id}: fbank에 NaN이나 Inf가 있다")
        if self.row + n_real > self.total:
            raise ValueError(f"{clip_id}: 예정한 전체 프레임 수 {self.total}를 넘는다")
        self._write(np.ascontiguousarray(fbank_t.T, dtype="<f4").tobytes())
        m = Moments.of(fbank_t)
        self.acc = m if self.acc is None else self.acc.merge(m)
        self.rows.append([clip_id, self.row, n_real, n_samples, n_used, int(truncated), wav_sha256, m.n,
                          _num(m.mean), _num(m.m2), _num(m.min), _num(m.max)])
        self.row += n_real


def build_ast_cache(out_dir, clips, cfg, meta_fields, read, progress=None, late_fields=None):
    """clips: [(clip_id, 16 kHz 길이 n)] 순서대로. read(clip_id) -> (float32 16 kHz 파형 [n], wav sha256).

    sha256 대조는 read가 한다. 길이가 clips의 n과 다르면 멈춘다. 앞에서부터 audio.max_samples만 쓴다 (짧으면 패딩하지 않는다).
    meta_fields는 meta.json에 그대로 넣는다 (selection, manifest_sha256 등). late_fields()가 있으면 모든 clip을 쓴 뒤 부른
    결과도 넣는다 (읽으면서 센 값).
    """
    s, max_n = ast_settings(cfg), cfg["audio"]["max_samples"]
    fb = Fbank(cfg)
    lengths = []
    for cid, n in clips:
        k = fb.frames(min(n, max_n))
        if k < 1:
            raise WavFormatError(f"{cid}: {n} 샘플은 창 {s['frame_length']}보다 짧다")
        lengths.append(k)
    writer = AstCacheWriter(out_dir, s["num_mel_bins"], sum(lengths), s["frame_length"], s["hop_length"])
    fields = {
        "note": "E3-T 정규화 전 Kaldi fbank 캐시 (실제 프레임만). src/input_ast.py가 만든다. 시각과 경로는 넣지 않는다",
        "cache_format": CACHE_FORMAT,
        "layout": f"{DATA_FILE}: [전체 실제 프레임 수, n_mels] float32 little endian. clip은 {INDEX_FILE}의 행 "
                  "[row_start, row_start + n_real)이며 ASTFeatureExtractor 출력([시간, mel])과 같은 배치다. 색인은 처리 순서",
        "frame_rule": "n_real = 1 + (n_used - frame_length) // hop_length (snip_edges)",
        "feature_config": feature_config(cfg), "feature_config_sha256": feature_config_hash(cfg),
        "zero_mel_filters": fb.zero_filters,
        "zero_mel_filter_note": "FFT bin을 덮지 않아 값이 모두 0인 mel 필터 번호. 이 채널은 늘 log(mel_floor)다 "
                                "(torchaudio kaldi.fbank와 같다)",
        **meta_fields,
    }
    try:
        for i, ((cid, n), k) in enumerate(zip(clips, lengths)):
            x, digest = read(cid)
            if len(x) != n:
                raise CacheMismatchError(f"{cid}: 파형 길이 {len(x)}가 예정 {n}와 다르다")
            used, truncated = crop(x, max_n)
            f = fb(used)
            if f.shape[0] != k:
                raise RuntimeError(f"{cid}: 프레임 {f.shape[0]}가 예정 {k}와 다르다")
            writer.add(cid, np.ascontiguousarray(f.T), len(x), len(used), truncated, digest)
            if progress:
                progress(i + 1, len(clips))
        if late_fields is not None:
            fields.update(late_fields())
    except BaseException:
        writer.abort()
        raise
    return writer.finish(fields)


def wav_reader(paths, expected_sha256, audio):
    """CREMA-D와 MELD (16 kHz WAV). read(clip_id) -> (파형, sha256). sha256이 고정 목록과 다르면 CacheMismatchError."""
    def read(cid):
        x, digest = read_wav(paths[cid], audio)
        if expected_sha256.get(cid) != digest:
            raise CacheMismatchError(f"{cid}: WAV sha256 {digest}가 고정 목록 {expected_sha256.get(cid)}와 다르다")
        return x, digest
    return read


def wav_lengths(paths, audio):
    """[(clip_id, 프레임 수)]. 헤더만 읽는다."""
    out = []
    for cid, p in paths.items():
        sr, ch, sw, n = wav_header(p)
        check_format((sr, ch, sw), audio, cid)
        out.append((cid, n))
    return out


# ---------- 캐시 읽기 ----------
class AstFbankCache(LogMelCache):
    """정규화 전 fbank 캐시 읽기. get(clip_id) -> [n_mels, n_real] float32 (LogMelCache와 같은 배치).

    cache_format, 전처리 설정 해시(audio와 ast_fbank 절), manifest(또는 평가 목록) sha256, 색인과 데이터 sha256을 대조한다.
    """

    def __init__(self, cache_dir, cfg, manifest_sha256, verify_data=True):  # noqa: D107  LogMelCache.__init__을 대신한다
        s = ast_settings(cfg)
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
        self.n_mels, self.n_frames, self.hop = s["num_mel_bins"], s["max_length"], s["hop_length"]
        self.frame_length = s["frame_length"]
        self.feature_config_sha256 = want_hash
        self.manifest_sha256 = manifest_sha256
        self.data_sha256 = self.meta["data_sha256"]
        self.partial = bool(self.meta.get("selection", {}).get("partial", False))
        self._check_index()
        self._mm = None

    def _check_index(self):
        pos = 0
        for r in self.rows:
            k = n_kaldi_frames(r.n_used, self.frame_length, self.hop)
            if r.row_start != pos or r.n_real != k or not 1 <= r.n_real <= self.n_frames:
                raise CacheMismatchError(f"{r.clip_id}: 색인 행 위치나 프레임 수(1 + (n_used - 400) // 160, 최대 "
                                         "max_length)가 맞지 않는다")
            if r.moments.n != r.n_real * self.n_mels:
                raise CacheMismatchError(f"{r.clip_id}: 값 개수가 n_real * n_mels와 다르다")
            pos += r.n_real
        if len(self.by_id) != len(self.rows) or len(self.rows) != self.meta["n_clips"] \
                or pos != self.meta["n_frames_total"]:
            raise CacheMismatchError("색인의 clip 수나 전체 프레임 수가 meta와 다르다")


def ast_cache_dir(cfg, section, key):
    """캐시 위치. 환경변수(<key>_env)가 있으면 그 값, 없으면 저장소 기준 <key>. section은 cfg의 절 이름."""
    d = cfg[section]
    env = os.environ.get(d[f"{key}_env"])
    return Path(env).resolve() if env else repo_path(d[key]).resolve()


def ravdess_cache_dir(cfg):
    """RAVDESS AST 캐시 위치 (evaluation.ravdess_cache_dir, 환경변수 evaluation.ravdess_cache_dir_env)."""
    return ast_cache_dir(cfg, "evaluation", "ravdess_cache_dir")


# ---------- 고정 정규화 ----------
@dataclass(frozen=True)
class FixedNorm:
    """fold 통계 자리에 두는 AudioSet 고정 정규화. 입력은 (x - mean) / (2 x std). 어떤 clip으로도 계산하지 않았다."""
    fold_id: int
    mean: float
    std: float
    feature_config_sha256: str
    manifest_sha256: str
    cache_data_sha256: str
    clip_list_sha256: str = None
    complete: bool = True
    n_clips: int = None
    n_real_frames: int = None
    n_pad_frames: int = None
    source: str = "audioset_constants"


def fixed_norm(cfg, fold_id, cache):
    """CREMA-D AST 캐시(데이터 sha256을 확인하고 연 것)에 맞춘 FixedNorm. 정규화 값은 설정의 ast_fbank.mean, std다."""
    if not isinstance(cache, AstFbankCache) or not cache.data_verified:
        raise CacheMismatchError("AST 고정 정규화는 데이터 sha256을 확인하고 연 AstFbankCache에만 붙인다")
    s = ast_settings(cfg)
    return FixedNorm(fold_id=int(fold_id), mean=s["mean"], std=s["std"],
                     feature_config_sha256=cache.feature_config_sha256, manifest_sha256=cache.manifest_sha256,
                     cache_data_sha256=cache.data_sha256)


def _check_parts(cfg, cache, stats):
    s = ast_settings(cfg)
    if not isinstance(cache, AstFbankCache):
        raise CacheMismatchError(f"AST Dataset에는 AstFbankCache를 준다: {type(cache).__name__}")
    if not isinstance(stats, FixedNorm) or (stats.mean, stats.std) != (s["mean"], s["std"]):
        raise ValueError("AST Dataset의 정규화는 설정의 ast_fbank.mean, std인 FixedNorm이어야 한다")
    return s


# ---------- Dataset ----------
class CremaAstDataset(CremaLogMelDataset):
    """CremaLogMelDataset과 같은 검사와 항목 키. x는 make_ast_input의 [1, 128, 512]."""

    def __init__(self, cfg, fold, role, manifest, cache, stats, clip_ids=None, allow_incomplete_stats=False,
                 soft_labels=None):
        s = _check_parts(cfg, cache, stats)
        super().__init__(cfg, fold, role, manifest, cache, stats, clip_ids, allow_incomplete_stats, soft_labels)
        self.n_frames, self.pad_value = s["max_length"], s["padding_value"]

    def __getitem__(self, i):
        c = self.clip_ids[i]
        raw = self.cache.get(c)
        x = make_ast_input(raw, self.stats.mean, self.stats.std, self.n_frames, self.pad_value)
        out = {"x": x, "n_real": raw.shape[1], "label": torch.tensor(self.labels[i], dtype=torch.long),
               "speaker_id": torch.tensor(self.speaker_ids[i], dtype=torch.long), "clip_id": c}
        if self.soft is not None:
            out["soft"] = self.soft[i]
        return out


class MeldAstDataset(MeldLogMelDataset):
    """MeldLogMelDataset과 같은 검사와 항목 키 (MELD와 RAVDESS 평가 목록). x는 make_ast_input의 [1, 128, 512]."""

    def __init__(self, cfg, meld_list, cache, stats, fold_id):
        s = _check_parts(cfg, cache, stats)
        super().__init__(cfg, meld_list, cache, stats, fold_id)
        self.n_frames, self.pad_value = s["max_length"], s["padding_value"]

    def __getitem__(self, i):
        c = self.clip_ids[i]
        raw = self.cache.get(c)
        x = make_ast_input(raw, self.stats.mean, self.stats.std, self.n_frames, self.pad_value)
        return {"x": x, "n_real": raw.shape[1], "label": torch.tensor(self.labels[i], dtype=torch.long), "clip_id": c}


# ---------- 학습 코드의 분기 (src/train.py, src/evaluate.py, scripts/eval_ravdess.py) ----------
def open_eval_cache(cache_dir, cfg, list_sha256, verify_data=True):
    """평가용 캐시 (데이터 sha256 확인. verify_data는 LogMelCache와 같은 호출 모양을 위한 인자이고 True만 받는다).
    부분 캐시(--limit)는 평가에 쓰지 않는다."""
    if verify_data is not True:
        raise ValueError("평가용 AST 캐시는 데이터 sha256을 늘 확인한다 (verify_data=True)")
    c = AstFbankCache(cache_dir, cfg, list_sha256, verify_data=True)
    if c.partial:
        raise CacheMismatchError(f"{cache_dir}: 시험용 부분 캐시(selection.partial)는 평가에 쓰지 않는다")
    return c


def fold_norms(cfg, folds, cache):
    """{fold_id: FixedNorm}. 평가 코드의 data.stats 자리."""
    return {f: fixed_norm(cfg, f, cache) for f in folds}


__all__ = ["CACHE_FORMAT", "FEATURE_CODE", "INFERENCE_CODE", "INPUT_KIND", "SUPPORTED", "AstCacheWriter", "AstFbankCache", "CremaAstDataset", "Fbank",
           "FixedNorm", "MeldAstDataset", "ast_cache_dir", "ast_settings", "build_ast_cache",
           "check_preprocessor_config", "fixed_norm", "fold_norms", "input_kind", "is_ast", "make_ast_input",
           "n_kaldi_frames", "open_eval_cache", "ravdess_cache_dir", "wav_lengths", "wav_reader"]
