"""RAVDESS zero-shot 평가 목록의 정규화 전 log-mel 캐시 만들기 (docs/design.md 13.2절 E2).

전처리는 MELD 캐시(scripts/build_meld_cache.py)와 같다 (design.md 13.2절). 차이는 원본이 48 kHz라 16 kHz로 바꾸는 단계뿐이다.
  1. 48 kHz 16-bit WAV를 읽고 sha256을 평가 목록의 wav_sha256 열과 대조한다. 2채널 파일은 두 채널이 같아야 하고 첫 채널을
     쓴다 (평균과 같다).
  2. 16 kHz로 바꾼다: scipy.signal.resample_poly(int16 값을 float64로, up 1, down 3, 기본 창 kaiser 5.0). 출력 길이는
     ceil(n / 3)이다. MELD 원본처럼 16-bit PCM WAV와 같은 값이 되도록 np.rint로 반올림하고 int16 범위로 자른 뒤
     int16 / audio.int16_scale로 float32 파형을 만든다 (src.audio_features.read_wav와 같은 변환). 잘린 샘플 수를 meta에 남긴다.
  3. 이후는 CREMA-D, MELD 캐시와 같은 함수다 (src.audio_features): crop(앞에서부터 audio.max_samples, 4.5초, 짧으면 패딩하지
     않는다), LogMel(16 kHz, mel 128, hop 160), CacheWriter(실제 프레임만, 같은 형식). 설정의 audio와 features가 같으므로
     전처리 설정 해시(feature_config_sha256)가 CREMA-D 캐시와 같다. 무음 자르기, 음량 정규화는 하지 않는다.
정규화는 하지 않는다. 평가 때 각 모델이 학습한 fold의 train 통계로 정규화한다 (scripts/eval_ravdess.py). RAVDESS의 정규화
통계는 계산하지 않는다. index.csv와 meta.json의 clip별 기술 통계(CacheWriter가 늘 쓴다)는 정규화와 선택에 쓰지 않는다.
캐시 meta의 manifest_sha256 자리에는 평가 목록 파일의 sha256을 쓴다 (src.audio_features.LogMelCache가 대조한다).
index.csv의 n_samples는 16 kHz로 바꾼 길이, wav_sha256은 48 kHz 원본 파일의 sha256이다.
meta의 feature_code_sha256에 전처리 함수(src/audio_features.py, src/config.py)의 소스 sha256을 남긴다. scripts/eval_ravdess.py가
학습 커밋의 같은 함수와 대조한다.

입력 (읽기만): scripts/build_ravdess_list.py로 고정한 평가 목록과 meta(목록의 sha256이 meta와 같아야 한다), 목록에 있는 WAV.
산출물 (--out, 기본은 환경변수 RAVDESS_LOGMEL_CACHE_DIR, 없으면 outputs/cache/ravdess_logmel/)
  logmel.npy, index.csv, meta.json   같은 입력이면 바이트 단위로 같다. 이미 있으면 덮어쓰지 않고 멈춘다.

사용법 (저장소 루트에서. CPU 스레드 1개)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_ravdess_cache.py
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

import build_ravdess_list as BL  # noqa: E402
from src.audio_features import (DATA_FILE, INDEX_FILE, META_FILE, CacheMismatchError, CacheWriter, LogMel,  # noqa: E402
                                crop, n_stft_frames)
from src.config import (DEFAULT_CONFIG, data_root, feature_config, feature_config_hash, load_config,  # noqa: E402
                        package_versions, set_cpu_threads, sha256_file)

# 캐시 내용을 정하는 함수 (CREMA-D, MELD 캐시와 같은 코드). 소스 sha256을 meta에 남긴다
FEATURE_CODE = {
    "src/audio_features.py": ("hz_to_mel_htk", "mel_to_hz_htk", "mel_filterbank", "LogMel", "crop", "n_stft_frames",
                              "Moments", "CacheWriter"),
    "src/config.py": ("feature_config", "feature_config_hash", "canonical_json", "json_bytes"),
}
RESAMPLE = {"function": "scipy.signal.resample_poly", "window": "('kaiser', 5.0) (기본값)", "padtype": "constant (기본값)",
            "input": "int16 값을 float64로 (스케일하지 않는다)",
            "quantize": "np.rint 반올림, int16 범위 [-32768, 32767]로 자름, 그 뒤 int16 / audio.int16_scale (float32)",
            "downmix": "2채널은 두 채널이 같을 때만 받고 첫 채널을 쓴다 (평균과 같다)",
            "order": "원본 전체를 16 kHz로 바꾼 뒤 앞에서부터 audio.max_samples를 쓴다"}


def ratio(cfg):
    """(up, down). 48 kHz -> audio.sample_rate."""
    g = math.gcd(cfg["audio"]["sample_rate"], BL.SOURCE_RATE)
    return cfg["audio"]["sample_rate"] // g, BL.SOURCE_RATE // g


def to_target_rate(x_int16, cfg):
    """int16 [n] (48 kHz) -> (float32 파형 [ceil(n x up / down)], 잘린 샘플 수). 변환 규칙은 RESAMPLE."""
    up, down = ratio(cfg)
    y = resample_poly(np.asarray(x_int16, dtype=np.float64), up, down)
    if len(y) != BL.target_length(len(x_int16), cfg):
        raise RuntimeError(f"resample_poly 출력 길이 {len(y)}가 ceil(n x {up} / {down})와 다르다")
    r = np.rint(y)
    n_clipped = int(np.count_nonzero((r < -32768) | (r > 32767)))
    q = np.clip(r, -32768, 32767).astype("<i2")
    return q.astype(np.float32) / np.float32(cfg["audio"]["int16_scale"]), n_clipped


def read_clip(path, want_sha256, cfg):
    """원본 WAV -> (float32 16 kHz 파형, 원본 sha256, 원본 프레임 수, 잘린 샘플 수). sha256이 다르면 CacheMismatchError."""
    b = Path(path).read_bytes()
    digest = hashlib.sha256(b).hexdigest()
    if digest != want_sha256:
        raise CacheMismatchError(f"{Path(path).name}: WAV sha256 {digest}가 평가 목록의 {want_sha256}와 다르다")
    _, x = BL.read_source(b, Path(path).name)
    mono = BL.mono_int16(x, Path(path).name)
    y, n_clipped = to_target_rate(mono, cfg)
    return y, digest, len(mono), n_clipped


def main(argv=None, *, root=None, list_path=None, meta_path=None):
    """종료 코드. root, list_path, meta_path는 테스트 전용이다 (명령행에는 없다)."""
    ap = argparse.ArgumentParser(description="RAVDESS zero-shot 평가 목록의 정규화 전 log-mel 캐시 만들기")
    ap.add_argument("--out", type=Path, default=None, help="캐시 위치 (기본: RAVDESS_LOGMEL_CACHE_DIR, 없으면 설정 값)")
    ap.add_argument("--threads", type=int, default=1, help="torch 스레드 수 (기본 1)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    set_cpu_threads(args.threads)
    cfg = load_config(args.config)
    out = (args.out or BL.ravdess_cache_dir()).resolve()
    present = [n for n in (DATA_FILE, INDEX_FILE, META_FILE) if (out / n).exists()]
    if present:
        print(f"{out}에 이미 캐시 파일이 있다 {present}. 덮어쓰지 않는다", file=sys.stderr)
        return 1
    rl = BL.load_ravdess_list(cfg, list_path, meta_path)
    mp = Path(meta_path) if meta_path is not None else REPO / BL.META_PATH
    root = Path(root) if root is not None else data_root(cfg)
    a, f = cfg["audio"], cfg["features"]
    hop, max_n = f["hop_length"], a["max_samples"]
    total = sum(n_stft_frames(min(BL.target_length(n, cfg), max_n), hop) for n in rl.n_samples)
    up, down = ratio(cfg)
    lm = LogMel(cfg)
    print(f"데이터 루트 {root}\n출력 {out}\nclip {len(rl):,}개 처리 시작 ({BL.SOURCE_RATE} Hz -> {a['sample_rate']} Hz)")
    t0 = time.perf_counter()
    writer = CacheWriter(out, f["n_mels"], total)
    n_clipped_total, clipped_clips = 0, []
    try:
        for cid, rel, want, n_list in zip(rl.clip_ids, rl.wav_path, rl.wav_sha256, rl.n_samples):
            y, digest, n_src, n_clipped = read_clip(root / rel, want, cfg)
            if n_src != n_list:
                raise CacheMismatchError(f"{cid}: 원본 프레임 수 {n_src}가 평가 목록의 {n_list}와 다르다")
            if n_clipped:
                n_clipped_total += n_clipped
                clipped_clips.append(cid)
            used, truncated = crop(y, max_n)
            writer.add(cid, lm(used), len(y), len(used), truncated, digest, hop)
        meta = writer.finish({
            "feature_config": feature_config(cfg), "feature_config_sha256": feature_config_hash(cfg),
            "manifest_sha256": rl.sha256,
            "manifest_kind": BL.LIST_KIND,
            "manifest_file": rl.path.name,
            "manifest_meta_sha256": sha256_file(mp),
            "wav_sha256_source": "평가 목록의 wav_sha256 열 (48 kHz 원본 파일)",
            "selection": {"limit": None, "partial": False, "rule": "RAVDESS 평가 목록 전체, 목록 순"},
            "max_seconds": a["max_seconds"],
            "source_sample_rate": BL.SOURCE_RATE,
            "resample": {**RESAMPLE, "up": up, "down": down},
            "n_clipped_samples": n_clipped_total, "clipped_clips": clipped_clips,
            "feature_code_sha256": BL.code_digests(FEATURE_CODE, BL.worktree_source),
            "torch_num_threads": args.threads,
            "packages": {**package_versions(), "scipy": scipy.__version__},
            "stats_note": "index.csv의 clip별 값과 describe_all_clips는 CacheWriter가 늘 쓰는 감사용 값이다. 정규화와 선택에 "
                          "쓰지 않는다. index.csv의 n_samples는 16 kHz 길이, wav_sha256은 48 kHz 원본 파일의 sha256",
        })
    except BaseException:
        writer.abort()
        raise
    print(f"완료 {time.perf_counter() - t0:.1f}초. clip {meta['n_clips']:,}개, 실제 프레임 {meta['n_frames_total']:,}개, "
          f"잘린 clip {meta['n_truncated']}개, int16 범위를 넘어 자른 샘플 {n_clipped_total}개")
    print(f"data_sha256 {meta['data_sha256']}\nindex_sha256 {meta['index_sha256']}\n"
          f"feature_config_sha256 {meta['feature_config_sha256']}\nmanifest_sha256 (RAVDESS 평가 목록) {rl.sha256}")
    return 0


__all__ = ["FEATURE_CODE", "RESAMPLE", "main", "ratio", "read_clip", "to_target_rate"]

if __name__ == "__main__":
    sys.exit(main())
