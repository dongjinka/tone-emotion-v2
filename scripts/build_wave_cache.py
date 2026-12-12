"""E3-W 파형 캐시 만들기 (docs/design.md 14.3절). CREMA-D(manifest clip), MELD test 평가 목록, RAVDESS 평가 목록.

샘플은 log-mel 캐시가 계산에 쓴 것과 같다. 같은 읽기 함수를 그대로 부른다:
  CREMA-D, MELD  src.audio_features.read_wav (16 kHz 16-bit mono, int16 / audio.int16_scale), WAV sha256을 고정 목록과
                 대조 (splits/cremad_sha256.txt, splits/meld_test_sha256.txt). scripts/build_logmel_cache.py,
                 scripts/build_meld_cache.py와 같은 목록과 순서다.
  RAVDESS        scripts/build_ravdess_cache.py의 read_clip (48 kHz 원본 sha256 대조, resample_poly, int16 반올림)
  그다음 src.audio_features.crop (앞에서부터 audio.max_samples, 짧으면 패딩하지 않는다).
  캐시에는 그 float32 파형을 int16으로 정확히 되돌려 실제 샘플만 쓴다 (src/input_waveform.py). 정규화하지 않는다.
--compare-logmel DIR: 만든 캐시의 clip마다 파형에서 log-mel(src.audio_features.LogMel)을 다시 계산해 DIR의 log-mel 캐시와
  바이트 단위로 같은지 본다 (같은 샘플을 썼다는 확인). 다르면 종료 코드 1.

산출물 (--out. 기본은 설정의 위치)
  crema    cache.dir_env(CREMA_WAVE_CACHE_DIR), 없으면 cache.dir (outputs/cache/crema_wave)
  meld     evaluation.meld_cache_dir_env(MELD_WAVE_CACHE_DIR), 없으면 evaluation.meld_cache_dir (outputs/cache/meld_wave)
  ravdess  input.ravdess_cache_dir_env(RAVDESS_WAVE_CACHE_DIR), 없으면 input.ravdess_cache_dir (outputs/cache/ravdess_wave)
  wave.npy, index.csv, meta.json. 같은 입력이면 바이트 단위로 같다. 이미 있으면 덮어쓰지 않고 멈춘다.
시험용: --limit N (목록 행 i * n // N, 균등 간격) 또는 --clips FILE (줄마다 clip_id 하나, 목록 순으로 쓴다). 시험용 캐시는
  meta.selection.partial이 true이고 기본 위치에 쓰지 못한다. 학습과 평가는 시험용 캐시를 받지 않는다 (smoke만 받는다).
크기 (int16, 실제 샘플만): CREMA-D 약 549 MB, MELD 약 200 MB, RAVDESS 약 125 MB.

사용법 (저장소 루트에서. CPU 스레드 1개)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_wave_cache.py --dataset crema \\
      [--compare-logmel <CREMA-D log-mel 캐시>]
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402

import build_ravdess_cache as BC  # noqa: E402
import build_ravdess_list as BL  # noqa: E402
from src.audio_features import (CacheMismatchError, LogMel, LogMelCache, check_format, crop, read_wav,  # noqa: E402
                                wav_header)
from src.config import (cache_dir, data_root, load_config, package_versions, repo_path, set_cpu_threads,  # noqa: E402
                        sha256_file)
from src.dataset import load_manifest  # noqa: E402
from src.input_waveform import (CACHE_FILES, WaveCache, WaveCacheWriter, audio_config_hash,  # noqa: E402
                                ravdess_wave_cache_dir)
from src.meld import check_meld_length, load_meld_list, meld_cache_dir  # noqa: E402

DEFAULT_CONFIG = REPO / "configs" / "e3_w.yaml"
DATASETS = ("crema", "meld", "ravdess")
SHA_LISTS = {"crema": "splits/cremad_sha256.txt", "meld": "splits/meld_test_sha256.txt"}
LIST_KINDS = {"crema": "crema_manifest", "meld": "meld_test_eval_list", "ravdess": BL.LIST_KIND}
# 캐시 내용을 정하는 함수. 소스 sha256을 meta에 남긴다 (scripts/eval_ravdess.py가 학습 커밋의 같은 함수와 대조한다)
FEATURE_CODE = {
    "src/audio_features.py": ("wav_header", "check_format", "read_wav", "crop"),
    "src/input_waveform.py": ("audio_config_hash", "to_int16", "WaveCacheWriter"),
    "src/config.py": ("canonical_json", "json_bytes"),
    "scripts/build_ravdess_cache.py": ("ratio", "to_target_rate", "read_clip"),
    "scripts/build_ravdess_list.py": ("target_length", "read_source", "mono_int16"),
}
PROGRESS_EVERY = 500


def read_sha_list(path):
    """{clip_id: sha256}. 줄 형식 'sha256  파일명.wav'."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        if not name.endswith(".wav"):
            raise ValueError(f"{path}: 형식 오류 {line!r}")
        out[name[:-4]] = h
    return out


class Source:
    """목록 하나: clip_id 순서, 목록 sha256, 기본 위치, clip 읽기."""

    def __init__(self, dataset, cfg, root):
        self.dataset, self.cfg, self.root = dataset, cfg, Path(root)
        a = cfg["audio"]
        self.max_n = a["max_samples"]
        if dataset == "crema":
            m = load_manifest(cfg)  # manifest_meta.json의 sha256과 대조한다
            self.ids, self.list_sha256, self.list_file = list(m.clip_ids), m.sha256, Path(cfg["data"]["manifest"]).name
            self.paths = {c: self.root / m.wav_of(c) for c in self.ids}
            self.default_out, protected_rel = cache_dir(cfg), cfg["cache"]["dir"]
        elif dataset == "meld":
            check_meld_length(cfg)
            ml = load_meld_list(cfg)
            self.ids, self.list_sha256, self.list_file = list(ml.clip_ids), ml.sha256, ml.path.name
            self.paths = {c: self.root / rel for c, rel in zip(ml.clip_ids, ml.wav_path)}
            self.default_out, protected_rel = meld_cache_dir(cfg), cfg["evaluation"]["meld_cache_dir"]
        else:
            rl = BL.load_ravdess_list(cfg)
            self.ids, self.list_sha256, self.list_file = list(rl.clip_ids), rl.sha256, rl.path.name
            self.paths = {c: self.root / rel for c, rel in zip(rl.clip_ids, rl.wav_path)}
            self.want = dict(zip(rl.clip_ids, rl.wav_sha256))
            self.n_list = dict(zip(rl.clip_ids, rl.n_samples))
            self.default_out, protected_rel = ravdess_wave_cache_dir(cfg), cfg["input"]["ravdess_cache_dir"]
        self.protected = {Path(self.default_out).resolve(), repo_path(protected_rel).resolve()}
        if dataset in SHA_LISTS:
            self.sha_path = repo_path(SHA_LISTS[dataset])
            self.want = read_sha_list(self.sha_path)

    def n_used(self, cid):
        """쓸 샘플 수 (헤더나 목록의 길이에서. 데이터는 읽지 않는다)."""
        if self.dataset == "ravdess":
            return min(BL.target_length(self.n_list[cid], self.cfg), self.max_n)
        sr, ch, sw, n = wav_header(self.paths[cid])
        check_format((sr, ch, sw), self.cfg["audio"], cid)
        return min(n, self.max_n)

    def read(self, cid):
        """(앞에서부터 자른 float32 파형, 원본 길이(16 kHz), 잘렸는지, WAV sha256, int16 범위를 넘어 자른 샘플 수)."""
        if self.dataset == "ravdess":
            y, digest, n_src, n_clipped = BC.read_clip(self.paths[cid], self.want[cid], self.cfg)
            if n_src != self.n_list[cid]:
                raise CacheMismatchError(f"{cid}: 원본 프레임 수 {n_src}가 평가 목록의 {self.n_list[cid]}와 다르다")
        else:
            y, digest = read_wav(self.paths[cid], self.cfg["audio"])
            if cid not in self.want:
                raise CacheMismatchError(f"{cid}: 기대 sha256이 없다")
            if digest != self.want[cid]:
                raise CacheMismatchError(f"{cid}: WAV sha256 {digest}가 고정 목록 {self.want[cid]}와 다르다")
            n_clipped = 0
        used, truncated = crop(y, self.max_n)
        return used, len(y), truncated, digest, n_clipped


def select(ids, limit, clips_file):
    """(쓸 clip_id 목록, selection dict)."""
    n = len(ids)
    if limit is not None and clips_file is not None:
        raise ValueError("--limit과 --clips는 함께 쓰지 않는다")
    if limit is not None:
        if not 0 < limit < n:
            raise ValueError(f"--limit은 1~{n - 1}이어야 한다")
        return [ids[i * n // limit] for i in range(limit)], {
            "limit": limit, "partial": True, "rule": "목록 행 i * n // limit (i = 0..limit-1), 균등 간격. 시험용"}
    if clips_file is not None:
        want = [x.strip() for x in Path(clips_file).read_text(encoding="utf-8").splitlines() if x.strip()]
        unknown = sorted(set(want) - set(ids))
        if unknown or not want:
            raise ValueError(f"--clips: 목록에 없는 clip {unknown[:5]} (또는 빈 파일)")
        keep = set(want)
        return [c for c in ids if c in keep], {"limit": None, "partial": True, "clips": len(keep),
                                              "rule": "--clips 파일의 clip만, 목록 순. 시험용 (smoke)"}
    return list(ids), {"limit": None, "partial": False, "rule": "목록 전체, 목록 순"}


def compare_logmel(cache, logmel_dir, cfg, list_sha256):
    """파형 캐시의 clip마다 LogMel을 다시 계산해 log-mel 캐시와 바이트 단위로 대조한다. (같은 clip 수, 다른 clip 목록)."""
    lm, ref = LogMel(cfg), LogMelCache(logmel_dir, cfg, list_sha256, verify_data=True)
    same, diff = 0, []
    for cid in cache.clip_ids:
        got = lm(cache.get(cid))
        want = ref.get(cid)
        if got.dtype == want.dtype and got.shape == want.shape and np.array_equal(got, want):
            same += 1
        else:
            diff.append(cid)
    return same, diff


def main(argv=None, *, root=None):
    """종료 코드. root는 테스트 전용이다 (명령행에는 없다)."""
    ap = argparse.ArgumentParser(description="E3-W 파형 캐시 만들기 (CREMA-D, MELD test, RAVDESS)")
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--out", type=Path, default=None, help="캐시 위치 (기본: 설정의 위치)")
    ap.add_argument("--limit", type=int, default=None, help="시험용: 균등 간격으로 고른 clip 수")
    ap.add_argument("--clips", type=Path, default=None, help="시험용: 이 파일의 clip_id만 (줄마다 하나)")
    ap.add_argument("--compare-logmel", type=Path, default=None, help="만든 뒤 이 log-mel 캐시와 대조한다")
    ap.add_argument("--threads", type=int, default=1, help="torch 스레드 수 (기본 1)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    set_cpu_threads(args.threads)
    cfg = load_config(args.config)
    root = Path(root) if root is not None else data_root(cfg)
    try:
        src = Source(args.dataset, cfg, root)
        ids, selection = select(src.ids, args.limit, args.clips)
    except (ValueError, KeyError, FileNotFoundError, CacheMismatchError, BL.BuildError) as e:
        print(f"입력이 규칙과 맞지 않는다: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    out = (args.out or src.default_out).resolve()
    if selection["partial"] and out in src.protected:
        print("시험용 캐시(--limit, --clips)는 기본 위치에 쓰지 않는다. --out으로 다른 곳을 지정한다", file=sys.stderr)
        return 1
    present = [n for n in CACHE_FILES if (out / n).exists()]
    if present:
        print(f"{out}에 이미 캐시 파일이 있다 {present}. 덮어쓰지 않는다", file=sys.stderr)
        return 1
    total = sum(src.n_used(c) for c in ids)
    print(f"데이터 루트 {root}\n출력 {out}\n{args.dataset} clip {len(ids):,}개 처리 시작"
          + (" (시험용)" if selection["partial"] else ""))
    t0 = time.perf_counter()
    writer = WaveCacheWriter(out, total, cfg["audio"]["int16_scale"])
    n_clipped_total, clipped = 0, []
    try:
        for i, cid in enumerate(ids, 1):
            used, n_samples, truncated, digest, n_clipped = src.read(cid)
            if n_clipped:
                n_clipped_total += n_clipped
                clipped.append(cid)
            writer.add(cid, used, n_samples, truncated, digest)
            if i % PROGRESS_EVERY == 0:
                print(f"  {i:,}/{len(ids):,} ({time.perf_counter() - t0:.1f}초)", file=sys.stderr, flush=True)
        fields = {"dataset": args.dataset, "audio_config": dict(cfg["audio"]),
                  "audio_config_sha256": audio_config_hash(cfg), "manifest_sha256": src.list_sha256,
                  "manifest_kind": LIST_KINDS[args.dataset], "manifest_file": src.list_file,
                  "selection": selection, "feature_code_sha256": BL.code_digests(FEATURE_CODE, BL.worktree_source),
                  "torch_num_threads": args.threads, "packages": package_versions()}
        if args.dataset in SHA_LISTS:
            fields.update(wav_sha256_list=SHA_LISTS[args.dataset], wav_sha256_list_sha256=sha256_file(src.sha_path))
        else:
            up, down = BC.ratio(cfg)
            fields.update(source_sample_rate=BL.SOURCE_RATE, resample={**BC.RESAMPLE, "up": up, "down": down},
                          n_clipped_samples=n_clipped_total, clipped_clips=clipped,
                          wav_sha256_source="평가 목록의 wav_sha256 열 (48 kHz 원본 파일)")
        meta = writer.finish(fields)
    except BaseException:
        writer.abort()
        raise
    print(f"완료 {time.perf_counter() - t0:.1f}초. clip {meta['n_clips']:,}개, 실제 샘플 {meta['n_samples_total']:,}개 "
          f"({2 * meta['n_samples_total'] / 1e6:.1f} MB), 잘린 clip {meta['n_truncated']}개, "
          f"사용 샘플 수 min {meta['n_used_min']:,} max {meta['n_used_max']:,}")
    print(f"data_sha256 {meta['data_sha256']}\nindex_sha256 {meta['index_sha256']}\n"
          f"audio_config_sha256 {meta['audio_config_sha256']}\nmanifest_sha256 ({LIST_KINDS[args.dataset]}) "
          f"{src.list_sha256}")
    if args.compare_logmel is not None:
        cache = WaveCache(out, cfg, src.list_sha256, verify_data=True)
        same, diff = compare_logmel(cache, args.compare_logmel, cfg, src.list_sha256)
        print(f"log-mel 대조 ({args.compare_logmel}): 같은 clip {same}개, 다른 clip {len(diff)}개 {diff[:5]}")
        if diff:
            return 1
    return 0


__all__ = ["FEATURE_CODE", "Source", "compare_logmel", "main", "read_sha_list", "select"]

if __name__ == "__main__":
    sys.exit(main())
