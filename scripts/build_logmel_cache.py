"""정규화 전 log-mel 캐시 만들기 (docs/design.md 3절).

manifests/의 manifest에 있는 clip을 manifest 순서대로 하나씩 읽어 log-mel의 모든 출력 프레임(실제 프레임)을 캐시에 이어 쓴다.
전처리 정의와 캐시 형식은 src/audio_features.py 머리말에 있다. 값은 configs/baseline.yaml에서 읽는다.
WAV sha256을 splits/cremad_sha256.txt와 대조하고 다르면 멈춘다. 원본 데이터와 splits/는 읽기만 한다.
CPU만 쓰고 단일 프로세스로 돈다. torch 스레드는 --threads(기본 1), interop 스레드는 1이다.

산출물 (--out, 기본은 환경변수 LOGMEL_CACHE_DIR, 없으면 outputs/cache/logmel/)
  logmel.npy, index.csv, meta.json   같은 입력이면 바이트 단위로 같다. 이미 있으면 덮어쓰지 않고 멈춘다.

사용법
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_logmel_cache.py
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_logmel_cache.py --limit 200 --out DIR
      시험용. manifest 행 i * n // limit (i = 0..limit-1)을 균등 간격으로 고른다. meta의 selection.partial이 true가 되고
      이 캐시로 만든 fold 통계는 train clip 일부로만 계산된다. --limit은 기본 경로(저장소 기본과 LOGMEL_CACHE_DIR)에
      쓰지 못한다.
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

from src.audio_features import DATA_FILE, INDEX_FILE, META_FILE, build_cache  # noqa: E402
from src.config import (DEFAULT_CONFIG, cache_dir, data_root, load_config, package_versions,  # noqa: E402
                        repo_path, set_cpu_threads, sha256_file)
from src.dataset import load_manifest  # noqa: E402

SHA_LIST = "splits/cremad_sha256.txt"  # WAV 무결성 확인용 고정 목록 (줄 형식 'sha256  파일명.wav')
PROGRESS_EVERY = 500


def read_sha_list(path):
    """{clip_id: sha256}."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        if not name.endswith(".wav"):
            raise ValueError(f"{path}: 형식 오류 {line!r}")
        out[name[:-4]] = h
    return out


def main():
    ap = argparse.ArgumentParser(description="정규화 전 log-mel 캐시 만들기")
    ap.add_argument("--limit", type=int, default=None, help="시험용: 균등 간격으로 고른 clip 수")
    ap.add_argument("--out", type=Path, default=None, help="캐시 위치 (기본: LOGMEL_CACHE_DIR, 없으면 설정의 cache.dir)")
    ap.add_argument("--threads", type=int, default=1, help="torch 스레드 수 (기본 1)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()
    set_cpu_threads(args.threads)
    cfg = load_config(args.config)
    default_out = cache_dir(cfg)
    protected = {default_out, repo_path(cfg["cache"]["dir"]).resolve()}  # --limit 캐시를 쓰지 못하는 곳
    out = (args.out or default_out).resolve()
    present = [n for n in (DATA_FILE, INDEX_FILE, META_FILE) if (out / n).exists()]
    if present:
        sys.exit(f"{out}에 이미 캐시 파일이 있다 {present}. 덮어쓰지 않는다. 지우거나 다른 --out을 쓴다")

    manifest = load_manifest(cfg)  # manifest_meta.json의 sha256과 대조한다
    ids = list(manifest.clip_ids)
    n = len(ids)
    if args.limit is not None:
        if not 0 < args.limit < n:
            sys.exit(f"--limit은 1~{n - 1}이어야 한다")
        if out in protected:
            sys.exit("--limit 캐시는 기본 경로에 쓰지 않는다. --out으로 다른 곳을 지정한다")
        ids = [ids[i * n // args.limit] for i in range(args.limit)]
        selection = {"limit": args.limit, "partial": True,
                     "rule": "manifest 행 i * n // limit (i = 0..limit-1), 균등 간격. 시험용이며 fold 통계는 일부 clip으로만 계산된다"}
    else:
        selection = {"limit": None, "partial": False, "rule": "manifest 전체, manifest 순"}
    root = data_root(cfg)
    clips = [(c, root / manifest.wav_of(c)) for c in ids]
    sha_path = repo_path(SHA_LIST)
    expected = read_sha_list(sha_path)
    meta_fields = {
        "manifest_sha256": manifest.sha256,
        "wav_sha256_list": SHA_LIST,
        "wav_sha256_list_sha256": sha256_file(sha_path),
        "selection": selection,
        "torch_num_threads": args.threads,
        "packages": package_versions(),
    }

    print(f"데이터 루트 {root}")
    print(f"출력 {out}")
    print(f"clip {len(clips):,}개 처리 시작" + (" (시험용 --limit)" if args.limit else ""))
    t0 = time.perf_counter()

    def progress(i, total):
        if i % PROGRESS_EVERY == 0 or i == total:
            dt = time.perf_counter() - t0
            print(f"  {i:,}/{total:,} ({dt:.1f}초)", file=sys.stderr, flush=True)

    meta = build_cache(out, clips, cfg, expected, meta_fields, progress=progress)
    dt = time.perf_counter() - t0
    d = meta["describe_all_clips"]
    sizes = {k: (out / k).stat().st_size for k in (DATA_FILE, INDEX_FILE, META_FILE)}
    print(f"\n완료 {dt:.1f}초 (clip당 {1000 * dt / len(clips):.1f} ms)")
    print(f"clip {meta['n_clips']:,}개, 실제 프레임 {meta['n_frames_total']:,}개, 잘린 clip {meta['n_truncated']}개")
    print(f"사용 샘플 수 min {meta['n_used_min']:,}, max {meta['n_used_max']:,}")
    print(f"정규화 전 log-mel (캐시 전체, 감사용): min {d['min']:.4f}, max {d['max']:.4f}, "
          f"평균 {d['mean']:.4f}, 표준편차 {d['std']:.4f} (값 {d['n_values']:,}개)")
    print("파일 크기: " + ", ".join(f"{k} {v / 1e6:.2f} MB" for k, v in sizes.items()))
    print(f"data_sha256 {meta['data_sha256']}")
    print(f"index_sha256 {meta['index_sha256']}")
    print(f"feature_config_sha256 {meta['feature_config_sha256']}")
    if args.limit:
        print("주의: 시험용 캐시다 (selection.partial = true). fold 통계는 train clip 일부로만 계산된다.")


if __name__ == "__main__":
    main()
