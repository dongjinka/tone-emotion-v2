"""E3-T(docs/design.md 14.4절) 정규화 전 AST fbank 캐시 만들기. CREMA-D, MELD test 평가 목록, RAVDESS 평가 목록.

전처리는 src/input_ast.py(Fbank, build_ast_cache)다. 파형 읽기는 log-mel 캐시와 같은 함수다.
  cremad   manifest의 clip 전체, manifest 순. 16 kHz WAV (src.audio_features.read_wav). sha256을 splits/cremad_sha256.txt와 대조
  meld     MELD test 평가 목록 전체, 목록 순. 16 kHz WAV. sha256을 splits/meld_test_sha256.txt와 대조
  ravdess  RAVDESS 평가 목록 전체, 목록 순. 48 kHz 원본을 scripts/build_ravdess_cache.py의 read_clip(목록의 wav_sha256 대조,
           resample_poly 1/3, int16 반올림)으로 16 kHz로 바꾼다. log-mel RAVDESS 캐시와 같은 파형이다
그 뒤는 셋 모두 같다: 앞에서부터 audio.max_samples(4.5초), 짧으면 패딩하지 않는다, Kaldi fbank의 실제 프레임만 쓴다.
정규화, 패딩, 증강은 하지 않는다 (Dataset이 한다). 캐시 meta의 manifest_sha256 자리에는 MELD와 RAVDESS면 평가 목록 파일의
sha256을 쓴다. feature_code_sha256에 전처리 함수(src/input_ast.py의 FEATURE_CODE)의 소스 sha256을 남긴다.

출력 (--out. 없으면 설정의 위치이고 환경변수로 바꿀 수 있다)
  cremad   cache.dir (환경변수 cache.dir_env, configs/e3_t.yaml은 AST_FBANK_CACHE_DIR)
  meld     evaluation.meld_cache_dir (evaluation.meld_cache_dir_env, MELD_AST_FBANK_CACHE_DIR)
  ravdess  evaluation.ravdess_cache_dir (evaluation.ravdess_cache_dir_env, RAVDESS_AST_FBANK_CACHE_DIR)
  logmel.npy, index.csv, meta.json (log-mel 캐시와 같은 파일 이름과 형식, cache_format만 다르다). 같은 입력이면 바이트 단위로
  같다. 이미 있으면 덮어쓰지 않고 멈춘다.
--limit N: 시험용. 목록의 i * n // N 행(i = 0..N-1, 균등 간격)만 쓴다. 기본 위치(설정 값과 환경변수 값)에는 쓰지 않는다.
  meta의 selection.partial이 true라 학습은 smoke에만 받고 평가(src/evaluate.py, scripts/eval_ravdess.py)는 받지 않는다.

크기 (참고): CREMA-D 전체는 실제 프레임 약 160만 개(clip 6,783개 x 평균 약 240 프레임) x 128 x 4 바이트로 약 0.8 GB다.

사용법 (저장소 루트에서. CPU 스레드 1개)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_ast_cache.py --dataset cremad
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_ast_cache.py --dataset meld --limit 20 --out <임시 폴더>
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

import build_ravdess_cache as BC  # noqa: E402
import build_ravdess_list as BL  # noqa: E402
from build_logmel_cache import SHA_LIST as CREMAD_SHA_LIST, read_sha_list  # noqa: E402
from build_meld_cache import LIST_KIND as MELD_LIST_KIND, SHA_LIST as MELD_SHA_LIST  # noqa: E402
from src import input_ast as IA  # noqa: E402
from src.audio_features import DATA_FILE, INDEX_FILE, META_FILE, CacheMismatchError  # noqa: E402
from src.config import (REPO as SRC_REPO, cache_dir, data_root, load_config, package_versions, repo_path,  # noqa: E402
                        set_cpu_threads, sha256_file)
from src.dataset import load_manifest  # noqa: E402
from src.meld import check_meld_length, load_meld_list, meld_cache_dir  # noqa: E402

DEFAULT_CONFIG = SRC_REPO / "configs/e3_t.yaml"
DATASETS = ("cremad", "meld", "ravdess")
PROGRESS_EVERY = 500


def default_dirs(cfg, dataset):
    """(기본 위치, --limit 캐시를 쓰지 못하는 곳 집합)."""
    if dataset == "cremad":
        d, rel = cache_dir(cfg), cfg["cache"]["dir"]
    elif dataset == "meld":
        d, rel = meld_cache_dir(cfg), cfg["evaluation"]["meld_cache_dir"]
    else:
        d, rel = IA.ravdess_cache_dir(cfg), cfg["evaluation"]["ravdess_cache_dir"]
    return d, {d, repo_path(rel).resolve()}


def pick(n, limit):
    """--limit 행 번호 (균등 간격) 또는 전체."""
    return list(range(n)) if limit is None else [i * n // limit for i in range(limit)]


def plan_cremad(cfg, root, idx):
    manifest = load_manifest(cfg)  # manifest_meta.json의 sha256과 대조한다
    ids = [manifest.clip_ids[i] for i in idx]
    paths = {c: root / manifest.wav_of(c) for c in ids}
    sp = repo_path(CREMAD_SHA_LIST)
    fields = {"manifest_sha256": manifest.sha256, "wav_sha256_list": CREMAD_SHA_LIST,
              "wav_sha256_list_sha256": sha256_file(sp)}
    return (len(manifest.clip_ids), IA.wav_lengths(paths, cfg["audio"]),
            IA.wav_reader(paths, read_sha_list(sp), cfg["audio"]), fields, None, {})


def plan_meld(cfg, root, idx):
    check_meld_length(cfg)
    ml = load_meld_list(cfg)
    ids = [ml.clip_ids[i] for i in idx]
    rel = dict(zip(ml.clip_ids, ml.wav_path))
    paths = {c: root / rel[c] for c in ids}
    sp = repo_path(MELD_SHA_LIST)
    fields = {"manifest_sha256": ml.sha256, "manifest_kind": MELD_LIST_KIND, "manifest_file": ml.path.name,
              "wav_sha256_list": MELD_SHA_LIST, "wav_sha256_list_sha256": sha256_file(sp),
              "max_seconds": cfg["evaluation"]["meld_max_seconds"]}
    return (len(ml.clip_ids), IA.wav_lengths(paths, cfg["audio"]),
            IA.wav_reader(paths, read_sha_list(sp), cfg["audio"]), fields, None, {})


def plan_ravdess(cfg, root, idx):
    import scipy
    rl = BL.load_ravdess_list(cfg)
    rows = {c: (rel, want, n) for c, rel, want, n in zip(rl.clip_ids, rl.wav_path, rl.wav_sha256, rl.n_samples)}
    ids = [rl.clip_ids[i] for i in idx]
    clipped = {"n_clipped_samples": 0, "clipped_clips": []}

    def read(cid):
        rel, want, n_list = rows[cid]
        y, digest, n_src, n_clipped = BC.read_clip(root / rel, want, cfg)
        if n_src != n_list:
            raise CacheMismatchError(f"{cid}: 원본 프레임 수 {n_src}가 평가 목록의 {n_list}와 다르다")
        if n_clipped:
            clipped["n_clipped_samples"] += n_clipped
            clipped["clipped_clips"].append(cid)
        return y, digest

    up, down = BC.ratio(cfg)
    fields = {"manifest_sha256": rl.sha256, "manifest_kind": BL.LIST_KIND, "manifest_file": rl.path.name,
              "manifest_meta_sha256": sha256_file(repo_path(BL.META_PATH)),
              "wav_sha256_source": "평가 목록의 wav_sha256 열 (48 kHz 원본 파일)",
              "max_seconds": cfg["audio"]["max_seconds"], "source_sample_rate": BL.SOURCE_RATE,
              "resample": {**BC.RESAMPLE, "up": up, "down": down}}
    lengths = [(c, BL.target_length(rows[c][2], cfg)) for c in ids]
    return len(rl.clip_ids), lengths, read, fields, lambda: dict(clipped), {"scipy": scipy.__version__}


PLANS = {"cremad": plan_cremad, "meld": plan_meld, "ravdess": plan_ravdess}


def main(argv=None):
    ap = argparse.ArgumentParser(description="E3-T 정규화 전 AST fbank 캐시 만들기 (CREMA-D, MELD, RAVDESS)")
    ap.add_argument("--dataset", choices=DATASETS, required=True)
    ap.add_argument("--limit", type=int, default=None, help="시험용: 균등 간격으로 고른 clip 수. 기본 위치에는 쓰지 않는다")
    ap.add_argument("--out", type=Path, default=None, help="캐시 위치 (기본: 설정 값, 환경변수로 바꿀 수 있다)")
    ap.add_argument("--threads", type=int, default=1, help="torch 스레드 수 (기본 1)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    set_cpu_threads(args.threads)
    cfg = load_config(args.config)
    if not IA.is_ast(cfg):
        print(f"{args.config}는 input.kind가 ast_fbank인 설정이 아니다", file=sys.stderr)
        return 2
    default_out, protected = default_dirs(cfg, args.dataset)
    out = (args.out or default_out).resolve()
    present = [n for n in (DATA_FILE, INDEX_FILE, META_FILE) if (out / n).exists()]
    if present:
        print(f"{out}에 이미 캐시 파일이 있다 {present}. 덮어쓰지 않는다. 지우거나 다른 --out을 쓴다", file=sys.stderr)
        return 1
    if args.limit is not None and out in protected:
        print("--limit 캐시는 기본 위치에 쓰지 않는다. --out으로 다른 곳을 지정한다", file=sys.stderr)
        return 2
    root = data_root(cfg)
    n_all, _, _, _, _, _ = PLANS[args.dataset](cfg, root, [])
    if args.limit is not None and not 0 < args.limit < n_all:
        print(f"--limit은 1~{n_all - 1}이어야 한다", file=sys.stderr)
        return 2
    _, clips, read, fields, late, extra_pk = PLANS[args.dataset](cfg, root, pick(n_all, args.limit))
    selection = ({"limit": None, "partial": False, "rule": "목록 전체, 목록 순"} if args.limit is None else
                 {"limit": args.limit, "partial": True,
                  "rule": "목록 행 i * n // limit (i = 0..limit-1), 균등 간격. 시험용이며 학습(smoke 말고)과 평가에 쓰지 않는다"})
    import transformers
    fields.update({
        "dataset": args.dataset,
        "selection": selection,
        "feature_code_sha256": BL.code_digests(IA.FEATURE_CODE, BL.worktree_source),
        "torch_num_threads": args.threads,
        "packages": {**package_versions(), "transformers": transformers.__version__, **extra_pk},
        "stats_note": "index.csv의 clip별 값과 describe_all_clips는 캐시를 쓸 때 늘 남기는 감사용 값이다. 정규화와 선택에 쓰지 "
                      "않는다 (정규화는 AudioSet 고정 상수)",
    })
    print(f"데이터 루트 {root}\n출력 {out}\n{args.dataset} clip {len(clips):,}개 처리 시작"
          + (" (시험용 --limit)" if args.limit else ""))
    t0 = time.perf_counter()

    def progress(i, total):
        if i % PROGRESS_EVERY == 0 or i == total:
            print(f"  {i:,}/{total:,} ({time.perf_counter() - t0:.1f}초)", file=sys.stderr, flush=True)

    meta = IA.build_ast_cache(out, clips, cfg, fields, read, progress=progress, late_fields=late)
    dt = time.perf_counter() - t0
    d = meta["describe_all_clips"]
    print(f"완료 {dt:.1f}초 (clip당 {1000 * dt / len(clips):.1f} ms). clip {meta['n_clips']:,}개, "
          f"실제 프레임 {meta['n_frames_total']:,}개, 잘린 clip {meta['n_truncated']}개")
    print(f"정규화 전 fbank (감사용): min {d['min']:.4f}, max {d['max']:.4f}, 평균 {d['mean']:.4f}, 표준편차 {d['std']:.4f}")
    print(f"값이 모두 0인 mel 필터: {meta['zero_mel_filters']}")
    print(f"data_sha256 {meta['data_sha256']}\nindex_sha256 {meta['index_sha256']}\n"
          f"feature_config_sha256 {meta['feature_config_sha256']}\nmanifest_sha256 {meta['manifest_sha256']}")
    return 0


__all__ = ["DATASETS", "default_dirs", "main", "pick"]

if __name__ == "__main__":
    sys.exit(main())
