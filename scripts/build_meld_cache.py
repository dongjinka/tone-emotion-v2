"""MELD test 평가 목록의 정규화 전 log-mel 캐시 만들기 (docs/design.md 8절 보조 평가, 9절).

CREMA-D 캐시(scripts/build_logmel_cache.py)와 같은 함수(src.audio_features.build_cache)와 같은 설정(audio, features)으로
만든다. 그래서 전처리 설정 해시(feature_config_sha256)가 CREMA-D 캐시와 같다. 길이는 evaluation.meld_max_seconds(4.5초)이고
audio.max_samples와 같아야 한다 (다르면 멈춘다). 넘는 발화는 앞에서부터 자르고 짧은 발화는 파형을 패딩하지 않는다.
정규화는 하지 않는다. 평가 때 각 모델이 학습한 fold의 train 통계로 정규화한다 (src/evaluate.py). MELD의 정규화 통계는
계산하지 않는다. 캐시의 index.csv와 meta.json에는 build_cache가 늘 쓰는 감사용 기술 통계(clip별 값 개수, 평균, min, max와
전체 요약)가 들어가지만 정규화와 어떤 선택에도 쓰지 않으며 src/evaluate.py는 이 값을 읽지 않는다.

입력 (읽기만): 설정의 evaluation.meld_list와 evaluation.meld_meta(scripts/build_meld_list.py로 고정한 목록. 목록의 sha256이
meta와 같아야 한다), 목록에 있는 WAV, splits/meld_test_sha256.txt (WAV sha256 대조). MELD train과 dev는 열지 않는다.
캐시 meta의 manifest_sha256 자리에는 MELD 평가 목록 파일의 sha256을 쓴다 (src.audio_features.LogMelCache가 대조한다).

산출물 (--out, 기본은 환경변수 evaluation.meld_cache_dir_env(MELD_LOGMEL_CACHE_DIR), 없으면 evaluation.meld_cache_dir)
  logmel.npy, index.csv, meta.json   같은 입력이면 바이트 단위로 같다. 이미 있으면 덮어쓰지 않고 멈춘다.

사용법 (저장소 루트에서. CPU 스레드 1개)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/build_meld_cache.py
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
from src.config import (DEFAULT_CONFIG, data_root, load_config, package_versions, repo_path,  # noqa: E402
                        set_cpu_threads, sha256_file)
from src.meld import check_meld_length, load_meld_list, meld_cache_dir  # noqa: E402

SHA_LIST = "splits/meld_test_sha256.txt"
LIST_KIND = "meld_test_eval_list"


def read_sha_list(path):
    """{clip_id: sha256}. 줄 형식 'sha256  파일명.wav'."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        h, name = line.split("  ", 1)
        out[name[:-4]] = h
    return out


def main(argv=None, *, root=None, sha_list=None, list_path=None, meta_path=None):
    """종료 코드. root, sha_list, list_path, meta_path는 테스트 전용이다 (명령행에는 없다)."""
    ap = argparse.ArgumentParser(description="MELD test 평가 목록의 정규화 전 log-mel 캐시 만들기")
    ap.add_argument("--out", type=Path, default=None, help="캐시 위치 (기본: MELD_LOGMEL_CACHE_DIR, 없으면 설정 값)")
    ap.add_argument("--threads", type=int, default=1, help="torch 스레드 수 (기본 1)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args(argv)
    set_cpu_threads(args.threads)
    cfg = load_config(args.config)
    check_meld_length(cfg)
    out = (args.out or meld_cache_dir(cfg)).resolve()
    present = [n for n in (DATA_FILE, INDEX_FILE, META_FILE) if (out / n).exists()]
    if present:
        print(f"{out}에 이미 캐시 파일이 있다 {present}. 덮어쓰지 않는다", file=sys.stderr)
        return 1
    ev = cfg["evaluation"]
    ml = load_meld_list(cfg, list_path, meta_path)
    root = Path(root) if root is not None else data_root(cfg)
    sp = Path(sha_list) if sha_list is not None else repo_path(SHA_LIST)
    expected = read_sha_list(sp)
    clips = [(cid, root / rel) for cid, rel in zip(ml.clip_ids, ml.wav_path)]
    meta_fields = {
        "manifest_sha256": ml.sha256,
        "manifest_kind": LIST_KIND,
        "manifest_file": ml.path.name,
        "wav_sha256_list": SHA_LIST,
        "wav_sha256_list_sha256": sha256_file(sp),
        "selection": {"limit": None, "partial": False, "rule": "MELD test 평가 목록 전체, 목록 순"},
        "max_seconds": ev["meld_max_seconds"],
        "torch_num_threads": args.threads,
        "packages": package_versions(),
        "stats_note": "index.csv의 clip별 값과 describe_all_clips는 build_cache가 늘 쓰는 감사용 값이다. 정규화와 선택에 쓰지 않는다",
    }
    print(f"데이터 루트 {root}\n출력 {out}\nclip {len(clips):,}개 처리 시작")
    t0 = time.perf_counter()
    meta = build_cache(out, clips, cfg, expected, meta_fields)
    print(f"완료 {time.perf_counter() - t0:.1f}초. clip {meta['n_clips']:,}개, 실제 프레임 {meta['n_frames_total']:,}개, "
          f"잘린 발화 {meta['n_truncated']}개")
    print(f"data_sha256 {meta['data_sha256']}\nindex_sha256 {meta['index_sha256']}\n"
          f"feature_config_sha256 {meta['feature_config_sha256']}\nmanifest_sha256 (MELD 평가 목록) {ml.sha256}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
