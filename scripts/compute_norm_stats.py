"""fold별 train 정규화 통계 계산과 검증 (v1에서 가져와 고정, docs/design.md 2절, 3절).

캐시(scripts/build_logmel_cache.py 산출물)에서 5개 fold 각각의 train clip 실제 프레임만으로 전역 scalar 평균과
표준편차(ddof=0)를 계산한다. val과 test clip은 통계에 넣지 않는다 (src/audio_features.compute_norm_stats가 강제한다).
설정에 e1 절이 있으면(configs/e1_p1.yaml) 평가 문장 clip도 넣지 않고 그 규칙을 clip_filter로 남긴다. 출력 위치는 설정의
cache.stage1_dir다 (E1은 outputs/stage1/e1/, E3-L은 outputs/stage1/e3_l/).
설정의 normalization.level이 utterance_mean이면(configs/e3_l.yaml, docs/design.md 14.5) clip마다 바닥값이 아닌 bin의 평균을 뺀
값으로 통계를 계산하고(src/level_norm.py), 파일에 normalization_level 절과 fold별 normalization_level, level_settings_sha256,
level_m(train clip의 m 기술 통계, 감사용)을 더 남긴다. level이 none이면 v2와 바이트 단위로 같은 파일을 낸다.
캐시를 열 때 전처리 설정 해시, manifest sha256, 데이터와 색인 sha256을 확인하고 clip별 충분통계를 데이터에서 다시 계산해 대조한다.

캐시 위치 기본값은 환경변수 LOGMEL_CACHE_DIR, 없으면 outputs/cache/logmel/이다.

산출물 (--out, 기본 outputs/stage1/)
  norm_stats.json   fold별 통계와 계산에 쓴 train clip 목록의 sha256, 캐시 식별 정보
  norm_stats.csv    같은 내용의 표
같은 입력이면 바이트 단위로 같다. 이미 있고 내용이 다르면 아무것도 쓰지 않고 멈춘다 (src/config.write_or_check).

사용법
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/compute_norm_stats.py
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/compute_norm_stats.py --cache DIR --out DIR
      --limit 캐시(시험용)는 기본 출력 경로에 쓰지 못한다. 시험용 결과에는 partial_cache = true와 경고가 들어간다.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.audio_features import LogMelCache, compute_norm_stats  # noqa: E402
from src.config import (DEFAULT_CONFIG, cache_dir, json_bytes, load_config, package_versions, repo_path,  # noqa: E402
                        set_cpu_threads, write_or_check)
from src.dataset import load_folds, load_manifest  # noqa: E402
from src.level_norm import (LEVEL_NONE, RULE, compute_level_norm_stats, describe_m, level_of,  # noqa: E402
                            level_settings, settings_sha256)

CSV_COLUMNS = ("fold_id", "n_clips", "n_train_clips_in_fold", "complete", "n_real_frames", "n_pad_frames",
               "n_values", "mean", "std", "raw_min", "raw_max", "clip_list_sha256", "n_val_clips", "n_test_clips")


def main():
    ap = argparse.ArgumentParser(description="fold별 train 정규화 통계")
    ap.add_argument("--cache", type=Path, default=None, help="캐시 위치 (기본: LOGMEL_CACHE_DIR, 없으면 설정의 cache.dir)")
    ap.add_argument("--out", type=Path, default=None, help="출력 위치 (기본: 설정의 cache.stage1_dir)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()
    set_cpu_threads(1)
    cfg = load_config(args.config)
    default_out = repo_path(cfg["cache"]["stage1_dir"]).resolve()
    out = (args.out or default_out).resolve()
    cdir = (args.cache or cache_dir(cfg)).resolve()

    manifest = load_manifest(cfg)
    folds = load_folds(cfg, manifest)
    cache = LogMelCache(cdir, cfg, manifest.sha256, verify_data=True)
    cache.verify_clip_stats()
    print(f"캐시 {cdir}: clip {len(cache):,}개, 데이터와 색인 sha256 일치, clip별 통계 재계산 일치")
    if cache.partial:
        if out == default_out:
            sys.exit("시험용(--limit) 캐시의 통계는 기본 출력 경로에 쓰지 않는다. --out으로 다른 곳을 지정한다")
        print("주의: 시험용 캐시다. fold 통계는 캐시에 든 train clip만으로 계산되며 실제 값이 아니다.")

    level, memo = level_of(cfg), {}
    entries = []
    for fold in folds:
        ids = None
        if cache.partial:
            ids = [c for c in manifest.clips_of(fold.train) if c in cache]
        if level == LEVEL_NONE:
            st = compute_norm_stats(cache, fold, manifest, ids)
        else:
            st = compute_level_norm_stats(cache, fold, manifest, cfg, ids, memo)
        e = st.to_dict()
        if level != LEVEL_NONE:  # 감사용. 정규화에 쓰지 않는다
            e["level_m"] = describe_m(cache, sorted(ids if ids is not None else manifest.clips_of(fold.train)), cfg)
        e["n_val_clips"] = len(manifest.clips_of(fold.val))   # 참고용. 통계에 넣지 않았다
        e["n_test_clips"] = len(manifest.clips_of(fold.test))  # 참고용. 통계에 넣지 않았다
        entries.append(e)

    doc = {
        "note": "fold train clip 실제 프레임의 전역 scalar 평균과 표준편차(ddof=0). val과 test clip은 넣지 않았다. "
                "scripts/compute_norm_stats.py 산출물. 시각과 경로는 넣지 않는다",
        "partial_cache": cache.partial,
        **({"warning": "시험용(--limit) 캐시로 계산했다. train clip 일부만 썼으므로 학습에 쓰지 않는다"}
           if cache.partial else {}),
        "rule": "n_values = 실제 프레임 수 x n_mels. 패딩 프레임(n_frames - n_real)은 넣지 않았다. clip별 (개수, 평균, "
                "편차 제곱합)을 clip_id 순으로 float64에서 합쳤다. clip_list_sha256은 정렬한 clip_id를 줄바꿈으로 이어 쓴 "
                "UTF-8 바이트(끝 줄바꿈 포함)의 sha256",
        "cache": {k: cache.meta[k] for k in ("cache_format", "feature_config_sha256", "manifest_sha256", "data_sha256",
                                             "index_sha256", "n_clips", "n_frames_total", "selection")},
        "fold_files_sha256": {str(f.fold_id): f.sha256 for f in folds},
        **({"clip_filter": manifest.clip_filter} if manifest.clip_filter is not None else {}),  # E1만 (v2 파일은 그대로)
        **({"normalization_level": {**level_settings(cfg), "settings_sha256": settings_sha256(cfg), "rule": RULE,
                                    "note": "통계(mean, std, raw_min, raw_max)는 m을 뺀 값으로 계산했다. level_m은 fold "
                                            "train clip의 m(dB) 기술 통계이며 정규화에 쓰지 않는다"}}
           if level != LEVEL_NONE else {}),  # E3-L만 (v2 파일은 그대로)
        "n_frames": cfg["features"]["n_frames"],
        "packages": package_versions(),
        "folds": entries,
    }
    columns = CSV_COLUMNS + (() if level == LEVEL_NONE else ("normalization_level",))
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(columns)
    for e in entries:
        w.writerow([repr(e[k]) if isinstance(e[k], float) else e[k] for k in columns])
    try:
        done = write_or_check({out / "norm_stats.json": json_bytes(doc),
                               out / "norm_stats.csv": buf.getvalue().encode("utf-8")})
    except FileExistsError as e:
        sys.exit(f"FAIL {e}")
    for p, wrote in done.items():
        print(("씀: " if wrote else "이미 같은 내용이 있어 쓰지 않았다: ") + str(p))

    if level != LEVEL_NONE:
        print(f"\nnormalization.level {level}: 통계는 clip마다 바닥값이 아닌 bin 평균 m을 뺀 값으로 계산했다")
        for e in entries:
            d = e["level_m"]
            print(f"  fold {e['fold_id']} train clip m: 평균 {d['mean']:.4f}, 표준편차 {d['std']:.4f}, min {d['min']:.4f}, "
                  f"max {d['max']:.4f}, 바닥값만 있는 clip {d['n_clips_without_nonfloor_bin']}")
    print("\nfold, train clip(사용/전체), 실제 프레임, 패딩 프레임, 평균, 표준편차, min, max, val clip, test clip")
    for e in entries:
        print(f"  {e['fold_id']}  {e['n_clips']:,}/{e['n_train_clips_in_fold']:,}  {e['n_real_frames']:,}  "
              f"{e['n_pad_frames']:,}  {e['mean']:.4f}  {e['std']:.4f}  {e['raw_min']:.2f}  {e['raw_max']:.2f}  "
              f"{e['n_val_clips']:,}  {e['n_test_clips']:,}")


if __name__ == "__main__":
    main()
