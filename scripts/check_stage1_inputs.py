"""입력 전체 점검 (docs/design.md 10절 단계 0). 학습은 하지 않는다.

설정, manifest, fold, soft label(meta 대조), 캐시(데이터 sha256 확인), fold별 train 통계(norm_stats.json)를 읽어 5개 fold의
train, val, test 모든 항목을 Dataset으로 하나씩 꺼내 확인한다. 하나라도 어기면 산출물을 쓰지 않고 종료 코드 1로 끝난다.
train과 val Dataset에는 soft label을 넣고 test Dataset에는 넣지 않는다 (design.md 9절).

항목마다 보는 것
  shape [1, n_mels, n_frames] (= [1, 128, 451]), float32, 모두 유한, n_real 뒤 패딩이 모두 pad_value(0),
  실제 프레임 값이 (raw - mean) / std (그 fold의 train 통계, float64로 계산)와 같음 (atol 1e-5).
  train과 val은 soft target이 float32 [6], 0 이상, 합 1(오차 1e-6), soft label 파일의 그 clip 행과 같음.
  test는 soft target이 없음.
  설정의 normalization.level이 utterance_mean(E3-L, src/level_norm.py)이면 raw 대신 clip의 바닥값이 아닌 bin 평균 m을 뺀 값으로
  위 대조를 하고, 정규화 값을 dB로 되돌린 바닥값이 아닌 bin의 평균이 0인지(오차 LEVEL_ATOL)도 본다.

산출물 (--out, 기본 outputs/stage1/)
  input_check_v2.json    fold와 역할별 clip 수, 실제 프레임 수, 패딩 프레임 수, 패딩 없는 clip 수(n_real = n_frames),
                         정규화 후 실제 프레임의 평균, 표준편차, min, max와 캐시, 통계, soft label 식별 정보.
                         시각과 경로는 넣지 않는다. v1의 full_data_check.json(3채널)은 건드리지 않는다.
같은 입력이면 바이트 단위로 같다. 이미 있고 내용이 다르면 쓰지 않고 멈춘다 (src/config.write_or_check).

사용법
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/check_stage1_inputs.py
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/check_stage1_inputs.py --cache DIR --stats FILE --out DIR
      캐시 기본값은 환경변수 LOGMEL_CACHE_DIR, 없으면 outputs/cache/logmel/이다. 통계 기본값은 outputs/stage1/norm_stats.json.
      시험용(--limit) 캐시나 통계면 캐시에 든 clip만 확인하며 결과를 기본 출력 경로에 쓰지 못한다.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.audio_features import LogMelCache, Moments, load_norm_stats  # noqa: E402
from src.config import (DEFAULT_CONFIG, cache_dir, json_bytes, load_config, package_versions, repo_path,  # noqa: E402
                        set_cpu_threads, sha256_file, write_or_check)
from src.dataset import ROLES, CremaLogMelDataset, load_folds, load_manifest  # noqa: E402
from src.level_norm import center_of, level_settings  # noqa: E402
from src.soft_labels import SUM_TOL, load_soft_labels  # noqa: E402

OUT_FILE = "input_check_v2.json"
ATOL = 1e-5        # 실제 프레임 값과 (raw - mean) / std의 허용 오차
LEVEL_ATOL = 1e-3  # E3-L: 정규화 값을 dB로 되돌린 바닥값이 아닌 bin 평균(0이어야 한다)의 허용 오차 (dB)
MAX_SHOWN = 20     # 출력할 위반 예의 최대 수


def check_soft(it, soft, role):
    """soft target 위반 목록. train과 val은 파일의 행과 같아야 하고 test는 없어야 한다."""
    if role == "test":
        return ["test 항목에 soft target이 있음"] if "soft" in it else []
    q = it.get("soft")
    if q is None:
        return ["soft target이 없음"]
    bad = []
    if q.dtype != torch.float32 or tuple(q.shape) != (soft.probs.shape[1],):
        bad.append(f"soft target dtype {q.dtype}, shape {tuple(q.shape)}")
    elif not torch.isfinite(q).all() or (q < 0).any() or abs(float(q.double().sum()) - 1.0) > SUM_TOL:
        bad.append("soft target이 유한하지 않거나 음수이거나 합이 1이 아님")
    elif not np.array_equal(q.numpy(), soft.of(it["clip_id"])):
        bad.append("soft target이 soft label 파일의 행과 다름")
    return bad


def check_level(it, raw, st, level):
    """E3-L 항목의 위반 목록. 정규화 값을 dB로 되돌린 x * std + mean의 바닥값이 아닌 bin 평균이 0인지 (m을 뺐는지)."""
    keep = raw.astype(np.float64) > level["floor_db"] + level["floor_atol"]
    if not keep.any():
        return []
    db = it["x"][0, :, :it["n_real"]].numpy().astype(np.float64) * st.std + st.mean
    err = abs(float(db[keep].mean()))
    return [] if err < LEVEL_ATOL else [f"바닥값이 아닌 bin 평균 {err:.3g} dB (0이어야 한다)"]


def check_item(it, raw, st, shape, pad_value):
    """항목 하나의 위반 목록 (없으면 빈 목록)."""
    x, k = it["x"], it["n_real"]
    if tuple(x.shape) != shape:
        return [f"shape {tuple(x.shape)} != {shape}"]
    bad = []
    if x.dtype != torch.float32:
        bad.append(f"dtype {x.dtype}")
    if not torch.isfinite(x).all():
        bad.append("NaN이나 Inf")
    if raw.shape != (shape[1], k) or not 1 <= k <= shape[2]:
        bad.append(f"n_real {k}가 캐시 {raw.shape}나 1~{shape[2]}와 맞지 않음")
        return bad
    if not (x[:, :, k:] == pad_value).all():
        bad.append("n_real 뒤 패딩이 pad_value가 아님")
    want = (raw.astype(np.float64) - st.mean) / st.std
    err = float(np.abs(x[0, :, :k].numpy().astype(np.float64) - want).max())
    if not err < ATOL:
        bad.append(f"정규화 값 오차 {err:.3g}")
    return bad


def main():
    ap = argparse.ArgumentParser(description="입력 전체 점검 (design.md 10절 단계 0)")
    ap.add_argument("--cache", type=Path, default=None, help="캐시 위치 (기본: LOGMEL_CACHE_DIR, 없으면 설정의 cache.dir)")
    ap.add_argument("--stats", type=Path, default=None, help="norm_stats.json (기본: 설정의 cache.stage1_dir 아래)")
    ap.add_argument("--out", type=Path, default=None, help="출력 위치 (기본: 설정의 cache.stage1_dir)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()
    set_cpu_threads(1)
    cfg = load_config(args.config)
    default_out = repo_path(cfg["cache"]["stage1_dir"]).resolve()
    out = (args.out or default_out).resolve()
    cdir = (args.cache or cache_dir(cfg)).resolve()
    stats_path = (args.stats or default_out / "norm_stats.json").resolve()

    manifest = load_manifest(cfg)
    folds = load_folds(cfg, manifest)
    soft = load_soft_labels(cfg, manifest)
    cache = LogMelCache(cdir, cfg, manifest.sha256, verify_data=True)
    stats_doc = json.loads(stats_path.read_text(encoding="utf-8"))
    partial = bool(cache.partial or stats_doc.get("partial_cache", False))
    if partial:
        if out == default_out:
            sys.exit("시험용(--limit) 캐시나 통계의 점검 결과는 기본 출력 경로에 쓰지 않는다. --out으로 다른 곳을 지정한다")
        print("주의: 시험용 캐시나 통계다. 캐시에 든 clip만 확인한다.")
    f, nz = cfg["features"], cfg["normalization"]
    n_frames = f["n_frames"]
    shape = (1, f["n_mels"], n_frames)
    floor_db = f["log_multiplier"] * math.log10(f["log_floor"])
    level, center = level_settings(cfg), center_of(cfg)  # E3-L이 아니면 둘 다 None
    print(f"캐시 {cdir}: clip {len(cache):,}개, 데이터 sha256 확인")
    print(f"통계 {stats_path}")

    t0 = time.perf_counter()
    failures, entries = [], []
    for fold in folds:
        st = load_norm_stats(stats_path, fold.fold_id)
        e = {"fold_id": fold.fold_id, "stats_mean": st.mean, "stats_std": st.std, "stats_complete": st.complete,
             "train_clip_list_sha256": st.clip_list_sha256, "log_floor_db_in_sigma": (floor_db - st.mean) / st.std}
        if level is not None:  # 바닥값 bin은 clip마다 -100 - m이라 위 값은 m = 0일 때의 위치다
            e["log_floor_db_in_sigma_rule"] = "m = 0인 clip의 바닥값 위치. E3-L에서 바닥값 bin은 clip마다 -100 - m이다"
        n_fold = 0
        for role in ROLES:
            ids = [c for c in manifest.clips_of(fold.speakers(role)) if c in cache] if partial else None
            ds = CremaLogMelDataset(cfg, fold, role, manifest, cache, st, clip_ids=ids, allow_incomplete_stats=partial,
                                    soft_labels=None if role == "test" else soft)
            acc, n_real, n_pad, n_nopad = None, 0, 0, 0
            for i in range(len(ds)):
                it = ds[i]
                raw = cache.get(it["clip_id"])
                ref = raw if center is None else center(raw)
                bad = check_item(it, ref, st, shape, nz["pad_value"]) + check_soft(it, soft, role)
                if level is not None and not bad:
                    bad = check_level(it, raw, st, level)
                if bad:
                    failures.append(f"fold {fold.fold_id} {role} {it['clip_id']}: {', '.join(bad)}")
                    continue
                k = it["n_real"]
                m = Moments.of(it["x"][0, :, :k].numpy())
                acc = m if acc is None else acc.merge(m)
                n_real += k
                n_pad += n_frames - k
                n_nopad += int(k == n_frames)
            n_fold += len(ds)
            e[role] = {"n_clips": len(ds), "n_real_frames": n_real, "n_pad_frames": n_pad, "n_clips_no_pad": n_nopad,
                       "norm_mean": acc.mean if acc else None, "norm_std": acc.std if acc else None,
                       "norm_min": acc.min if acc else None, "norm_max": acc.max if acc else None}
        if not partial and n_fold != len(manifest):
            failures.append(f"fold {fold.fold_id}: 세 역할의 clip 수 합 {n_fold}가 manifest {len(manifest)}와 다르다")
        entries.append(e)
        print(f"  fold {fold.fold_id} ({time.perf_counter() - t0:.0f}초) " + ", ".join(
            f"{r} {e[r]['n_clips']:,}개 평균 {e[r]['norm_mean']:.4f} 표준편차 {e[r]['norm_std']:.4f} "
            f"패딩 없음 {e[r]['n_clips_no_pad']}" for r in ROLES if e[r]["norm_mean"] is not None), flush=True)

    if failures:
        print(f"\nFAIL 위반 {len(failures)}건 (처음 {min(len(failures), MAX_SHOWN)}건):")
        for msg in failures[:MAX_SHOWN]:
            print("  " + msg)
        sys.exit(1)

    doc = {
        "note": "fold와 역할별로 Dataset의 모든 항목을 꺼내 확인했다. 실제 프레임은 그 fold의 train 통계로 정규화한 값이다. "
                "scripts/check_stage1_inputs.py 산출물. 시각과 경로는 넣지 않는다",
        "checks": f"shape {list(shape)}, float32, 유한, n_real 뒤는 모두 pad_value({nz['pad_value']}), "
                  f"실제 프레임 값이 (raw - mean) / std와 같음 (atol {ATOL}). train과 val의 soft target이 파일의 행과 같고 "
                  f"합이 1 (오차 {SUM_TOL}), test에는 soft target이 없음",
        **({"level_checks": f"normalization.level {level['level']}: 위 raw는 clip의 바닥값이 아닌 bin 평균 m을 뺀 값이다. "
                            f"정규화 값을 dB로 되돌린 바닥값이 아닌 bin의 평균이 0 (오차 {LEVEL_ATOL} dB)",
            "normalization_level": level} if level is not None else {}),  # E3-L만 (v2 파일은 그대로)
        "result": "모든 항목 통과",
        "partial": partial,
        **({"warning": "시험용 캐시나 통계로 확인했다. 캐시에 든 clip만 확인했다"} if partial else {}),
        "cache": {k: cache.meta[k] for k in ("cache_format", "data_sha256", "index_sha256", "feature_config_sha256",
                                             "manifest_sha256", "n_clips", "n_frames_total", "selection")},
        "norm_stats_sha256": sha256_file(stats_path),
        "soft_labels_sha256": soft.sha256,
        "n_frames": n_frames,
        "packages": package_versions(),
        "folds": entries,
    }
    try:
        done = write_or_check({out / OUT_FILE: json_bytes(doc)})
    except FileExistsError as err:
        sys.exit(f"FAIL {err}")
    for p, wrote in done.items():
        print(("씀: " if wrote else "이미 같은 내용이 있어 쓰지 않았다: ") + str(p))
    print(f"모든 항목 통과 ({time.perf_counter() - t0:.0f}초)")


if __name__ == "__main__":
    main()
