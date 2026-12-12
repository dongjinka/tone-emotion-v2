"""입력 음량 차이 진단 (사후 진단). zero-shot 점수가 낮은 이유 가운데 입력 level 차이가 얼마나 되는지 숫자로만 본다.

이 스크립트는 v2 결과를 본 뒤 만든 사후 진단이다. 여기서 나온 숫자로는 모델, 체크포인트, 전처리, 하이퍼파라미터를
아무것도 고르지 않고 판정에도 쓰지 않는다. 정의된 변형은 아래 level 하나뿐이고 결과를 보고 바꾸지 않는다.

대상: run group final_p1의 모델 A best.pt 15개 (fold 5개 x seed 2026, 2027, 2028). 다시 학습하지 않는다.
데이터: RAVDESS 평가 목록 1,056개, MELD test 평가 목록 2,294개. 라벨은 점수 계산에만 쓴다.
조건
  orig: 기존 평가와 같은 입력이다. 같은 캐시, 같은 자르기와 패딩, 모델이 학습한 fold의 train 통계 정규화, n_real 마스킹.
    src.meld.MeldLogMelDataset과 src.evaluate.infer를 그대로 쓴다. 15개 모델 평균 Macro-F1이 기록값(RAVDESS
    ravdess_p1_by_model.csv, MELD meld_metrics_by_model.csv의 모델 A)과 1e-4 안에서 같아야 level을 계산한다.
    다르면 아무것도 쓰지 않고 멈춘다 (종료 코드 3).
  level: 정규화 전 clip의 실제 프레임에 clip마다 상수 c (dB)를 더한다. c는 바닥값(log_floor에서 나오는 -100 dB)이 아닌
    bin의 평균이 CREMA-D 기준 level이 되게 정한다. 기준 level은 CREMA-D 캐시 전체 clip(6,783개)에서 같은 방식(바닥값이
    아닌 bin의 clip 평균)으로 구한 clip 평균의 중앙값이다. 라벨과 예측은 쓰지 않는다. 바닥값 bin은 바닥값 그대로 두고,
    더한 뒤 바닥값보다 작아지는 bin은 바닥값으로 자른다 (파형 이득 변화와 같은 처리, 개수를 기록한다). 패딩, 정규화 통계,
    마스킹은 orig와 같다.
지표: 모델마다 Macro-F1, UAR, accuracy, 클래스별 F1과 recall (src.eval_stats.cm_metrics, 클래스 6개). seed 값은 그 seed의
  fold 5개 평균, mean은 모델 15개 평균. 예측 분포는 15개 모델의 예측을 합친 비율이다.
산출물: --out-dir에 level_shift_diag.json(모든 숫자)과 level_shift_diag_predictions.csv(예측과 확률). 하나라도 이미 있으면
  계산하지 않고 멈춘다 (덮어쓰지 않는다).

사용법 (저장소 루트에서, CPU 스레드 1개)
  LOGMEL_CACHE_DIR=<CREMA-D 캐시> MELD_LOGMEL_CACHE_DIR=<MELD 캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      uv run python scripts/diag_level_shift.py --backup-dir <vast_backups/v2_final_...> --out-dir <저장소 밖 폴더>
"""
import argparse
import csv
import io
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import build_ravdess_list as BL  # noqa: E402
import src.evaluate as E  # noqa: E402
import src.train as T  # noqa: E402
from src.audio_features import LogMelCache, load_norm_stats  # noqa: E402
from src.config import cache_dir, json_bytes, repo_path, set_cpu_threads, sha256_bytes, sha256_file  # noqa: E402
from src.dataset import load_manifest, make_input  # noqa: E402
from src.eval_stats import _safe_div, cm_metrics  # noqa: E402
from src.meld import MeldLogMelDataset, load_meld_list, meld_cache_dir  # noqa: E402

RUN_GROUP, MODEL = "final_p1", "A"
CONFIG = "configs/v2_p1.yaml"
DATASETS = ("ravdess", "meld")
CONDITIONS = ("orig", "level")
TOL = 1e-4
OUT_JSON, OUT_PRED = "level_shift_diag.json", "level_shift_diag_predictions.csv"
EXIT_OK, EXIT_REFUSED, EXIT_SANITY = 0, 2, 3


class DiagError(RuntimeError):
    pass


# ---------- level ----------
def floor_value(cfg):
    """LogMel이 바닥값 bin에 쓰는 float32 값 (log_multiplier * log10(log_floor), float32 계산)."""
    f = cfg["features"]
    v = f["log_multiplier"] * torch.log10(torch.zeros(1, dtype=torch.float32).clamp_min(f["log_floor"]))
    return np.float32(v.item())


def clip_levels(cache, floor):
    """clip별 (전체 bin 평균, 바닥값이 아닌 bin 평균, 바닥값 bin 수, 전체 bin 수). 캐시 순서."""
    out = []
    for c in cache.clip_ids:
        raw = cache.get(c)
        m = raw != floor
        n_nf = int(m.sum())
        x = raw.astype(np.float64)
        out.append((float(x.mean()), float(x[m].mean()) if n_nf else float("nan"), raw.size - n_nf, raw.size))
    return out


def level_summary(levels):
    a = np.array([r[0] for r in levels])
    nf = np.array([r[1] for r in levels])
    n_floor, n_all = sum(r[2] for r in levels), sum(r[3] for r in levels)
    return {"n_clips": len(levels), "median_clip_mean_all_bins": float(np.median(a)),
            "median_clip_mean_nonfloor": float(np.nanmedian(nf)),
            "p05_clip_mean_nonfloor": float(np.nanpercentile(nf, 5)),
            "p95_clip_mean_nonfloor": float(np.nanpercentile(nf, 95)),
            "floor_bin_fraction": n_floor / n_all, "clips_all_floor": int(np.isnan(nf).sum())}


def shift_raw(raw, c, floor):
    """바닥값이 아닌 bin에 c를 더하고 바닥값 아래로 내려간 bin은 바닥값으로 자른다. (float64 배열, 잘린 bin 수)."""
    x = raw.astype(np.float64)
    m = raw != floor
    y = x + c
    clipped = m & (y < float(floor))
    out = np.where(m, np.maximum(y, float(floor)), x)
    return out, int(clipped.sum())


def compute_shifts(cache, levels, ref, floor):
    """clip별 c = ref - (바닥값이 아닌 bin 평균). 바닥값만 있는 clip은 0. 적용 뒤 확인 값도 낸다."""
    shifts, clipped, dev = {}, 0, []
    for c, r in zip(cache.clip_ids, levels):
        s = 0.0 if np.isnan(r[1]) else ref - r[1]
        shifts[c] = s
        raw = cache.get(c)
        y, k = shift_raw(raw, s, floor)
        clipped += k
        m = y != float(floor)
        if m.any():
            dev.append(abs(float(y[m].mean()) - ref))
    v = np.array(list(shifts.values()))
    return shifts, {"c_median": float(np.median(v)), "c_p05": float(np.percentile(v, 5)),
                    "c_p95": float(np.percentile(v, 95)), "c_min": float(v.min()), "c_max": float(v.max()),
                    "bins_clipped_to_floor": clipped,
                    "max_abs_nonfloor_mean_minus_ref_after_shift": float(max(dev)) if dev else None}


class LevelShiftDataset(MeldLogMelDataset):
    """MeldLogMelDataset과 같고 정규화 전에 clip별 상수 c를 더한다 (바닥값 bin과 패딩은 그대로)."""

    def __init__(self, cfg, lst, cache, stats, fold_id, shifts, floor):
        super().__init__(cfg, lst, cache, stats, fold_id)
        self.shifts, self.floor = shifts, floor

    def __getitem__(self, i):
        c = self.clip_ids[i]
        raw, _ = shift_raw(self.cache.get(c), self.shifts[c], self.floor)
        x = make_input(raw, self.stats.mean, self.stats.std, self.n_frames, self.pad_value)
        return {"x": x, "n_real": raw.shape[1], "label": torch.tensor(self.labels[i], dtype=torch.long), "clip_id": c}


# ---------- 지표 ----------
def model_metrics(y, p, C):
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C)
    mm = cm_metrics(cm)
    f1 = _safe_div(2.0 * np.diag(cm), cm.sum(1) + cm.sum(0))
    return {"macro_f1": float(mm["macro_f1"]), "uar": float(mm["uar"]), "accuracy": float(mm["accuracy"]),
            "f1": [float(v) for v in f1], "recall": [float(v) for v in mm["recall"]],
            "pred_counts": [int(v) for v in cm.sum(0)]}


def summarize(y, preds, names, seeds, folds):
    """preds {(fold, seed): 예측}. 모델 15개 평균, seed별 평균, 클래스별 값, 합친 예측 분포."""
    C = len(names)
    per = {k: model_metrics(y, v, C) for k, v in preds.items()}
    out = {}
    for key in ("macro_f1", "uar", "accuracy"):
        vals = [per[(f, s)][key] for s in seeds for f in folds]
        out[key] = {"mean": float(np.mean(vals)), "models_std_ddof1": float(np.std(vals, ddof=1)),
                    "by_seed": {str(s): float(np.mean([per[(f, s)][key] for f in folds])) for s in seeds}}
    out["macro_f1"]["by_model"] = {f"fold{f}_seed{s}": per[(f, s)]["macro_f1"] for s in seeds for f in folds}
    for key in ("f1", "recall"):
        arr = np.array([per[k][key] for k in per])
        out[f"per_class_{key}_mean"] = {n: float(v) for n, v in zip(names, arr.mean(0))}
    pc = np.array([per[k]["pred_counts"] for k in per]).sum(0)
    out["pred_distribution"] = {n: float(v) for n, v in zip(names, pc / pc.sum())}
    tc = np.bincount(y, minlength=C)
    out["true_distribution"] = {n: float(v) for n, v in zip(names, tc / tc.sum())}
    return out


def recorded_values(backup):
    """기록된 모델 A의 모델별 Macro-F1과 예측. RAVDESS는 ravdess_p1, MELD는 final_p1 evaluation."""
    def rows(p):
        with open(p, encoding="utf-8", newline="") as fp:
            return list(csv.DictReader(fp))
    rv = backup / "ravdess_eval"
    ev = backup / "runs" / RUN_GROUP / "evaluation"
    f1 = {"ravdess": {(int(r["fold"]), int(r["seed"])): float(r["macro_f1"])
                      for r in rows(rv / "ravdess_p1_by_model.csv") if r["subset"] == "ravdess" and r["model"] == MODEL},
          "meld": {(int(r["fold"]), int(r["seed"])): float(r["macro_f1"])
                   for r in rows(ev / "meld_metrics_by_model.csv") if r["model"] == MODEL}}
    pred = {}
    for ds, p in (("ravdess", rv / "ravdess_p1_predictions.csv"), ("meld", ev / "meld_predictions.csv")):
        d = {}
        for r in rows(p):
            if r["model"] == MODEL:
                d.setdefault((int(r["fold"]), int(r["seed"])), {})[r["clip_id"]] = int(r["pred_label_id"])
        pred[ds] = d
    files = {"ravdess_by_model": rv / "ravdess_p1_by_model.csv", "ravdess_predictions": rv / "ravdess_p1_predictions.csv",
             "meld_by_model": ev / "meld_metrics_by_model.csv", "meld_predictions": ev / "meld_predictions.csv"}
    return f1, pred, {k: {"name": v.name, "sha256": sha256_file(v)} for k, v in files.items()}


def git_state():
    def g(*a):
        r = subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    st = g("status", "--porcelain")
    return {"commit": g("rev-parse", "HEAD"), "status_lines": st.splitlines() if st else []}


# ---------- 실행 ----------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python scripts/diag_level_shift.py", description=__doc__.splitlines()[0])
    ap.add_argument("--backup-dir", type=Path, required=True, help="runs/final_p1과 ravdess_eval이 있는 백업 폴더")
    ap.add_argument("--out-dir", type=Path, required=True, help="산출물 폴더 (저장소 밖). 같은 이름 파일이 있으면 멈춘다")
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    backup = args.backup_dir.resolve()
    out_dir = args.out_dir.resolve()
    outs = [out_dir / OUT_JSON, out_dir / OUT_PRED]
    present = [str(p) for p in outs if p.exists()]
    if present:
        print(f"멈춤: {present}가 이미 있다. 덮어쓰지 않는다", file=sys.stderr)
        return EXIT_REFUSED

    cfg, cfg_bytes, cfg_sha = E._config(repo_path(CONFIG))
    set_cpu_threads(cfg["runtime"]["torch_threads"])
    det = T.set_determinism(cfg)
    device = torch.device("cpu")
    names = list(cfg["labels"]["class_names"])
    seeds, folds = list(cfg["training"]["seeds"]), list(range(cfg["data"]["n_folds"]))
    group = backup / "runs" / RUN_GROUP
    pmeta = json.loads((group / "evaluation" / "predictions_meta.json").read_text(encoding="utf-8"))
    rec_best = {r["name"]: r["best_sha256"] for r in pmeta["runs"]}

    # 입력 확인: 실행의 설정 사본, best.pt, 정규화 통계 파일이 기록과 같다
    for f in folds:
        for s in seeds:
            d = group / T.run_name(f, s, MODEL)
            if (d / "config.yaml").read_bytes() != cfg_bytes:
                raise DiagError(f"{d.name}: config.yaml이 {CONFIG}와 다르다")
    stats_path = repo_path(cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
    stats_sha = sha256_file(stats_path)
    if stats_sha != pmeta["data"]["norm_stats_file_sha256"]:
        raise DiagError("norm_stats.json sha256이 predictions_meta.json의 기록과 다르다")
    stats = {f: load_norm_stats(stats_path, f) for f in folds}

    # 캐시 (데이터 sha256 확인)
    manifest = load_manifest(cfg)
    crema = LogMelCache(cache_dir(cfg), cfg, manifest.sha256, verify_data=True)
    rlist = BL.load_ravdess_list(cfg)
    rcache = LogMelCache(BL.ravdess_cache_dir(), cfg, rlist.sha256, verify_data=True)
    mlist = load_meld_list(cfg)
    mcache = LogMelCache(meld_cache_dir(cfg), cfg, mlist.sha256, verify_data=True)
    if crema.data_sha256 != pmeta["data"]["cache_data_sha256"] or \
            mcache.data_sha256 != pmeta["data"]["meld_cache_data_sha256"]:
        raise DiagError("CREMA-D나 MELD 캐시 데이터 sha256이 predictions_meta.json의 기록과 다르다")
    floor = floor_value(cfg)
    for nm, ch in (("crema", crema), ("ravdess", rcache), ("meld", mcache)):
        if np.float32(ch.meta["describe_all_clips"]["min"]) != floor:
            raise DiagError(f"{nm} 캐시 최솟값 {ch.meta['describe_all_clips']['min']}가 바닥값 {floor}와 다르다")
    print(f"캐시 확인 끝 ({time.perf_counter() - t_start:.0f}초). 바닥값 {float(floor)} dB", flush=True)

    # 기준 level과 clip별 c
    lv = {"crema": clip_levels(crema, floor), "ravdess": clip_levels(rcache, floor), "meld": clip_levels(mcache, floor)}
    ref = float(np.nanmedian([r[1] for r in lv["crema"]]))
    data = {"ravdess": (rlist, rcache), "meld": (mlist, mcache)}
    shifts, shift_info = {}, {}
    for ds, (lst, ch) in data.items():
        shifts[ds], shift_info[ds] = compute_shifts(ch, lv[ds], ref, floor)
    lev_before = {k: level_summary(v) for k, v in lv.items()}
    print(f"CREMA-D 기준 level (바닥값 아닌 bin의 clip 평균 중앙값) {ref:.4f} dB. "
          f"c 중앙값 RAVDESS {shift_info['ravdess']['c_median']:+.3f}, MELD {shift_info['meld']['c_median']:+.3f}",
          flush=True)

    bs = cfg["runtime"]["eval_batch_size"]

    def run_condition(cond):
        logits, secs = {}, []
        for s in seeds:
            for f in folds:
                name = T.run_name(f, s, MODEL)
                p = group / name / T.CKPT_DIR / T.BEST
                if sha256_file(p) != rec_best[name]:
                    raise DiagError(f"{name}: best.pt sha256이 predictions_meta.json의 기록과 다르다")
                best = T.load_checkpoint(p)
                net = E._load_model(cfg, MODEL, s, best["model_state"], device)
                del best
                for ds, (lst, ch) in data.items():
                    if cond == "orig":
                        dset = MeldLogMelDataset(cfg, lst, ch, stats[f], f)
                    else:
                        dset = LevelShiftDataset(cfg, lst, ch, stats[f], f, shifts[ds], floor)
                    t0 = time.perf_counter()
                    lg, ids = E.infer(net, dset, device, bs, 0)
                    secs.append(time.perf_counter() - t0)
                    if ids != list(lst.clip_ids) or not np.isfinite(lg).all():
                        raise DiagError(f"{name} {ds} {cond}: 예측 순서가 목록과 다르거나 logits가 유한하지 않다")
                    logits[(ds, f, s)] = lg
                del net
                print(f"[{cond}] {name} 끝 (누적 {time.perf_counter() - t_start:.0f}초)", flush=True)
        return logits, secs

    rec_f1, rec_pred, rec_files = recorded_values(backup)

    # 1단계: orig와 기록 대조
    lo, sec_o = run_condition("orig")
    sanity = {}
    for ds, (lst, _) in data.items():
        y = np.array(lst.label, dtype=np.int64)
        got = {(f, s): model_metrics(y, lo[(ds, f, s)].argmax(1), len(names))["macro_f1"] for f in folds for s in seeds}
        agree = [np.mean([rec_pred[ds][(f, s)][c] == int(v) for c, v in zip(lst.clip_ids, lo[(ds, f, s)].argmax(1))])
                 for f in folds for s in seeds]
        mg, mr = float(np.mean(list(got.values()))), float(np.mean([rec_f1[ds][k] for k in got]))
        sanity[ds] = {"orig_mean_macro_f1": mg, "recorded_mean_macro_f1": mr, "abs_diff": abs(mg - mr),
                      "max_abs_diff_per_model": float(max(abs(got[k] - rec_f1[ds][k]) for k in got)),
                      "prediction_agreement_min": float(min(agree)), "prediction_agreement_mean": float(np.mean(agree)),
                      "pass": abs(mg - mr) <= TOL}
        print(f"orig 대조 {ds}: 재계산 {mg:.6f}, 기록 {mr:.6f}, 차이 {abs(mg - mr):.2e}, "
              f"모델별 최대 차이 {sanity[ds]['max_abs_diff_per_model']:.2e}, 예측 일치 최소 {min(agree):.5f}", flush=True)
    if not all(v["pass"] for v in sanity.values()):
        print(f"멈춤: orig 평균 Macro-F1이 기록과 {TOL} 안에서 같지 않다. level은 계산하지 않았고 아무것도 쓰지 않았다\n"
              + json.dumps(sanity, ensure_ascii=False, indent=1), file=sys.stderr)
        return EXIT_SANITY

    # 2단계: level
    ll, sec_l = run_condition("level")
    logits = {"orig": lo, "level": ll}

    results, pred_rows = {}, []
    for ds, (lst, _) in data.items():
        y = np.array(lst.label, dtype=np.int64)
        results[ds] = {}
        for cond in CONDITIONS:
            preds = {(f, s): logits[cond][(ds, f, s)].argmax(1) for f in folds for s in seeds}
            results[ds][cond] = summarize(y, preds, names, seeds, folds)
            for s in seeds:
                for f in folds:
                    lg = logits[cond][(ds, f, s)]
                    pr, pdx = E.softmax64(lg), lg.argmax(1)
                    for i, c in enumerate(lst.clip_ids):
                        pred_rows.append([ds, cond, c, int(y[i]), f, s, MODEL, int(pdx[i]), *pr[i].tolist()])
        o, lvl = results[ds]["orig"], results[ds]["level"]
        results[ds]["level_minus_orig"] = {
            k: {"mean": lvl[k]["mean"] - o[k]["mean"],
                "by_seed": {s: lvl[k]["by_seed"][s] - o[k]["by_seed"][s] for s in o[k]["by_seed"]}}
            for k in ("macro_f1", "uar", "accuracy")}

    cols = ["dataset", "condition", "clip_id", "label_id", "fold", "seed", "model", "pred_label_id",
            *(f"prob_{n}" for n in names)]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    w.writerows(pred_rows)
    pred_bytes = buf.getvalue().encode("utf-8")
    runtime = time.perf_counter() - t_start
    result = {
        "note": "scripts/diag_level_shift.py. 사후 진단이며 여기서 아무것도 고르지 않고 판정에 쓰지 않는다. 변형은 level 하나뿐",
        "run_group": RUN_GROUP, "model": MODEL, "n_models": len(folds) * len(seeds),
        "definition": {
            "orig": "기존 평가와 같은 입력 (src.meld.MeldLogMelDataset, fold train 통계 정규화, 오른쪽 0 패딩, n_real 마스킹)",
            "level": "정규화 전 clip의 바닥값이 아닌 bin에 c = ref - (그 bin들의 평균)을 더한다. 바닥값 bin과 패딩은 그대로, "
                     "바닥값 아래로 내려간 bin은 바닥값으로 자른다. 정규화 통계는 orig와 같다",
            "ref": "CREMA-D 캐시 전체 clip의 (바닥값이 아닌 bin 평균)의 중앙값. 라벨과 예측을 쓰지 않는다",
            "metrics": "모델마다 cm_metrics. mean = 모델 15개 평균, by_seed = 그 seed의 fold 5개 평균. 예측 분포는 15개 합",
        },
        "floor_db": float(floor), "crema_reference_level_db": ref,
        "levels_before_shift": lev_before, "shift": shift_info,
        "sanity_check": {"tolerance": TOL, **sanity, "recorded_files": rec_files},
        "results": results,
        "class_names": names,
        "counts": {"ravdess": len(rlist), "meld": len(mlist)},
        "inputs": {"config": {"name": Path(CONFIG).name, "sha256": cfg_sha},
                   "norm_stats_file_sha256": stats_sha, "manifest_sha256": manifest.sha256,
                   "crema_cache_data_sha256": crema.data_sha256, "ravdess_list_sha256": rlist.sha256,
                   "ravdess_cache_data_sha256": rcache.data_sha256, "meld_list_sha256": mlist.sha256,
                   "meld_cache_data_sha256": mcache.data_sha256,
                   "best_pt_sha256": {T.run_name(f, s, MODEL): rec_best[T.run_name(f, s, MODEL)]
                                      for s in seeds for f in folds}},
        "environment": {"code": git_state(), "packages": T.package_info(), "device": T.device_info(device),
                        "determinism": det, "batch_size": bs, "num_workers": 0},
        "runtime_seconds": {"total": runtime, "inference_orig": float(sum(sec_o)), "inference_level": float(sum(sec_l))},
        "outputs": {OUT_PRED: {"sha256": sha256_bytes(pred_bytes), "rows": len(pred_rows), "columns": cols}},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / OUT_PRED, "xb") as fp:
        fp.write(pred_bytes)
    with open(out_dir / OUT_JSON, "xb") as fp:
        fp.write(json_bytes(result))

    print(f"\nCREMA-D 기준 level {ref:.3f} dB (바닥값 {float(floor)} dB)")
    for ds in DATASETS:
        for cond in CONDITIONS:
            r = results[ds][cond]
            bys = ", ".join(f"{v:.4f}" for v in r["macro_f1"]["by_seed"].values())
            pdist = " ".join(f"{n[:3]} {v:.3f}" for n, v in r["pred_distribution"].items())
            f1s = " ".join(f"{n[:3]} {v:.3f}" for n, v in r["per_class_f1_mean"].items())
            print(f"{ds:>7} {cond:>5}  MF1 {r['macro_f1']['mean']:.4f} (seed {bys})  acc {r['accuracy']['mean']:.4f}"
                  f"\n               pred [{pdist}]\n               F1   [{f1s}]")
    print(f"썼다: {out_dir / OUT_JSON}, {out_dir / OUT_PRED}. 총 {runtime / 60:.1f}분", flush=True)
    return EXIT_OK


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (DiagError, *E.INPUT_ERRORS) as e:
        print(f"멈춤: {type(e).__name__}: {e}", file=sys.stderr)
        sys.exit(EXIT_REFUSED)
