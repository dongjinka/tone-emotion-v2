"""평가 지표 계산: cluster bootstrap 신뢰구간과 A, B paired difference (numpy만).

기준: docs/design.md 8절 (주 판정: P1 OOF Macro-F1 B - A의 화자 bootstrap CI 하한).
판정 문장은 만들지 않는다. 숫자만 계산한다. test나 MELD 점수로 무엇을 고르는 경로는 없다.

정의
  지표는 src/metrics.py와 같다 (클래스 집합은 0..C-1 전체, zero_division=0).
    Macro-F1 = 클래스별 2 tp / (support + n_pred)의 단순 평균. UAR = 정답에 있는 클래스의 recall 평균. accuracy.
  화자별 Accuracy 요약도 src.metrics.speaker_accuracy_summary와 같다 (각 화자 같은 가중치, numpy.percentile linear,
    bottom25_mean은 accuracy가 낮은 순 k = ceil(화자 수 / 4)명의 평균, std_ddof1은 화자가 2명 이상일 때).
  cluster bootstrap: cluster K개에서 K개를 복원추출한다. 추출은 numpy.random.default_rng(seed).integers(0, K, (R, K))
    한 번이다. 같은 추출을 모든 seed, 모델(A, B), 표본(S0, S1)에 똑같이 쓴다 (같은 화자 집합의 paired 비교).
    뽑힌 횟수만큼 그 cluster의 confusion matrix를 더해 pooled 지표를 다시 계산하고, 화자별 Accuracy 요약은 뽑힌
    K개(중복 포함)의 accuracy로 다시 계산한다.
  seed 평균: 지표를 seed별로 계산한 뒤 평균한다. B - A는 seed별 B - A의 평균이다 (같은 seed, 같은 화자 집합).
    bootstrap에서도 뽑힌 화자 집합마다 seed별 B - A를 모두 다시 계산해 평균한다.
  신뢰구간: bootstrap 값 R개의 백분위수 100(1 - level)/2, 100(1 + level)/2 (numpy.percentile linear).
  seed 표준편차: seed별 값의 표준편차 ddof 1 (seed가 1개면 None).
"""
import math

import numpy as np

SPEAKER_STATS = ("mean", "std_ddof0", "std_ddof1", "min", "p25", "median", "p75", "iqr", "bottom25_mean")
POOLED_METRICS = ("macro_f1", "uar", "accuracy")


class EmptyClusterError(ValueError):
    """표본이 없는 cluster(화자)가 있다. clusters: 그 cluster 번호 목록. 값을 채워 넣지 않고 멈추게 한다."""

    def __init__(self, clusters):
        self.clusters = [int(c) for c in clusters]
        more = " 외" if len(self.clusters) > 10 else ""
        super().__init__(f"표본이 없는 화자가 {len(self.clusters)}명 있다 (cluster 번호 {self.clusters[:10]}{more}). "
                         "화자별 Accuracy를 계산하지 않는다 (값을 채워 넣지 않는다)")


def _safe_div(num, den):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.zeros(np.broadcast(num, den).shape, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out


def cm_metrics(cm):
    """confusion matrix [..., C, C] (행 정답, 열 예측) -> {"macro_f1", "uar", "accuracy": [...], "recall": [..., C]}.

    정답이 하나도 없는 행렬의 UAR과 accuracy는 nan이다.
    """
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    support, n_pred = cm.sum(-1), cm.sum(-2)
    f1 = _safe_div(2.0 * tp, support + n_pred)
    recall = _safe_div(tp, support)
    present = support > 0
    n_present = present.sum(-1)
    total = cm.sum((-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        uar = np.where(n_present > 0, (recall * present).sum(-1) / np.maximum(n_present, 1), np.nan)
        accuracy = np.where(total > 0, tp.sum(-1) / np.maximum(total, 1), np.nan)
    return {"macro_f1": f1.mean(-1), "uar": uar, "accuracy": accuracy, "recall": recall}


def cluster_confusion(y_true, y_pred, cluster, n_clusters, n_classes):
    """cluster별 confusion matrix [K, C, C] int64. cluster는 0..K-1 정수."""
    t, p, g = (np.asarray(a, dtype=np.int64) for a in (y_true, y_pred, cluster))
    if not (t.shape == p.shape == g.shape) or t.ndim != 1:
        raise ValueError("y_true, y_pred, cluster는 같은 길이의 1차원이어야 한다")
    if t.size and (t.min() < 0 or t.max() >= n_classes or p.min() < 0 or p.max() >= n_classes):
        raise ValueError(f"라벨이 0~{n_classes - 1} 밖이다")
    if g.size and (g.min() < 0 or g.max() >= n_clusters):
        raise ValueError(f"cluster가 0~{n_clusters - 1} 밖이다")
    code = (g * n_classes + t) * n_classes + p
    return np.bincount(code, minlength=n_clusters * n_classes * n_classes).reshape(
        n_clusters, n_classes, n_classes).astype(np.int64)


def bootstrap_indices(n_clusters, n_resamples, seed):
    """[R, K] int64. cluster K개에서 K개를 복원추출한 결과 R번. 같은 인자면 같은 값이다."""
    if n_clusters < 1 or n_resamples < 1:
        raise ValueError("cluster 수와 반복 횟수는 1 이상이어야 한다")
    return np.random.default_rng(seed).integers(0, n_clusters, size=(n_resamples, n_clusters), dtype=np.int64)


def resample_counts(idx, n_clusters):
    """bootstrap_indices -> [R, K] 각 cluster가 뽑힌 횟수."""
    r = idx.shape[0]
    flat = (idx + np.arange(r, dtype=np.int64)[:, None] * n_clusters).ravel()
    return np.bincount(flat, minlength=r * n_clusters).reshape(r, n_clusters)


def boot_confusion(counts, cl_cm):
    """뽑힌 횟수 [R, K]와 cluster별 confusion [K, C, C] -> 다시 뽑은 표본의 confusion [R, C, C]."""
    k, c, _ = cl_cm.shape
    return (counts.astype(np.int64) @ cl_cm.reshape(k, c * c).astype(np.int64)).reshape(-1, c, c)


def speaker_stats(acc):
    """화자별 accuracy [..., K] -> 요약 {이름: [...]}. 정의는 src.metrics.speaker_accuracy_summary와 같다."""
    acc = np.asarray(acc, dtype=np.float64)
    n = acc.shape[-1]
    if n < 1:
        raise ValueError("화자가 없다")
    k = math.ceil(n / 4)
    p25, med, p75 = np.percentile(acc, [25, 50, 75], axis=-1)
    srt = np.sort(acc, axis=-1)
    return {
        "mean": acc.mean(-1), "std_ddof0": acc.std(-1, ddof=0),
        "std_ddof1": acc.std(-1, ddof=1) if n >= 2 else np.full(acc.shape[:-1], np.nan),
        "min": srt[..., 0], "p25": p25, "median": med, "p75": p75, "iqr": p75 - p25,
        "bottom25_mean": srt[..., :k].mean(-1),
    }


def speaker_accuracy(cl_cm):
    """cluster(화자)별 confusion [K, C, C] -> (표본 수 [K], 맞은 수 [K], accuracy [K]).
    표본이 없는 화자가 있으면 EmptyClusterError(ValueError, 그 cluster 번호를 담는다)."""
    n = cl_cm.sum((1, 2))
    ok = np.trace(cl_cm, axis1=1, axis2=2)
    if (n == 0).any():
        raise EmptyClusterError(np.flatnonzero(n == 0))
    return n, ok, ok / n


def percentile_ci(samples, level):
    """bootstrap 값 [..., R] -> (하한, 상한). numpy.percentile linear."""
    lo, hi = np.percentile(np.asarray(samples, dtype=np.float64), [100 * (1 - level) / 2, 100 * (1 + level) / 2],
                           axis=-1)
    return lo, hi


def seed_summary(point, boot=None, level=0.95):
    """seed별 값 point [S]와 bootstrap 값 boot [S, R] -> seed 평균, 표준편차(ddof 1), 평균의 신뢰구간.

    {"by_seed": [S], "mean", "std_ddof1", "ci_low", "ci_high"} (boot가 None이면 신뢰구간은 None).
    """
    point = np.asarray(point, dtype=np.float64)
    out = {"by_seed": point, "mean": float(point.mean()),
           "std_ddof1": float(point.std(ddof=1)) if point.size >= 2 else None, "ci_low": None, "ci_high": None}
    if boot is not None:
        lo, hi = percentile_ci(np.asarray(boot, dtype=np.float64).mean(0), level)
        out["ci_low"], out["ci_high"] = float(lo), float(hi)
    return out


def paired(point_a, point_b, boot_a=None, boot_b=None, level=0.95):
    """A, B와 B - A의 seed_summary. B - A의 bootstrap은 같은 추출(같은 화자 집합)의 seed별 차이의 평균이다.

    point_*: [S], boot_*: [S, R]. 돌려주는 값: {"A": ..., "B": ..., "B_minus_A": ... + ci_low_gt_0}.
    """
    pa, pb = np.asarray(point_a, dtype=np.float64), np.asarray(point_b, dtype=np.float64)
    if pa.shape != pb.shape:
        raise ValueError("A와 B의 seed 수가 다르다")
    has_boot = boot_a is not None and boot_b is not None
    if has_boot and np.shape(boot_a) != np.shape(boot_b):
        raise ValueError("A와 B의 bootstrap 모양이 다르다")
    diff_boot = (np.asarray(boot_b, dtype=np.float64) - np.asarray(boot_a, dtype=np.float64)) if has_boot else None
    out = {"A": seed_summary(pa, boot_a if has_boot else None, level),
           "B": seed_summary(pb, boot_b if has_boot else None, level),
           "B_minus_A": seed_summary(pb - pa, diff_boot, level)}
    d = out["B_minus_A"]
    d["ci_low_gt_0"] = None if d["ci_low"] is None else bool(d["ci_low"] > 0)
    return out


def pooled_and_speaker(y_true, preds, cluster, n_clusters, n_classes, counts, idx, mask=None, with_speaker=True):
    """seed와 모델별 pooled 지표, 화자별 Accuracy 요약과 그 bootstrap 값.

    y_true [N], preds {(seed, model): [N]}, cluster [N] (0..K-1), counts [R, K] = resample_counts(idx, K).
    mask [N] bool이면 그 표본만 쓴다 (S1). 같은 counts와 idx를 쓰므로 추출이 S0와 같다.
    돌려주는 값: {key: {"cm": [C, C], "cl_cm": [K, C, C], "point": {지표: float}, "boot": {지표: [R]},
                        "speaker_n", "speaker_correct", "speaker_acc": [K], "recall": [C]}}.
    """
    t = np.asarray(y_true, dtype=np.int64)
    g = np.asarray(cluster, dtype=np.int64)
    sel = np.ones(t.size, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    out = {}
    for key, p in preds.items():
        p = np.asarray(p, dtype=np.int64)
        cl_cm = cluster_confusion(t[sel], p[sel], g[sel], n_clusters, n_classes)
        cm = cl_cm.sum(0)
        m = cm_metrics(cm)
        bm = cm_metrics(boot_confusion(counts, cl_cm))
        rec = {"cm": cm, "cl_cm": cl_cm, "recall": m["recall"],
               "point": {k: float(m[k]) for k in POOLED_METRICS},
               "boot": {k: bm[k] for k in POOLED_METRICS}}
        if with_speaker:
            n, ok, acc = speaker_accuracy(cl_cm)
            sp, sb = speaker_stats(acc), speaker_stats(acc[idx])
            rec.update(speaker_n=n, speaker_correct=ok, speaker_acc=acc)
            rec["point"].update({f"speaker_acc_{k}": float(v) for k, v in sp.items()})
            rec["boot"].update({f"speaker_acc_{k}": v for k, v in sb.items()})
        out[key] = rec
    return out


__all__ = ["EmptyClusterError", "POOLED_METRICS", "SPEAKER_STATS", "boot_confusion", "bootstrap_indices", "cluster_confusion",
           "cm_metrics", "paired", "percentile_ci", "pooled_and_speaker", "resample_counts", "seed_summary",
           "speaker_accuracy", "speaker_stats"]
