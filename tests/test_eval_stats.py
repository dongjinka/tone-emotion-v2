"""J. Stage 4 지표 계산: cluster bootstrap과 A, B paired difference (src/eval_stats.py).

합성 배열만 쓴다. 지표 정의는 src.metrics(scikit-learn과 대조된 구현)와 대조한다.
bootstrap은 같은 seed면 같은 값이고, 화자(cluster)를 통째로 뽑으며, A와 B에 같은 추출을 쓰는지 본다.
"""
import math

import numpy as np
import pytest

from src.eval_stats import (POOLED_METRICS, SPEAKER_STATS, EmptyClusterError, boot_confusion, bootstrap_indices,
                            cluster_confusion, cm_metrics, paired, percentile_ci, pooled_and_speaker, resample_counts,
                            seed_summary, speaker_accuracy, speaker_stats)
from src.metrics import classification_metrics, speaker_accuracy_summary, speaker_accuracy_table

C = 6


def synth(rng, n_spk=12, per=(3, 15)):
    sizes = rng.integers(per[0], per[1], n_spk)
    g = np.repeat(np.arange(n_spk), sizes)
    t = rng.integers(0, C, g.size)
    p = np.where(rng.random(g.size) < 0.5, t, rng.integers(0, C, g.size))
    return t, p, g


def test_cm_metrics_match_src_metrics():
    rng = np.random.default_rng(0)
    for _ in range(30):
        n = int(rng.integers(1, 80))
        t, p = rng.integers(0, C, n), rng.integers(0, C, n)
        ref = classification_metrics(t, p, C)
        got = cm_metrics(np.array(ref["confusion_matrix"]))
        for k in POOLED_METRICS:
            assert math.isclose(float(got[k]), ref[k], rel_tol=0, abs_tol=1e-12), k
        assert np.allclose(got["recall"], ref["per_class"]["recall"], rtol=0, atol=1e-12)


def test_cluster_confusion_sums_to_overall():
    t, p, g = synth(np.random.default_rng(1))
    cl = cluster_confusion(t, p, g, 12, C)
    assert cl.shape == (12, C, C)
    assert (cl.sum(0) == np.array(classification_metrics(t, p, C)["confusion_matrix"])).all()
    for k in range(12):
        sel = g == k
        assert cl[k].sum() == sel.sum() and np.trace(cl[k]) == (t[sel] == p[sel]).sum()
    with pytest.raises(ValueError):
        cluster_confusion(t, p, g, 11, C)  # cluster 범위 밖


def test_bootstrap_reproducible_and_seed_dependent():
    a, b = bootstrap_indices(91, 500, 2026), bootstrap_indices(91, 500, 2026)
    assert a.shape == (500, 91) and (a == b).all()
    assert not (a == bootstrap_indices(91, 500, 2027)).all()
    assert a.min() >= 0 and a.max() < 91
    counts = resample_counts(a, 91)
    assert counts.shape == (500, 91) and (counts.sum(1) == 91).all()
    for r in (0, 7, 499):
        assert (counts[r] == np.bincount(a[r], minlength=91)).all()


def test_boot_confusion_equals_rebuilding_resampled_data():
    """뽑힌 화자의 clip을 통째로(중복 포함) 다시 모아 계산한 지표와 같다 (cluster 단위 추출)."""
    t, p, g = synth(np.random.default_rng(2))
    idx = bootstrap_indices(12, 40, 5)
    bcm = boot_confusion(resample_counts(idx, 12), cluster_confusion(t, p, g, 12, C))
    bm = cm_metrics(bcm)
    for r in range(40):
        sel = np.concatenate([np.flatnonzero(g == k) for k in idx[r]])
        ref = classification_metrics(t[sel], p[sel], C)
        assert bcm[r].sum() == sel.size
        for k in POOLED_METRICS:
            assert math.isclose(float(bm[k][r]), ref[k], abs_tol=1e-12)


def test_cluster_bootstrap_has_zero_width_when_every_speaker_is_the_same():
    """화자마다 accuracy가 정확히 0.5면 clip 단위로는 흩어져 있어도 화자 단위 추출의 accuracy 신뢰구간 폭은 0이다."""
    rng = np.random.default_rng(3)
    t, p, g = [], [], []
    for k in range(10):
        n = 2 * int(rng.integers(2, 9))
        y = rng.integers(0, C, n)
        q = y.copy()
        q[: n // 2] = (y[: n // 2] + 1) % C
        t.append(y), p.append(q), g.append(np.full(n, k))
    t, p, g = map(np.concatenate, (t, p, g))
    idx = bootstrap_indices(10, 300, 1)
    acc = cm_metrics(boot_confusion(resample_counts(idx, 10), cluster_confusion(t, p, g, 10, C)))["accuracy"]
    lo, hi = percentile_ci(acc, 0.95)
    assert lo == hi == 0.5
    # clip 단위로 뽑았다면 폭이 0이 아니다 (대조용)
    flat = cm_metrics(np.stack([np.array(classification_metrics(t[s], p[s], C)["confusion_matrix"])
                                for s in np.random.default_rng(1).integers(0, t.size, (300, t.size))]))["accuracy"]
    assert np.ptp(flat) > 0


def test_speaker_stats_match_src_metrics_summary():
    rng = np.random.default_rng(4)
    for n in (1, 2, 3, 4, 5, 9, 18, 91):
        acc = rng.random((7, n)).round(2)
        got = speaker_stats(acc)
        for r in range(7):
            ref = speaker_accuracy_summary([{"accuracy": v} for v in acc[r]])
            for k, v in got.items():
                want = ref[k]
                if want is None:
                    assert math.isnan(v[r])
                else:
                    assert math.isclose(float(v[r]), want, abs_tol=1e-12), (n, k)


def test_speaker_accuracy_matches_table_and_rejects_empty_speaker():
    t, p, g = synth(np.random.default_rng(5))
    n, ok, acc = speaker_accuracy(cluster_confusion(t, p, g, 12, C))
    table = speaker_accuracy_table(t, p, g, C)
    assert [r["n"] for r in table] == n.tolist() and [r["n_correct"] for r in table] == ok.tolist()
    assert np.allclose(acc, [r["accuracy"] for r in table], atol=0)
    with pytest.raises(EmptyClusterError, match="표본이 없는 화자가 1명") as ei:
        speaker_accuracy(cluster_confusion(t, p, g, 13, C))  # 13번째 화자는 표본이 없다
    assert ei.value.clusters == [12] and isinstance(ei.value, ValueError)
    keep = g != 4  # 5번째 화자의 표본을 모두 뺀다
    with pytest.raises(EmptyClusterError) as ei:
        speaker_accuracy(cluster_confusion(t[keep], p[keep], g[keep], 12, C))
    assert ei.value.clusters == [4]


def test_speaker_summary_bootstrap_matches_explicit_speaker_resampling():
    """화자별 Accuracy 요약의 bootstrap 값이, 뽑힌 화자(중복이면 따로 센다)의 clip을 직접 다시 모아 src.metrics로
    계산한 값과 같다. 화자마다 accuracy가 다르면 요약 지표의 신뢰구간 폭이 0보다 크다."""
    rng = np.random.default_rng(10)
    n_spk, R = 14, 60
    t, p, g = synth(rng, n_spk, per=(4, 20))
    _, _, acc = speaker_accuracy(cluster_confusion(t, p, g, n_spk, C))
    assert np.unique(acc).size > n_spk // 2  # 화자마다 accuracy가 다르다
    idx = bootstrap_indices(n_spk, R, 2026)
    res = pooled_and_speaker(t, {(1, "A"): p}, g, n_spk, C, resample_counts(idx, n_spk), idx)[(1, "A")]
    for r in range(R):
        tt, pp, gg = [], [], []
        for j, k in enumerate(idx[r]):  # j번째로 뽑힌 화자를 새 화자 j로 둔다
            sel = g == k
            tt.append(t[sel]), pp.append(p[sel]), gg.append(np.full(sel.sum(), j))
        ref = speaker_accuracy_summary(speaker_accuracy_table(np.concatenate(tt), np.concatenate(pp),
                                                              np.concatenate(gg), C))
        for k in SPEAKER_STATS:
            assert math.isclose(float(res["boot"][f"speaker_acc_{k}"][r]), ref[k], abs_tol=1e-12), (r, k)
    for k in ("mean", "std_ddof0", "std_ddof1", "p25", "median", "p75", "iqr", "bottom25_mean"):
        lo, hi = percentile_ci(res["boot"][f"speaker_acc_{k}"], 0.95)
        assert hi - lo > 0, k


def test_percentile_ci_is_numpy_linear():
    x = np.random.default_rng(6).normal(size=1001)
    lo, hi = percentile_ci(x, 0.95)
    assert lo == np.percentile(x, 2.5) and hi == np.percentile(x, 97.5)


def test_paired_difference_definition():
    """B - A 점추정은 seed별 차이의 평균, bootstrap은 같은 추출의 seed별 차이를 평균한 값의 백분위수다."""
    rng = np.random.default_rng(7)
    pa, pb = np.array([0.50, 0.52, 0.47]), np.array([0.55, 0.51, 0.50])
    ba, bb = rng.normal(0.5, 0.02, (3, 2000)), rng.normal(0.52, 0.02, (3, 2000))
    out = paired(pa, pb, ba, bb, 0.95)
    d = out["B_minus_A"]
    assert math.isclose(d["mean"], float(np.mean(pb - pa)), abs_tol=1e-15)
    assert math.isclose(d["std_ddof1"], float(np.std(pb - pa, ddof=1)), abs_tol=1e-15)
    lo, hi = np.percentile((bb - ba).mean(0), [2.5, 97.5])
    assert (d["ci_low"], d["ci_high"]) == (lo, hi)
    assert d["ci_low_gt_0"] == bool(lo > 0)
    assert np.allclose(d["by_seed"], pb - pa)
    assert out["A"]["mean"] == float(pa.mean()) and out["A"]["ci_low"] == np.percentile(ba.mean(0), 2.5)
    assert "ci_low_gt_0" not in out["A"]
    no_boot = paired(pa, pb)
    assert no_boot["B_minus_A"]["ci_low"] is None and no_boot["B_minus_A"]["ci_low_gt_0"] is None
    assert seed_summary([0.4])["std_ddof1"] is None


def _two_models(rng, n_spk, gain):
    t, pa, g = synth(rng, n_spk)
    pb = pa.copy()
    # B는 화자마다 A가 틀린 clip 하나를 맞힌다 (gain이 True일 때)
    if gain:
        for k in range(n_spk):
            wrong = np.flatnonzero((g == k) & (pa != t))
            if wrong.size:
                pb[wrong[0]] = t[wrong[0]]
    return t, pa, pb, g


def test_paired_bootstrap_identical_models_and_uniform_gain():
    rng = np.random.default_rng(8)
    n_spk, R = 15, 400
    idx = bootstrap_indices(n_spk, R, 2026)
    counts = resample_counts(idx, n_spk)
    for gain in (False, True):
        t, pa, pb, g = _two_models(rng, n_spk, gain)
        res = pooled_and_speaker(t, {(1, "A"): pa, (1, "B"): pb, (2, "A"): pa, (2, "B"): pb}, g, n_spk, C, counts, idx)
        for metric in ("accuracy", "speaker_acc_mean"):
            out = paired([res[(s, "A")]["point"][metric] for s in (1, 2)], [res[(s, "B")]["point"][metric] for s in (1, 2)],
                         np.stack([res[(s, "A")]["boot"][metric] for s in (1, 2)]),
                         np.stack([res[(s, "B")]["boot"][metric] for s in (1, 2)]), 0.95)
            d = out["B_minus_A"]
            if not gain:  # 같은 예측이면 모든 추출에서 차이가 0
                assert d["mean"] == 0 and d["ci_low"] == d["ci_high"] == 0 and d["ci_low_gt_0"] is False
            else:  # 모든 화자에서 B가 낫다 -> 모든 추출에서 차이가 양수
                assert d["mean"] > 0 and d["ci_low"] > 0 and d["ci_low_gt_0"] is True


def test_pooled_and_speaker_mask_uses_same_resamples():
    """S1(mask)은 S0와 같은 추출을 쓰고 표본만 줄인다. mask가 전부 참이면 S0와 같다."""
    rng = np.random.default_rng(9)
    t, pa, g = synth(rng)
    idx = bootstrap_indices(12, 200, 3)
    counts = resample_counts(idx, 12)
    preds = {(1, "A"): pa}
    full = pooled_and_speaker(t, preds, g, 12, C, counts, idx)
    same = pooled_and_speaker(t, preds, g, 12, C, counts, idx, mask=np.ones(t.size, bool))
    for k in full[(1, "A")]["boot"]:
        assert (full[(1, "A")]["boot"][k] == same[(1, "A")]["boot"][k]).all()
    mask = rng.random(t.size) < 0.7
    for k in range(12):  # 화자마다 적어도 하나는 남긴다
        mask[np.flatnonzero(g == k)[0]] = True
    sub = pooled_and_speaker(t, preds, g, 12, C, counts, idx, mask=mask)
    ref = classification_metrics(t[mask], pa[mask], C)
    assert math.isclose(sub[(1, "A")]["point"]["macro_f1"], ref["macro_f1"], abs_tol=1e-12)
    r = 11
    sel = np.concatenate([np.flatnonzero((g == k) & mask) for k in idx[r]])
    assert math.isclose(float(sub[(1, "A")]["boot"]["uar"][r]), classification_metrics(t[sel], pa[sel], C)["uar"],
                        abs_tol=1e-12)
    summ = speaker_accuracy_summary(speaker_accuracy_table(t[mask], pa[mask], g[mask], C))
    assert math.isclose(sub[(1, "A")]["point"]["speaker_acc_iqr"], summ["iqr"], abs_tol=1e-12)
