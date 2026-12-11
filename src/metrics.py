"""분류 지표와 화자별 Accuracy.

기준은 docs/design.md 8절이다. numpy만 쓴다. 테스트(tests/test_metrics.py)가 scikit-learn과 대조한다.

정의 (클래스 집합은 항상 0..n_classes-1 전체다. 정답이나 예측에 없는 클래스도 포함한다)
  confusion matrix C[i, j]: 정답이 i이고 예측이 j인 표본 수. 행이 정답, 열이 예측이다.
  support_c = 정답이 c인 표본 수 (C의 c행 합), n_pred_c = 예측이 c인 표본 수 (C의 c열 합), tp_c = C[c, c].
  accuracy = (정답과 예측이 같은 표본 수) / 전체 표본 수.
  recall_c = tp_c / support_c. support_c가 0이면 0 (scikit-learn zero_division=0).
  precision_c = tp_c / n_pred_c. n_pred_c가 0이면 0 (zero_division=0).
  F1_c = 2 tp_c / (support_c + n_pred_c). 분모가 0(정답에도 예측에도 없는 클래스)이면 0 (zero_division=0).
         precision과 recall이 모두 0이 아니면 2PR / (P + R)과 같다.
  Macro-F1 = n_classes개 클래스 F1_c의 단순 평균 (scikit-learn f1_score(labels=range(n_classes), average="macro",
             zero_division=0)과 같다). 정답과 예측 어디에도 없는 클래스는 F1 0으로 평균에 들어간다.
  UAR = 정답에 있는 클래스(support_c > 0)의 recall_c 평균 (scikit-learn balanced_accuracy_score와 같다).
        정답에 없는 클래스는 평균에서 뺀다.

화자별 Accuracy (v1에서 가져온 기록용 요약. 화자별 UAR과 Macro-F1은 만들지 않는다. 일부 화자는 6개 감정을 모두 갖지 않는다)
  표: 화자마다 표본 수, 맞은 수, accuracy = 맞은 수 / 표본 수. 화자 순서는 numpy.unique의 정렬 순서다.
  요약: 각 화자를 같은 가중치로 다룬다 (표본 수로 가중하지 않는다).
    n_speakers, mean, std_ddof0, std_ddof1 (화자가 1명이면 None), min,
    p25, median, p75 (numpy.percentile 기본 방법 "linear": 정렬한 값 a[0..n-1]에서 위치 (n-1)q의 선형 보간), iqr = p75 - p25,
    bottom25_mean = accuracy가 낮은 순으로 k = ceil(n_speakers / 4)명의 평균, bottom25_k = k.
    k명 경계에서 accuracy가 같은 화자가 여럿이어도 고르는 화자와 관계없이 평균은 같다.

입력 검사: 1차원이 아님, 길이 불일치, 빈 입력, 정수가 아닌 라벨, 0..n_classes-1 밖의 라벨은 ValueError.
bootstrap 신뢰구간과 A/B paired difference는 여기에 없다 (src/eval_stats.py).
"""
import math

import numpy as np


def _check_n_classes(n_classes):
    if isinstance(n_classes, bool) or not isinstance(n_classes, (int, np.integer)) or n_classes < 1:
        raise ValueError(f"n_classes는 1 이상의 정수다: {n_classes!r}")
    return int(n_classes)


def _labels(y, n_classes, name):
    a = np.asarray(y)
    if a.ndim != 1:
        raise ValueError(f"{name}는 1차원이어야 한다: shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name}가 비었다")
    if a.dtype == bool or a.dtype.kind not in "iuf":
        raise ValueError(f"{name}는 정수 라벨이어야 한다: dtype {a.dtype}")
    if a.dtype.kind == "f":
        if not np.all(np.isfinite(a)) or not np.all(a == np.round(a)):
            raise ValueError(f"{name}에 정수가 아닌 값이 있다")
    a = a.astype(np.int64)
    if a.min() < 0 or a.max() >= n_classes:
        raise ValueError(f"{name}에 0~{n_classes - 1} 밖의 라벨이 있다 (min {a.min()}, max {a.max()})")
    return a


def _pair(y_true, y_pred, n_classes):
    n = _check_n_classes(n_classes)
    t = _labels(y_true, n, "y_true")
    p = _labels(y_pred, n, "y_pred")
    if t.shape != p.shape:
        raise ValueError(f"y_true {t.size}개와 y_pred {p.size}개의 길이가 다르다")
    return t, p, n


def _safe_div(num, den):
    """num / den. den이 0인 칸은 0 (scikit-learn zero_division=0)."""
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.zeros_like(num)
    np.divide(num, den, out=out, where=den > 0)
    return out


def confusion_matrix(y_true, y_pred, n_classes):
    """[n_classes, n_classes] int64. 행이 정답, 열이 예측."""
    t, p, n = _pair(y_true, y_pred, n_classes)
    return np.bincount(t * n + p, minlength=n * n).reshape(n, n).astype(np.int64)


def classification_metrics(y_true, y_pred, n_classes, class_names=None):
    """accuracy, Macro-F1, UAR, 클래스별 recall, precision, F1, support, 예측 수, confusion matrix.

    돌려주는 값은 JSON으로 쓸 수 있는 기본 자료형(dict, list, int, float)이다. 정의는 모듈 docstring에 있다.
    class_names를 주면 길이가 n_classes여야 하고 결과에 그대로 넣는다.
    """
    t, p, n = _pair(y_true, y_pred, n_classes)
    if class_names is not None and len(class_names) != n:
        raise ValueError(f"class_names {len(class_names)}개가 n_classes {n}와 다르다")
    cm = np.bincount(t * n + p, minlength=n * n).reshape(n, n).astype(np.int64)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)
    n_pred = cm.sum(axis=0)
    recall = _safe_div(tp, support)
    precision = _safe_div(tp, n_pred)
    f1 = _safe_div(2.0 * tp, support + n_pred)
    present = support > 0
    out = {
        "n": int(t.size),
        "n_classes": n,
        "accuracy": float(np.mean(t == p)),
        "macro_f1": float(f1.mean()),
        "uar": float(recall[present].mean()),
        "uar_classes": [int(c) for c in np.flatnonzero(present)],
        "per_class": {
            "recall": [float(v) for v in recall],
            "precision": [float(v) for v in precision],
            "f1": [float(v) for v in f1],
            "support": [int(v) for v in support],
            "n_pred": [int(v) for v in n_pred],
        },
        "confusion_matrix": cm.tolist(),
    }
    if class_names is not None:
        out["class_names"] = [str(c) for c in class_names]
    return out


def _py(v):
    """numpy 스칼라를 Python 기본 자료형으로."""
    return v.item() if isinstance(v, np.generic) else v


def speaker_accuracy_table(y_true, y_pred, speaker_ids, n_classes):
    """화자별 [{"speaker", "n", "n_correct", "accuracy"}]. 화자 순서는 numpy.unique의 정렬 순서다."""
    t, p, _ = _pair(y_true, y_pred, n_classes)
    s = np.asarray(speaker_ids)
    if s.ndim != 1:
        raise ValueError(f"speaker_ids는 1차원이어야 한다: shape {s.shape}")
    if s.shape != t.shape:
        raise ValueError(f"speaker_ids {s.size}개와 라벨 {t.size}개의 길이가 다르다")
    try:
        speakers, inv = np.unique(s, return_inverse=True)
    except TypeError as e:
        raise ValueError(f"speaker_ids를 정렬할 수 없다 (자료형이 섞였다): {e}") from e
    inv = inv.reshape(-1)
    n_spk = np.bincount(inv, minlength=speakers.size)
    n_ok = np.bincount(inv[t == p], minlength=speakers.size)  # 정수로 센다 (float 가중치 합을 거치지 않는다)
    return [{"speaker": _py(spk), "n": int(n), "n_correct": int(k), "accuracy": float(k / n)}
            for spk, n, k in zip(speakers, n_spk, n_ok)]


def speaker_accuracy_summary(table):
    """speaker_accuracy_table의 결과 -> 화자 단위 요약 (각 화자 같은 가중치). 정의는 모듈 docstring에 있다."""
    if not table:
        raise ValueError("화자 표가 비었다")
    acc = np.array([float(r["accuracy"]) for r in table], dtype=np.float64)
    if not np.all(np.isfinite(acc)) or acc.min() < 0 or acc.max() > 1:
        raise ValueError("accuracy는 0~1의 유한한 값이어야 한다")
    n = int(acc.size)
    p25, median, p75 = (float(v) for v in np.percentile(acc, [25, 50, 75]))
    k = math.ceil(n / 4)
    return {
        "n_speakers": n,
        "mean": float(acc.mean()),
        "std_ddof0": float(acc.std(ddof=0)),
        "std_ddof1": float(acc.std(ddof=1)) if n >= 2 else None,
        "min": float(acc.min()),
        "p25": p25,
        "median": median,
        "p75": p75,
        "iqr": p75 - p25,
        "bottom25_k": k,
        "bottom25_mean": float(np.sort(acc)[:k].mean()),
        "percentile_method": "numpy.percentile linear",
    }


def speaker_metrics(y_true, y_pred, speaker_ids, n_classes):
    """{"table": 화자별 표, "summary": 요약}."""
    table = speaker_accuracy_table(y_true, y_pred, speaker_ids, n_classes)
    return {"table": table, "summary": speaker_accuracy_summary(table)}


__all__ = ["classification_metrics", "confusion_matrix", "speaker_accuracy_summary", "speaker_accuracy_table",
           "speaker_metrics"]
