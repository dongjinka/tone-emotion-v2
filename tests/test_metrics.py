"""H. 분류 지표와 화자별 Accuracy (Stage 3, src/metrics.py).

numpy 구현을 scikit-learn과 대조한다 (정답에 없는 클래스, 예측에 없는 클래스, 둘 다 없는 클래스 포함).
화자별 표와 요약은 손으로 계산한 값과 대조한다.
"""
import json

import numpy as np
import pytest
from sklearn import metrics as skm

from src.metrics import (classification_metrics, confusion_matrix, speaker_accuracy_summary, speaker_accuracy_table,
                         speaker_metrics)

N = 6
LABELS = list(range(N))


def sk_reference(t, p):
    return {
        "accuracy": skm.accuracy_score(t, p),
        "macro_f1": skm.f1_score(t, p, labels=LABELS, average="macro", zero_division=0),
        "uar": skm.balanced_accuracy_score(t, p),
        "recall": skm.recall_score(t, p, labels=LABELS, average=None, zero_division=0),
        "precision": skm.precision_score(t, p, labels=LABELS, average=None, zero_division=0),
        "f1": skm.f1_score(t, p, labels=LABELS, average=None, zero_division=0),
        "cm": skm.confusion_matrix(t, p, labels=LABELS),
    }


def cases():
    rng = np.random.default_rng(3)
    out = []
    for _ in range(20):  # 무작위
        n = int(rng.integers(1, 60))
        out.append((rng.integers(0, N, n), rng.integers(0, N, n)))
    # 정답에 없는 클래스(5), 예측에 없는 클래스(4), 둘 다 없는 클래스(3)
    out.append((np.array([0, 0, 1, 2, 4, 4, 1]), np.array([0, 1, 1, 2, 5, 0, 2])))
    out.append((np.array([1, 1, 1]), np.array([1, 1, 1])))           # 한 클래스만, 모두 맞음
    out.append((np.array([2, 2, 2, 2]), np.array([3, 3, 3, 3])))     # 모두 틀림, 예측 클래스가 정답에 없음
    out.append((np.array([0, 1, 2, 3, 4, 5]), np.array([5, 4, 3, 2, 1, 0])))
    out.append((np.arange(N), np.arange(N)))
    return out


@pytest.mark.filterwarnings("ignore::UserWarning")  # sklearn이 빈 클래스마다 내는 경고
@pytest.mark.parametrize("t,p", cases())
def test_matches_sklearn(t, p):
    m = classification_metrics(t, p, N)
    ref = sk_reference(t, p)
    assert m["accuracy"] == pytest.approx(ref["accuracy"], abs=1e-15)
    assert m["macro_f1"] == pytest.approx(ref["macro_f1"], abs=1e-12)
    assert m["uar"] == pytest.approx(ref["uar"], abs=1e-12)
    np.testing.assert_allclose(m["per_class"]["recall"], ref["recall"], atol=1e-12)
    np.testing.assert_allclose(m["per_class"]["precision"], ref["precision"], atol=1e-12)
    np.testing.assert_allclose(m["per_class"]["f1"], ref["f1"], atol=1e-12)
    np.testing.assert_array_equal(np.array(m["confusion_matrix"]), ref["cm"])
    np.testing.assert_array_equal(confusion_matrix(t, p, N), ref["cm"])
    assert m["per_class"]["support"] == ref["cm"].sum(1).tolist()
    assert m["per_class"]["n_pred"] == ref["cm"].sum(0).tolist()
    assert m["uar_classes"] == sorted(set(np.asarray(t).tolist()))


def test_absent_classes_by_hand():
    t = np.array([0, 0, 1, 2, 4, 4, 1])
    p = np.array([0, 1, 1, 2, 5, 0, 2])
    m = classification_metrics(t, p, N, class_names=["a", "b", "c", "d", "e", "f"])
    # 클래스별 (tp, support, n_pred): 0 (1, 2, 2), 1 (1, 2, 2), 2 (1, 1, 2), 3 (0, 0, 0), 4 (0, 2, 0), 5 (0, 0, 1)
    assert m["per_class"]["recall"] == [0.5, 0.5, 1.0, 0.0, 0.0, 0.0]
    assert m["per_class"]["precision"] == [0.5, 0.5, 0.5, 0.0, 0.0, 0.0]
    assert m["per_class"]["f1"] == pytest.approx([0.5, 0.5, 2 / 3, 0.0, 0.0, 0.0])
    assert m["macro_f1"] == pytest.approx((0.5 + 0.5 + 2 / 3) / 6)   # 정답과 예측 어디에도 없는 3도 0으로 들어간다
    assert m["uar"] == pytest.approx((0.5 + 0.5 + 1.0 + 0.0) / 4)    # 정답에 있는 0, 1, 2, 4만 평균
    assert m["uar_classes"] == [0, 1, 2, 4]
    assert m["accuracy"] == pytest.approx(3 / 7)
    assert m["class_names"] == ["a", "b", "c", "d", "e", "f"]


def test_confusion_matrix_rows_are_truth():
    cm = confusion_matrix([0, 0, 2], [1, 1, 0], 3)
    assert cm.dtype == np.int64 and cm.shape == (3, 3)
    assert cm.tolist() == [[0, 2, 0], [0, 0, 0], [1, 0, 0]]


def test_result_is_json_serializable():
    m = classification_metrics(np.array([0, 1, 2], dtype=np.int32), np.array([0, 2, 2], dtype=np.uint8), N)
    assert json.loads(json.dumps(m)) == m
    s = speaker_metrics([0, 1, 1], [0, 1, 0], np.array([1001, 1001, 1002]), N)
    assert json.loads(json.dumps(s)) == s
    assert isinstance(s["table"][0]["speaker"], int)


def test_integer_valued_floats_accepted():
    m = classification_metrics(np.array([0.0, 1.0]), np.array([1.0, 1.0]), N)
    assert m["accuracy"] == 0.5


@pytest.mark.parametrize("t,p,n", [
    ([0, 1], [0], N),                     # 길이 불일치
    ([], [], N),                          # 빈 입력
    ([0, 6], [0, 0], N),                  # 범위 밖 (위)
    ([0, -1], [0, 0], N),                 # 범위 밖 (아래)
    ([0, 0], [0, 7], N),                  # 예측이 범위 밖
    ([[0, 1]], [[0, 1]], N),              # 2차원
    ([0.5, 1.0], [0, 1], N),              # 정수가 아닌 값
    ([float("nan"), 1.0], [0, 1], N),
    ([True, False], [0, 1], N),           # bool
    (["a", "b"], [0, 1], N),              # 문자열
    ([0, 1], [0, 1], 0),                  # n_classes
    ([0, 1], [0, 1], True),
    ([0, 1], [0, 1], 2.0),
])
def test_input_validation(t, p, n):
    with pytest.raises(ValueError):
        classification_metrics(t, p, n)
    with pytest.raises(ValueError):
        confusion_matrix(t, p, n)


def test_class_names_length_checked():
    with pytest.raises(ValueError):
        classification_metrics([0], [0], N, class_names=["a"])


# ---------- 화자별 ----------
def test_speaker_table_by_hand():
    # 화자 "b": 4개 중 3개, "a": 2개 중 0개, "c": 1개 중 1개
    t = [0, 1, 2, 3, 4, 5, 0]
    p = [0, 1, 2, 0, 0, 0, 0]
    s = ["b", "b", "b", "b", "a", "a", "c"]
    table = speaker_accuracy_table(t, p, s, N)
    assert table == [{"speaker": "a", "n": 2, "n_correct": 0, "accuracy": 0.0},
                     {"speaker": "b", "n": 4, "n_correct": 3, "accuracy": 0.75},
                     {"speaker": "c", "n": 1, "n_correct": 1, "accuracy": 1.0}]


def test_speaker_summary_by_hand():
    acc = [0.2, 0.9, 0.5, 0.4, 1.0]
    table = [{"speaker": i, "n": 10, "n_correct": round(a * 10), "accuracy": a} for i, a in enumerate(acc)]
    s = speaker_accuracy_summary(table)
    # 정렬 [0.2, 0.4, 0.5, 0.9, 1.0], n = 5
    assert s["n_speakers"] == 5
    assert s["mean"] == pytest.approx(3.0 / 5)
    dev2 = sum((a - 0.6) ** 2 for a in acc)                    # 0.16 + 0.09 + 0.01 + 0.04 + 0.16 = 0.46
    assert s["std_ddof0"] == pytest.approx((dev2 / 5) ** 0.5)
    assert s["std_ddof1"] == pytest.approx((dev2 / 4) ** 0.5)
    assert s["min"] == 0.2
    # linear: 위치 (n - 1) q = 1, 2, 3
    assert s["p25"] == pytest.approx(0.4) and s["median"] == pytest.approx(0.5) and s["p75"] == pytest.approx(0.9)
    assert s["iqr"] == pytest.approx(0.5)
    # 하위 25%: ceil(5 / 4) = 2명 (0.2, 0.4)
    assert s["bottom25_k"] == 2 and s["bottom25_mean"] == pytest.approx(0.3)
    assert s["percentile_method"] == "numpy.percentile linear"


def test_speaker_summary_not_weighted_by_sample_count():
    """화자마다 표본 수가 달라도 각 화자를 같은 가중치로 다룬다 (표본 가중 평균이 아니다)."""
    # 화자 a: 1개 중 1개, b: 9개 중 0개, c: 2개 중 1개
    t = [0] + [1] * 9 + [2, 3]
    p = [0] + [0] * 9 + [2, 2]
    s = ["a"] + ["b"] * 9 + ["c", "c"]
    m = speaker_metrics(t, p, s, N)
    assert [(r["speaker"], r["n"], r["n_correct"]) for r in m["table"]] == [("a", 1, 1), ("b", 9, 0), ("c", 2, 1)]
    sm = m["summary"]
    assert sm["mean"] == pytest.approx((1.0 + 0.0 + 0.5) / 3)        # 0.5
    assert sm["mean"] != pytest.approx((1 + 0 + 1) / 12)               # 표본 가중이면 1/6
    assert sm["std_ddof0"] == pytest.approx(((0.5 ** 2 + 0.5 ** 2 + 0.0) / 3) ** 0.5)
    assert sm["median"] == 0.5 and sm["bottom25_k"] == 1 and sm["bottom25_mean"] == 0.0


def test_speaker_summary_interpolates():
    table = [{"speaker": i, "n": 1, "n_correct": 0, "accuracy": a} for i, a in enumerate([0.0, 0.1, 0.3, 0.6])]
    s = speaker_accuracy_summary(table)
    # 위치 0.75, 1.5, 2.25
    assert s["p25"] == pytest.approx(0.075) and s["median"] == pytest.approx(0.2) and s["p75"] == pytest.approx(0.375)
    assert s["bottom25_k"] == 1 and s["bottom25_mean"] == 0.0


def test_speaker_summary_ties_at_boundary():
    """하위 k명 경계에서 accuracy가 같은 화자가 여럿이어도 평균은 같다."""
    table = [{"speaker": s, "n": 4, "n_correct": 1, "accuracy": 0.25} for s in "abc"] + \
            [{"speaker": s, "n": 4, "n_correct": 4, "accuracy": 1.0} for s in "def"]
    s = speaker_accuracy_summary(table)
    assert s["bottom25_k"] == 2 and s["bottom25_mean"] == 0.25


def test_single_speaker():
    s = speaker_metrics([0, 1], [0, 0], ["x", "x"], N)
    assert s["table"] == [{"speaker": "x", "n": 2, "n_correct": 1, "accuracy": 0.5}]
    assert s["summary"]["std_ddof1"] is None and s["summary"]["std_ddof0"] == 0.0
    assert s["summary"]["iqr"] == 0.0 and s["summary"]["bottom25_k"] == 1


def test_speaker_input_validation():
    with pytest.raises(ValueError):
        speaker_accuracy_table([0, 1], [0, 1], ["a"], N)              # 길이 불일치
    with pytest.raises(ValueError):
        speaker_accuracy_table([0, 1], [0, 1], [["a"], ["b"]], N)     # 2차원
    with pytest.raises(ValueError):
        speaker_accuracy_table([0, 1], [0, 1], np.array(["a", 1], dtype=object), N)  # 정렬할 수 없는 자료형 섞임
    with pytest.raises(ValueError):
        speaker_accuracy_table([], [], [], N)
    with pytest.raises(ValueError):
        speaker_accuracy_summary([])
    with pytest.raises(ValueError):
        speaker_accuracy_summary([{"accuracy": 1.5}])
