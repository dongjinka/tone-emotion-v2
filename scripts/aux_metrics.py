"""CREMA-D 보조 지표 두 개를 평가가 쓴 oof_predictions.csv에서 사후 계산한다 (docs/design.md 8절의 보조 행 두 개).

따로 두는 이유
  평가(src/evaluate.py predict, metrics)는 학습 기록과 같은 커밋에서만 돈다. 학습은 이 두 지표가 src/evaluate.py에 없는
  커밋에서 시작했으므로 src/evaluate.py와 src/eval_stats.py를 고치지 않고, predict가 쓴 oof_predictions.csv를 읽어 계산만
  한다. 정의는 test 예측이 생기기 전에 design.md 8절에 고정한 것이고 결과를 보고 바꾸지 않는다. 판정 문장은 만들지 않는다.

정의 (seed와 모델 A, B마다 5 fold의 test 예측을 합친 pooled OOF. B - A는 seed별 B - A의 seed 평균)
  1. bottom10_speaker_macro_f1 (하위 화자 Macro-F1, 높을수록 좋다. B - A가 0보다 크면 B가 높다)
     화자별 Macro-F1: 그 화자의 clip만으로 confusion matrix를 만들고, 그 화자의 정답에 있는 감정(support_c > 0)만 평균한다
     (design.md 8절, 2026-12-12 사용자 결정). 각 감정의 F1_c = 2 tp_c / (support_c + n_pred_c)는 주 지표(src.eval_stats.cm_metrics)와
     같은 식이다. 정답에 없는 감정으로 예측한 clip은 어느 감정의 tp도 아니므로 정답 감정의 recall을 낮추고, 그 예측 감정 자체는
     평균에 들어가지 않는다 (scikit-learn f1_score(labels=그 화자의 정답 감정, average="macro", zero_division=0)과 같다).
     주 지표처럼 6개 전체를 평균하면 정답 감정이 6개가 아닌 화자(91명 가운데 20명)는 값이 (정답 감정 수) / 6을 넘지 못해
     하위 화자가 성능이 아니라 감정 구성으로 정해지므로 이 규칙을 쓴다.
     k = max(1, floor(0.1 x 화자 수)) (화자 91명이면 9). 화자별 값을 오름차순으로 정렬한 앞 k개의 평균.
  2. vote_cross_entropy (투표 분포 cross-entropy, 낮을수록 좋다. B - A가 0보다 작으면 B의 값이 낮다)
     clip마다 -sum_c q_c log max(p_c, 1e-12). q는 manifests/soft_labels.csv의 p_A ... p_S(파일의 10자리 표기를 float64로
     읽는다), p는 oof_predictions.csv의 prob_<감정>(predict가 쓴 float64 softmax). seed와 모델마다 clip 평균.
  신뢰구간: 주 지표(src/evaluate.py compute_metrics)와 같은 화자 cluster bootstrap이다. 화자 순서는 (길이, 문자열) 정렬,
     추출은 src.eval_stats.bootstrap_indices(화자 수, evaluation.bootstrap_resamples, evaluation.bootstrap_seed) 한 번이고
     모든 seed와 모델에 같은 추출을 쓴다. 1은 뽑힌 화자 K개(중복 포함)의 화자별 값에서 하위 k개 평균(src.eval_stats의
     bottom25_mean과 같은 방식), 2는 화자별 CE 합과 clip 수를 뽑힌 횟수만큼 더한 clip 평균이다. 뽑힌 화자 집합마다 seed별
     B - A를 다시 계산해 seed 평균한 값의 백분위수(src.eval_stats.paired, numpy.percentile linear)다.

입력 검사 (하나라도 어긋나면 계산하지 않고 멈춘다)
  - oof 열이 predict가 쓰는 열과 같은 순서로 같다 (prob_ 열은 labels.class_names 순서).
  - (seed, 모델)이 training.seeds x (A, B)와 정확히 같고, 각 (seed, 모델)에 fold 0..n_folds-1이 모두 있고, 같은 seed의 A와 B가
    같은 clip을 같은 fold로 예측했다.
  - 주 지표와 같은 검사(src.evaluate._check_oof): (seed, 모델)마다 manifest clip 전체가 한 번씩, 행의 화자가 그 fold의 test
    화자, 화자와 정답이 manifest와 같다, 예측이 0..5.
  - 확률이 유한하고 0 이상이며 행 합이 1에서 1e-4 안이다.
  - soft label은 src.soft_labels.load_soft_labels로 읽어 meta, manifest 순서, 행 합을 대조한다.
  - oof 파일 옆에 predictions_meta.json이 있으면 oof sha256, 설정 sha256, manifest sha256, fold 파일 sha256을 대조한다.
    없으면 경고하고 산출물에 checked false로 남긴다.

산출물: --out을 줄 때만 JSON 하나를 새로 쓴다. 그 파일이 이미 있으면 계산하지 않고 멈춘다 (덮어쓰지 않는다). 시각과 절대
  경로를 넣지 않아 같은 입력과 같은 코드면 바이트 단위로 같다. --out이 없으면 표만 출력하고 아무것도 쓰지 않는다.
종료 코드: 0 정상, 2 입력 오류, 검사 실패, 기존 산출물로 멈춤 (아무것도 쓰지 않았다).

사용법 (저장소 루트에서, 가져온 결과 폴더 <결과>에 대해)
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/aux_metrics.py \\
      --oof <결과>/runs/final_p1/evaluation/oof_predictions.csv --config configs/v2_p1.yaml --out <저장소 밖>/aux_p1.json
"""
import argparse
import csv
import json
import platform
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

import src.evaluate as E  # noqa: E402
import src.train as T  # noqa: E402
from src.config import json_bytes, sha256_file  # noqa: E402
from src.dataset import load_folds, load_manifest  # noqa: E402
from src.eval_stats import bootstrap_indices, cluster_confusion, paired, resample_counts  # noqa: E402
from src.soft_labels import load_soft_labels  # noqa: E402

AUX_FORMAT = "tone_emotion_aux_metrics_v1"
BOTTOM_DIVISOR = 10            # k = max(1, floor(화자 수 / 10)) = floor(0.1 x 화자 수)
PROB_FLOOR = 1e-12             # log 전에 p를 이 값 이상으로 자른다
PROB_SUM_TOL = 1e-4            # 확률 행 합이 1에서 벗어나도 되는 폭
OOF_ID_COLUMNS = ("clip_id", "speaker_id", "label_id", "fold", "seed", "model", "pred_label_id")
BOTTOM_F1, VOTE_CE = "bottom10_speaker_macro_f1", "vote_cross_entropy"
EXIT_OK, EXIT_REFUSED = 0, 2


@dataclass(frozen=True)
class AuxSources:
    """입력 위치를 바꾼다. 테스트 전용이고 명령행에는 없다. None이면 설정의 고정 경로와 meta 대조를 쓴다."""
    manifest_path: Path = None
    folds_dir: Path = None
    soft_labels_path: Path = None
    verify_meta: bool = True


# ---------- 지표 정의 ----------
def n_bottom(n_speakers):
    """하위 화자 수 k = max(1, floor(0.1 x 화자 수)). 정수 나눗셈으로 계산한다 (91명이면 9)."""
    return max(1, int(n_speakers) // BOTTOM_DIVISOR)


def per_speaker_macro_f1(y_true, y_pred, cluster, n_clusters, n_classes):
    """화자(cluster)별 Macro-F1 [K]. 각 화자의 정답에 있는 감정(support_c > 0)의 F1_c = 2 tp_c / (support_c + n_pred_c) 평균.
    정답에 없는 감정은 평균에 넣지 않는다 (그 감정으로 예측한 clip은 정답 감정의 tp가 아니므로 recall만 낮춘다)."""
    cl_cm = cluster_confusion(y_true, y_pred, cluster, n_clusters, n_classes).astype(np.float64)
    support = cl_cm.sum(-1)
    present = support > 0
    n_present = present.sum(-1)
    empty = np.flatnonzero(n_present == 0)
    if empty.size:
        raise E.EvalError(f"표본이 없는 화자가 있다 (cluster 번호 {empty[:10].tolist()})")
    tp = np.diagonal(cl_cm, axis1=-2, axis2=-1)
    den = support + cl_cm.sum(-2)
    f1 = np.zeros_like(tp)
    np.divide(2.0 * tp, den, out=f1, where=present)  # 정답에 있는 감정은 support > 0이라 분모가 0이 아니다
    return (f1 * present).sum(-1) / n_present


def bottom_mean(values, k):
    """[..., K] -> [...]. 마지막 축을 오름차순으로 정렬한 앞 k개의 평균."""
    return np.sort(np.asarray(values, dtype=np.float64), axis=-1)[..., :k].mean(-1)


def clip_cross_entropy(q, p, floor=PROB_FLOOR):
    """clip별 -sum_c q_c log max(p_c, floor). q, p [N, C] -> [N] float64."""
    q, p = np.asarray(q, dtype=np.float64), np.asarray(p, dtype=np.float64)
    if q.shape != p.shape or q.ndim != 2:
        raise ValueError(f"q {q.shape}와 p {p.shape}는 같은 [N, C]여야 한다")
    return -(q * np.log(np.maximum(p, floor))).sum(1)


def mean_with_boot(values, cluster, n_clusters, counts):
    """clip 값 [N]의 평균과 그 bootstrap 값 [R]. bootstrap은 화자별 합과 clip 수를 뽑힌 횟수(counts [R, K])만큼 더한 평균."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(cluster, dtype=np.int64)
    sums = np.bincount(g, weights=v, minlength=n_clusters)
    n = np.bincount(g, minlength=n_clusters).astype(np.float64)
    w = np.asarray(counts, dtype=np.float64)
    return float(v.mean()), (w @ sums) / (w @ n)


# ---------- 입력 ----------
def read_oof(path, class_names):
    """oof_predictions.csv의 행(dict). 열이 predict가 쓰는 열과 같은 순서로 같아야 한다."""
    want = [*OOF_ID_COLUMNS, *(f"prob_{c}" for c in class_names)]
    with open(path, newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        head = list(reader.fieldnames or [])
        rows = list(reader)
    if head != want:
        raise E.EvalError(f"{path}: 열 {head}가 predict의 열 {want}와 다르다")
    bad = [i + 2 for i, r in enumerate(rows) if None in r or any(v is None or v == "" for v in r.values())]
    if bad:
        raise E.EvalError(f"{path}: 칸 수가 맞지 않거나 빈 칸이 있는 줄이 {len(bad)}개 있다 (줄 {bad[:5]})")
    return rows


def check_structure(rows, seeds, n_folds):
    """(seed, 모델) 집합, (seed, 모델)마다 fold 0..n_folds-1, 같은 seed의 A와 B가 같은 clip을 같은 fold로 예측했는지.
    어긋나면 어긋난 항목을 모두 담은 EvalError."""
    want_keys = {(s, m) for s in seeds for m in E.MODELS}
    by = {}
    for r in rows:
        try:
            key, f = (int(r["seed"]), r["model"]), int(r["fold"])
        except ValueError as e:
            raise E.EvalError(f"{r['clip_id']}: seed나 fold가 정수가 아니다 ({e})") from e
        if key not in want_keys:
            raise E.EvalError(f"설정에 없는 seed나 모델의 행이 있다: {key} (설정 seed {list(seeds)}, 모델 {list(E.MODELS)})")
        d = by.setdefault(key, {})
        if r["clip_id"] in d:
            raise E.EvalError(f"{r['clip_id']}: seed {key[0]} 모델 {key[1]}에서 두 번 예측했다")
        d[r["clip_id"]] = f
    problems = []
    missing = sorted(want_keys - set(by))
    if missing:
        problems.append(f"행이 없는 (seed, 모델): {missing}")
    for key in sorted(by):
        got = sorted(set(by[key].values()))
        if got != list(range(n_folds)):
            problems.append(f"seed {key[0]} 모델 {key[1]}: fold {got} (0~{n_folds - 1}이 모두 있어야 한다)")
    for s in seeds:
        a, b = by.get((s, "A")), by.get((s, "B"))
        if a is not None and b is not None and a != b:
            only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
            other_fold = sorted(c for c in set(a) & set(b) if a[c] != b[c])
            problems.append(f"seed {s}: A와 B의 clip 집합이 다르다 (A에만 {len(only_a)}개 {only_a[:3]}, B에만 {len(only_b)}개 "
                            f"{only_b[:3]}, fold가 다른 clip {len(other_fold)}개 {other_fold[:3]})")
    if problems:
        raise E.EvalError("A와 B의 짝 검사에서 어긋났다:\n  " + "\n  ".join(problems))


def check_probs(p, seed, model, clips):
    """확률 [N, C]가 유한하고 0 이상이며 행 합이 1에서 PROB_SUM_TOL 안인지. 어기면 EvalError."""
    bad = ~np.isfinite(p).all(1) | (p < 0).any(1)
    with np.errstate(invalid="ignore"):
        bad |= ~(np.abs(p.sum(1) - 1.0) <= PROB_SUM_TOL)
    if bad.any():
        i = np.flatnonzero(bad)
        raise E.EvalError(f"seed {seed} 모델 {model}: 확률이 유한하지 않거나 음수이거나 행 합이 1에서 {PROB_SUM_TOL}보다 "
                          f"벗어난 clip이 {i.size}개 있다 (예: {[clips[j] for j in i[:3]]}, 행 합 {p[i[:3]].sum(1).tolist()})")


def soft_label_matrix(cfg, manifest, sources):
    """(SoftLabels, q [N, C] float64, manifest clip 순). load_soft_labels로 meta, manifest 순서, 행 합을 대조한 뒤 같은 파일의
    10자리 표기를 float64로 다시 읽는다 (load_soft_labels는 float32로 내준다)."""
    sl = load_soft_labels(cfg, manifest, sources.soft_labels_path, verify_meta=sources.verify_meta)
    with open(sl.path, newline="", encoding="utf-8") as fp:
        rows = list(csv.reader(fp))[1:]
    q = np.array([[float(v) for v in r[2:]] for r in rows], dtype=np.float64)
    if tuple(r[0] for r in rows) != sl.clip_ids or not np.array_equal(q.astype(np.float32), sl.probs):
        raise E.EvalError(f"{sl.path}: 다시 읽은 soft label이 load_soft_labels의 값과 다르다")
    return sl, q


def check_predictions_meta(oof_path, oof_sha, cfg_sha, manifest, folds):
    """oof 옆의 predictions_meta.json과 대조한다. 있으면 기록할 dict, 없으면 경고하고 checked False."""
    mp = Path(oof_path).with_name(E.PRED_META)
    if not mp.is_file():
        print(f"경고: {mp.name}가 oof 옆에 없어 oof sha256과 예측 때 설정, manifest, fold를 대조하지 않았다", file=sys.stderr)
        return {"checked": False, "file_sha256": None, "run_group": None, "prediction_code_commit": None}
    try:
        pm = json.loads(mp.read_text(encoding="utf-8"))
    except ValueError as e:
        raise E.EvalError(f"{mp}를 읽을 수 없다 ({e})") from e
    data = pm.get("data") or {}
    problems = [what for what, ok in (
        (f"oof sha256이 {E.PRED_META}의 outputs_sha256과 다르다", (pm.get("outputs_sha256") or {}).get(E.OOF_FILE) == oof_sha),
        ("--config 파일이 예측 때 설정과 다르다", (pm.get("config") or {}).get("sha256") == cfg_sha),
        ("manifest가 예측 때와 다르다", data.get("manifest_sha256") == manifest.sha256),
        ("fold 파일이 예측 때와 다르다",
         data.get("fold_file_sha256") == {str(k): v.sha256 for k, v in sorted(folds.items())}),
    ) if not ok]
    if problems:
        raise E.EvalError(f"{mp}와 대조에서 어긋났다: {problems}")
    return {"checked": True, "file_sha256": sha256_file(mp), "run_group": pm.get("run_group"),
            "prediction_code_commit": (pm.get("eval_environment") or {}).get("commit")}


# ---------- 계산 ----------
def _side(d, seeds, n_res):
    return {"by_seed": {str(s): float(v) for s, v in zip(seeds, d["by_seed"])}, "point_estimate": d["mean"],
            "std_ddof1": d["std_ddof1"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "n_resamples": n_res}


def compute(cfg, rows, manifest, folds, q):
    """두 보조 지표. 돌려주는 값: {"bootstrap": ..., "metrics": {이름: {...}}, "counts": ...}. 쓰지 않는다."""
    ev = cfg["evaluation"]
    seeds = list(cfg["training"]["seeds"])
    C = len(cfg["labels"]["class_names"])
    level, R, bseed = ev["ci_level"], ev["bootstrap_resamples"], ev["bootstrap_seed"]
    if ev["ci_method"] != "percentile":
        raise E.EvalError(f"evaluation.ci_method {ev['ci_method']!r}는 지원하지 않는다 (percentile)")
    check_structure(rows, seeds, cfg["data"]["n_folds"])
    by = E._check_oof(rows, manifest, folds, seeds, C)  # 주 지표와 같은 검사
    clips = list(manifest.clip_ids)
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (len(clips), C):
        raise E.EvalError(f"soft label {q.shape}가 manifest clip 수와 클래스 수 ({len(clips)}, {C})와 다르다")
    y = np.array([manifest.label_of(c) for c in clips], dtype=np.int64)
    speakers = sorted(manifest.speakers, key=lambda s: (len(s), s))  # src/evaluate.py compute_metrics와 같은 순서
    spk_index = {s: i for i, s in enumerate(speakers)}
    g = np.array([spk_index[manifest.speaker_of(c)] for c in clips], dtype=np.int64)
    K = len(speakers)
    k = n_bottom(K)
    idx = bootstrap_indices(K, R, bseed)
    counts = resample_counts(idx, K)
    point = {BOTTOM_F1: {}, VOTE_CE: {}}
    boot = {BOTTOM_F1: {}, VOTE_CE: {}}
    for s in seeds:
        for m in E.MODELS:
            pred = np.array([by[(s, m)][c][0] for c in clips], dtype=np.int64)
            p = np.array([by[(s, m)][c][1] for c in clips], dtype=np.float64)
            check_probs(p, s, m, clips)
            f1 = per_speaker_macro_f1(y, pred, g, K, C)
            point[BOTTOM_F1][(s, m)], boot[BOTTOM_F1][(s, m)] = float(bottom_mean(f1, k)), bottom_mean(f1[idx], k)
            point[VOTE_CE][(s, m)], boot[VOTE_CE][(s, m)] = mean_with_boot(clip_cross_entropy(q, p), g, K, counts)
    present = np.zeros((K, C), dtype=bool)
    present[g, y] = True
    n_present = Counter(int(v) for v in present.sum(1))
    defs = {
        BOTTOM_F1: {
            "definition": f"seed와 모델마다 pooled OOF에서 화자별 Macro-F1(그 화자의 정답에 있는 감정만 평균)을 구해 "
                          f"오름차순 앞 k개(k = {k})의 평균",
            "better": "higher", "sign": "B_minus_A가 0보다 크면 B가 높다 (좋다)",
            "k": k, "k_rule": "max(1, floor(0.1 x 화자 수))", "n_speakers": K,
            "macro_f1_rule": "화자별 Macro-F1은 그 화자의 정답에 있는 감정만 평균한다 (support > 0인 감정). 각 감정의 "
                             "F1_c = 2 tp / (support + n_pred) (주 지표와 같은 식). 정답에 없는 감정으로 예측한 clip은 정답 "
                             "감정의 recall만 낮추고 그 예측 감정은 평균에 들어가지 않는다 (design.md 8절, 2026-12-12 사용자 결정)",
            "speakers_by_n_label_classes": {str(n): n_present[n] for n in sorted(n_present)},
            "bootstrap_rule": "뽑힌 화자 K개(중복 포함)의 화자별 값에서 하위 k개 평균",
        },
        VOTE_CE: {
            "definition": "seed와 모델마다 clip별 -sum_c q_c log max(p_c, 1e-12)의 clip 평균. q는 manifests/soft_labels.csv "
                          "(float64), p는 oof의 prob_<감정>",
            "better": "lower", "sign": "B_minus_A가 0보다 작으면 B의 cross-entropy가 낮다 (좋다)",
            "prob_floor": PROB_FLOOR, "n_clips": len(clips),
            "bootstrap_rule": "화자별 CE 합과 clip 수를 뽑힌 횟수만큼 더한 clip 평균",
        },
    }
    metrics = {}
    for name in (BOTTOM_F1, VOTE_CE):
        pr = paired([point[name][(s, "A")] for s in seeds], [point[name][(s, "B")] for s in seeds],
                    np.stack([boot[name][(s, "A")] for s in seeds]), np.stack([boot[name][(s, "B")] for s in seeds]), level)
        metrics[name] = {**defs[name], **{side: _side(pr[side], seeds, R) for side in ("A", "B", "B_minus_A")}}
    return {
        "seeds": seeds,
        "bootstrap": {"unit": "speaker_id", "n_clusters": K, "n_resamples": R, "seed": bseed, "ci_level": level,
                      "method": "src/evaluate.py compute_metrics와 같다: 화자를 (길이, 문자열) 순으로 번호 매기고 "
                                "src.eval_stats.bootstrap_indices(K, n_resamples, seed) 한 번을 모든 seed와 모델에 쓴다. 뽑힌 "
                                "화자 집합마다 seed별 B - A를 다시 계산해 seed 평균한 값의 백분위수 (src.eval_stats.paired, "
                                "numpy.percentile linear)"},
        "metrics": metrics,
        "counts": {"clips": len(clips), "speakers": K, "seeds": len(seeds), "n_folds": cfg["data"]["n_folds"],
                   "oof_rows": len(rows)},
    }


def run(oof_path, cfg_path, sources=None):
    """입력을 읽고 대조한 뒤 계산한다. 산출물 dict (쓰지 않는다)."""
    src = sources or AuxSources()
    cfg, _, cfg_sha = E._config(cfg_path)
    oof_path = Path(oof_path)
    oof_sha = sha256_file(oof_path)
    manifest = load_manifest(cfg, src.manifest_path, src.verify_meta)
    folds = {f.fold_id: f for f in load_folds(cfg, manifest, src.folds_dir, src.verify_meta)}
    pm = check_predictions_meta(oof_path, oof_sha, cfg_sha, manifest, folds)
    sl, q = soft_label_matrix(cfg, manifest, src)
    rows = read_oof(oof_path, cfg["labels"]["class_names"])
    res = compute(cfg, rows, manifest, folds, q)
    code = T.git_commit_info() or {}
    return {
        "format": AUX_FORMAT,
        "note": "scripts/aux_metrics.py가 쓴다. docs/design.md 8절의 CREMA-D 보조 지표 두 개를 oof_predictions.csv에서 사후 "
                "계산한다 (평가 코드는 학습 커밋과 같아야 해서 src/evaluate.py를 고치지 않았다). 숫자만 낸다. 판정 문장은 "
                "만들지 않는다. 같은 입력과 같은 코드면 바이트 단위로 같다",
        "inputs": {"oof_predictions_sha256": oof_sha, "predictions_meta": pm, "config_sha256": cfg_sha,
                   "manifest_sha256": manifest.sha256,
                   "fold_file_sha256": {str(k): v.sha256 for k, v in sorted(folds.items())},
                   "soft_labels_sha256": sl.sha256},
        "code": {"commit": code.get("commit"), "dirty": code.get("dirty"), "python": platform.python_version(),
                 "numpy": np.__version__},
        **res,
    }


# ---------- 출력 ----------
def format_table(result):
    """사람이 읽는 표 (stdout용)."""
    b = result["bootstrap"]
    lines = [f"CREMA-D 보조 지표 (pooled OOF, seed {result['seeds']}, 화자 {b['n_clusters']}명, "
             f"화자 bootstrap {b['n_resamples']}회 seed {b['seed']}, CI {b['ci_level']})"]
    for name, m in result["metrics"].items():
        better = "높을수록" if m["better"] == "higher" else "낮을수록"
        lines.append(f"[{name}] {better} 좋다. {m['sign']}")
        lines.append(f"  {'seed':>6}  {'A':>10}  {'B':>10}  {'B-A':>11}")
        for s in result["seeds"]:
            a, bb, d = (m[x]["by_seed"][str(s)] for x in ("A", "B", "B_minus_A"))
            lines.append(f"  {s:>6}  {a:>10.6f}  {bb:>10.6f}  {d:>+11.6f}")
        a, bb, d = (m[x] for x in ("A", "B", "B_minus_A"))
        lines.append(f"  {'mean':>6}  {a['point_estimate']:>10.6f}  {bb['point_estimate']:>10.6f}  "
                     f"{d['point_estimate']:>+11.6f}  CI [{d['ci_low']:+.6f}, {d['ci_high']:+.6f}]")
    return "\n".join(lines)


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/aux_metrics.py",
                                 description="CREMA-D 보조 지표 두 개(하위 화자 Macro-F1, 투표 분포 cross-entropy)를 "
                                             "oof_predictions.csv에서 사후 계산한다 (docs/design.md 8절)")
    ap.add_argument("--oof", type=Path, required=True, help="src.evaluate predict가 쓴 oof_predictions.csv")
    ap.add_argument("--config", type=Path, required=True, help="그 run group의 학습, 평가 설정 (configs/v2_p1.yaml 등)")
    ap.add_argument("--out", type=Path, default=None, help="결과 JSON. 주지 않으면 아무것도 쓰지 않는다. 있으면 덮어쓰지 않는다")
    return ap


def main(argv=None, *, sources=None):
    """종료 코드. sources(AuxSources)는 테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    try:
        if args.out is not None and args.out.exists():
            raise E.EvalError(f"{args.out}가 이미 있다. 덮어쓰지 않는다")
        result = run(args.oof, args.config, sources)
        if args.out is not None:
            E.write_all_new(args.out.parent, [(args.out.name, json_bytes(result))])
    except (E.EvalError, OSError, *E.INPUT_ERRORS) as e:
        print(f"멈춤: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(format_table(result), flush=True)
    if args.out is not None:
        print(f"썼다: {args.out}", flush=True)
    return EXIT_OK


__all__ = ["AuxSources", "bottom_mean", "check_structure", "clip_cross_entropy", "compute", "main", "mean_with_boot",
           "n_bottom", "per_speaker_macro_f1", "run"]

if __name__ == "__main__":
    sys.exit(main())
