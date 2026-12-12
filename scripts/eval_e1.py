"""추가 실험 E1 평가: 처음 보는 화자에 대한 불이익 (docs/design.md 13.1). 학습과 선택에 쓰지 않는 사후 평가다.

정의 (design.md 13.1에 고정. 결과를 보고 바꾸지 않는다)
  평가 문장: manifest의 sentence_code 12개를 알파벳 순으로 정렬한 위치 2, 6, 10(IOM, IWW, TSI)의 clip 1,492개.
    configs/e1_p1.yaml의 e1 절과 src.dataset.load_manifest가 정하고 대조한다. 학습, val, batch plan, 정규화 통계에는
    들어가지 않았다 (Manifest.clips_of가 뺀다).
  두 평가 집합 (fold F마다, 그 fold 실행의 best.pt로 예측)
    seen    fold F train 화자의 평가 문장 clip (Manifest.held_out_of(train 화자)). 한 화자는 train이었던 fold마다 들어간다.
    unseen  fold F test 화자의 평가 문장 clip (Manifest.held_out_of(test 화자)). clip마다 한 번 들어간다.
    val 화자의 평가 문장 clip은 쓰지 않는다.
  예측: best.pt(같은 fold val Macro-F1이 처음 최대인 epoch)를 학습과 같은 구조로 만들어(사전학습 가중치 없이, strict,
    float32) eval 모드에서 x와 n_real만 넣는다. 입력은 그 fold의 E1 train 통계로 정규화, 오른쪽 0 채움, 증강 없음,
    autocast 끔. 예측은 float32 logits의 argmax(같은 값이면 앞 클래스), 확률은 softmax(float64). 정답은 VoiceVote(label_id).
  지표: seed마다 fold 5개의 예측을 합친 pooled Macro-F1(src.eval_stats.cm_metrics, 클래스 0..C-1, zero_division 0)을
    seen과 unseen 각각 계산하고 seed 3개 평균을 낸다. 불이익 = seen - unseen (seed별 차이의 평균). UAR, accuracy도 같은
    방식으로 내고, 클래스별 F1은 점 추정만 낸다.
  신뢰구간: 화자 cluster bootstrap (evaluation.bootstrap_resamples 10,000회, bootstrap_seed 2026, percentile, ci_level 0.95).
    화자 91명을 src.evaluate와 같은 순서(sorted, 길이 먼저)로 두고 한 번 뽑은 화자 표본(중복 포함)을 seen, unseen, 모든 seed에
    함께 쓴다. seen에서는 뽑힌 화자가 train이었던 fold의 예측을 모두 쓴다 (화자별 confusion matrix를 fold에 걸쳐 더한 것).
    불이익의 bootstrap 값은 같은 표본의 seed별 seen - unseen의 평균이다 (src.eval_stats.paired에서 A=unseen, B=seen).
  읽는 법: 불이익의 CI 하한이 0보다 크면 처음 보는 화자에 대한 불이익을 측정 가능한 크기로 확인했다고 쓴다. 크기는 v2
    P1 OOF Macro-F1의 B - A(docs/results.md)와 나란히 보고한다. 문장은 이 스크립트가 만들지 않는다 (숫자만 낸다).
  참고 기록 (판정에 쓰지 않는다): 실행마다 batch plan의 앞 training.epochs epoch에서 한 번도 뽑히지 않은 train 화자.

관문 (하나라도 어긋나면 모델과 데이터를 열기 전에 멈춘다. 종료 코드 1)
  - 설정에 e1 절이 있고 e1.models가 [A]다 (아니면 종료 코드 2).
  - <run group>/final_cv_failures/에 실패 기록이 없다.
  - 설정의 fold x seed (15개)의 모델 A 실행마다 scripts/run_final_cv.py 판정(judge_pair, models=(A,))이 complete다:
    끝까지 학습, 실패 기록 없음, config.yaml 사본과 식별 정보의 설정 sha256이 --config와 같음, 지금 best.pt에 대한
    verify_checkpoint pass. last.pt는 요구하지 않는다 (가져온 사본에는 없을 수 있다).
  - 실행 기록의 환경 대조(environment_check, models=(A,))가 통과한다 (커밋, 패키지, 장치 이름이 하나, 계획 밖 폴더 없음).
대조 (어긋나면 멈춘다. 종료 코드 2)
  - 지금 코드의 src/와 configs/가 학습 커밋과 같다 (scripts/speaker_probe.code_state와 같은 규칙. git으로 확인하지 못하면
    경고와 함께 null로 남긴다).
  - 실행마다 src.evaluate.verify_run (설정, 전처리 해시, manifest, fold, E1 train과 val clip 목록, 캐시, fold의 E1 train
    통계, val Macro-F1 best epoch 규칙), run_meta.json의 clip_filter가 지금 manifest의 규칙과 같음, batch plan 두 파일의
    sha256이 식별 정보의 plan_data_sha256, plan_meta_sha256과 같음.
누수 방지
  - 예측한 clip이 모두 평가 문장 clip이고, seen은 그 fold의 train 화자, unseen은 test 화자인지 확인한다 (LeakageError).
  - 평가 집합은 학습과 선택에 쓰지 않는다. 이 스크립트는 체크포인트, 설정, 실행을 고르지 않는다.
  - MELD, RAVDESS, soft label을 열지 않는다.

산출물: --out <이름>.json과 같은 폴더의 <이름>_predictions.csv, <이름>_metrics.csv. 하나라도 이미 있으면 계산하지 않고
  멈춘다 (덮어쓰지 않는다). CSV를 먼저, JSON을 마지막에 쓴다. 시각과 절대 경로를 넣지 않아 같은 입력, 코드, 장치면
  바이트 단위로 같다. JSON에 설정, manifest, fold 파일, 통계, batch plan, best.pt의 sha256과 코드 커밋, 패키지 버전을 남긴다.
종료 코드: 0 정상, 1 관문을 통과하지 못해 시작하지 않음, 2 대조 실패, 기존 산출물, 인자나 입력 오류 (아무것도 쓰지 않았다).

사용법 (저장소 루트에서. 인스턴스와 Mac 명령 전체는 docs/runbook.md)
  인스턴스: LOGMEL_CACHE_DIR=/workspace/inputs/logmel uv run --frozen python scripts/eval_e1.py --runs-dir /workspace/runs \\
      --run-group e1_p1 --config configs/e1_p1.yaml --device cuda:0 --out /workspace/eval_e1/e1_p1.json
  Mac (fetch_results.sh 뒤): LOGMEL_CACHE_DIR=<캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/eval_e1.py \\
      --runs-dir <받은 폴더>/runs --run-group e1_p1 --config configs/e1_p1.yaml --device cpu --out <저장소 밖>/e1_p1.json
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(1, str(REPO / "scripts"))

import numpy as np  # noqa: E402

import speaker_probe as SP  # noqa: E402
import src.evaluate as E  # noqa: E402
import src.train as T  # noqa: E402
from src.audio_features import LeakageError, LogMelCache, load_norm_stats  # noqa: E402
from src.batch_sampler import plan_file_names  # noqa: E402
from src.config import cache_dir, json_bytes, repo_path, set_cpu_threads, sha256_bytes, sha256_file  # noqa: E402
from src.dataset import CremaLogMelDataset, load_folds, load_manifest  # noqa: E402
from src.eval_stats import (POOLED_METRICS, boot_confusion, bootstrap_indices, cluster_confusion, cm_metrics,  # noqa: E402
                            paired, resample_counts, seed_summary)

E1_FORMAT = "tone_emotion_e1_eval_v1"
MODEL = "A"
MODELS = (MODEL,)
SETS = ("seen", "unseen")
SET_ROLE = {"seen": "train", "unseen": "test"}  # 평가 집합 -> 그 화자의 fold 역할
PRED_SUFFIX, METRICS_SUFFIX = "_predictions.csv", "_metrics.csv"
METRIC_COLUMNS = ("quantity", "metric", "seed", "value", "ci_low", "ci_high", "ci_low_gt_0", "n_resamples")
EXIT_OK, EXIT_NOT_READY, EXIT_REFUSED = E.EXIT_OK, E.EXIT_NOT_READY, E.EXIT_REFUSED


@dataclass(frozen=True)
class E1Sources:
    """입력 위치를 바꾼다. 테스트 전용이고 명령행에는 없다. None이면 설정의 고정 경로와 meta 대조를 쓴다."""
    manifest_path: Path = None
    folds_dir: Path = None
    cache_dir: Path = None
    stats_path: Path = None
    plans_dir: Path = None
    verify_meta: bool = True


# ---------- 설정과 입력 ----------
def check_e1_config(cfg):
    """설정이 E1 설정인지 (e1 절, 모델 A만). 아니면 EvalError."""
    e1 = cfg.get("e1")
    if not isinstance(e1, dict):
        raise E.EvalError("설정에 e1 절이 없다. E1 평가는 configs/e1_p1.yaml로만 돈다")
    if list(e1.get("models") or []) != list(MODELS):
        raise E.EvalError(f"설정의 e1.models {e1.get('models')}가 {list(MODELS)}가 아니다")
    return e1


class E1Data:
    """manifest(E1 평가 문장 표시), fold 전체, 캐시(데이터 sha256 확인), fold별 E1 train 통계, batch plan 위치, 문장 코드.
    src.evaluate.verify_run이 읽는 이름(manifest, folds, cache, stats)을 그대로 쓴다. MELD, RAVDESS, soft label은 열지 않는다."""

    def __init__(self, cfg, sources=None):
        src = sources or E1Sources()
        try:
            self.manifest = load_manifest(cfg, src.manifest_path, src.verify_meta)
            self.folds = {f.fold_id: f for f in load_folds(cfg, self.manifest, src.folds_dir, src.verify_meta)}
            cdir = Path(src.cache_dir) if src.cache_dir is not None else cache_dir(cfg)
            self.cache = LogMelCache(cdir, cfg, self.manifest.sha256, verify_data=True)
            self.stats_path = Path(src.stats_path) if src.stats_path is not None \
                else repo_path(cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
            self.stats_file_sha256 = sha256_file(self.stats_path)
            self.stats = {f: load_norm_stats(self.stats_path, f) for f in self.folds}
        except E.INPUT_ERRORS as e:
            raise E.EvalError(f"입력이 규칙과 맞지 않는다. {type(e).__name__}: {e}") from e
        if self.manifest.clip_filter is None or not self.manifest.held_out:
            raise E.EvalError("manifest에 E1 평가 문장이 표시되지 않았다 (설정의 e1 절)")
        self.plans_dir = Path(src.plans_dir) if src.plans_dir is not None \
            else repo_path(cfg["sampler"]["batch_plans_dir"])
        self.sentence = SP.read_sentence_codes(self.manifest)


def eval_clips(manifest, fold, which):
    """평가 집합(seen, unseen)의 clip_id (manifest 순): 그 fold의 train(seen)이나 test(unseen) 화자의 평가 문장 clip."""
    return manifest.held_out_of(fold.speakers(SET_ROLE[which]))


def check_eval_rows(clip_ids, fold, manifest, which):
    """예측한 clip이 모두 평가 문장 clip이고 화자가 그 집합의 역할(seen은 train, unseen은 test)인지. 어기면 LeakageError."""
    role = SET_ROLE[which]
    allowed = fold.speakers(role)
    bad = [(c, manifest.speaker_of(c), fold.role_of(manifest.speaker_of(c))) for c in clip_ids
           if c not in manifest.held_out or manifest.speaker_of(c) not in allowed]
    if bad:
        raise LeakageError(f"fold {fold.fold_id} {which}: 평가 문장이 아니거나 {role} 화자가 아닌 clip {len(bad)}개를 "
                           f"예측했다 (예: {bad[:3]})")


def eval_dataset(cfg, fold, which, manifest, cache, stats):
    """평가 집합의 Dataset. 학습용 Dataset이 평가 문장 clip을 받지 않으므로 평가 문장 표시를 뺀 manifest 사본(같은 파일,
    같은 sha256)으로 만들고, clip 목록은 평가 문장 clip으로만 준다. 증강은 없다 (Dataset은 증강하지 않는다)."""
    ids = eval_clips(manifest, fold, which)
    check_eval_rows(ids, fold, manifest, which)
    plain = dataclasses.replace(manifest, held_out=frozenset(), clip_filter=None)
    return CremaLogMelDataset(cfg, fold, SET_ROLE[which], plain, cache, stats, clip_ids=ids)


def plan_check(plans_dir, fold_id, seed, ident):
    """batch plan 두 파일의 sha256이 식별 정보와 같은지. (어긋난 항목 목록, {파일 이름: sha256})."""
    out, shas = [], {}
    for name, key in zip(plan_file_names(fold_id, seed), ("plan_data_sha256", "plan_meta_sha256")):
        p = Path(plans_dir) / name
        shas[name] = sha256_file(p) if p.is_file() else None
        if shas[name] is None or shas[name] != ident.get(key):
            out.append(f"batch plan {name}의 sha256이 학습 기록의 {key}와 다르다")
    return out, shas


def never_drawn_speakers(plans_dir, fold, seed, manifest, epochs):
    """batch plan의 앞 epochs epoch에서 한 번도 뽑히지 않은 train 화자 (정렬). 참고 기록이며 판정에 쓰지 않는다."""
    arr = np.load(Path(plans_dir) / plan_file_names(fold.fold_id, seed)[0], allow_pickle=False)[:epochs]
    rows = np.unique(arr[arr >= 0])
    drawn = {manifest.speaker_of(manifest.clip_ids[int(i)]) for i in rows}
    return sorted(set(fold.train) - drawn, key=lambda s: (len(s), s))


# ---------- 관문 ----------
def check_gate(cfg, cfg_bytes, group_dir):
    """관문 (모듈 설명). 모델과 데이터를 열지 않는다. {"problems", "states", "environment"}."""
    fc = E.final_cv_tools()
    group_dir = Path(group_dir)
    plan, epochs = fc.build_plan(cfg), cfg["training"]["epochs"]
    problems, states = [], {}
    fdir = group_dir / fc.FAILURE_DIR
    recs = sorted(p.name for p in fdir.iterdir()) if fdir.is_dir() else []
    if recs:
        problems.append(f"{fc.FAILURE_DIR}/에 실패 기록 {len(recs)}개가 있다: {recs[:5]}")
    for f, s in plan:
        j = fc.judge_pair(group_dir, f, s, epochs, cfg_bytes, MODELS)
        states[f"fold {f} seed {s}"] = j["state"]
        if j["state"] != fc.COMPLETE:
            why = list(j["reasons"][:4]) + j["runs"][MODEL]["training_problems"][:2]
            problems.append(f"fold {f} seed {s}: run_final_cv 판정 {j['state']} ({'; '.join(why) or '기록이 없다'})")
    env = fc.environment_check(fc.group_run_metas(group_dir), None, plan, (), MODELS)
    problems += [f"환경 대조: {p}" for p in env["problems"]]
    return {"problems": problems, "states": states, "environment": env["values"]}


# ---------- 지표 ----------
def class_f1(cm):
    """confusion [C, C] -> 클래스별 F1 [C] (2 tp / (support + n_pred), 분모 0이면 0. cm_metrics의 Macro-F1과 같은 식)."""
    cm = np.asarray(cm, dtype=np.float64)
    tp, den = np.diagonal(cm), cm.sum(1) + cm.sum(0)
    out = np.zeros(cm.shape[0], dtype=np.float64)
    np.divide(2.0 * tp, den, out=out, where=den > 0)
    return out


def set_confusions(rows, seeds, spk_index, n_classes):
    """rows: [{"set", "seed", "speaker_id", "label_id", "pred"}] -> {(집합, seed): 화자별 confusion [K, C, C]}."""
    K = len(spk_index)
    out = {}
    for which in SETS:
        for s in seeds:
            sel = [r for r in rows if r["set"] == which and r["seed"] == s]
            if not sel:
                raise E.EvalError(f"{which} seed {s}: 예측 행이 없다")
            out[(which, s)] = cluster_confusion([r["label_id"] for r in sel], [r["pred"] for r in sel],
                                                [spk_index[r["speaker_id"]] for r in sel], K, n_classes)
    return out


def joint_bootstrap(cl, seeds, counts):
    """화자별 confusion {(집합, seed): [K, C, C]}과 뽑힌 횟수 [R, K] -> 점 추정과 bootstrap 값.

    같은 counts(한 번 뽑은 화자 표본)를 seen, unseen, 모든 seed에 쓴다. {(집합, 지표): (점 [S], bootstrap [S, R])}."""
    out = {}
    for which in SETS:
        pts = {k: [] for k in POOLED_METRICS}
        bts = {k: [] for k in POOLED_METRICS}
        for s in seeds:
            m = cm_metrics(cl[(which, s)].sum(0))
            bm = cm_metrics(boot_confusion(counts, cl[(which, s)]))
            for k in POOLED_METRICS:
                pts[k].append(float(m[k]))
                bts[k].append(bm[k])
        for k in POOLED_METRICS:
            out[(which, k)] = (np.asarray(pts[k]), np.stack(bts[k]))
    return out


def _summary_json(d):
    return {"by_seed": [float(x) for x in d["by_seed"]], "mean": d["mean"], "std_ddof1": d["std_ddof1"],
            "ci_low": d["ci_low"], "ci_high": d["ci_high"], **({"ci_low_gt_0": d["ci_low_gt_0"]}
                                                               if "ci_low_gt_0" in d else {})}


def compute_results(cfg, manifest, rows):
    """예측 행 -> (결과 dict, 지표 CSV 행). rows는 predict_rows의 행."""
    ev = cfg["evaluation"]
    if ev["ci_method"] != "percentile":
        raise E.EvalError(f"evaluation.ci_method {ev['ci_method']!r}는 지원하지 않는다 (percentile)")
    seeds = list(cfg["training"]["seeds"])
    names = list(cfg["labels"]["class_names"])
    C, level, R, bseed = len(names), ev["ci_level"], ev["bootstrap_resamples"], ev["bootstrap_seed"]
    speakers = sorted(manifest.speakers, key=lambda s: (len(s), s))  # src.evaluate.compute_metrics와 같은 순서
    spk_index = {s: i for i, s in enumerate(speakers)}
    K = len(speakers)
    idx = bootstrap_indices(K, R, bseed)
    counts = resample_counts(idx, K)
    cl = set_confusions(rows, seeds, spk_index, C)
    jb = joint_bootstrap(cl, seeds, counts)
    results, metric_rows = {}, []
    for k in POOLED_METRICS:
        (pu, bu), (ps, bs) = jb[("unseen", k)], jb[("seen", k)]
        pr = paired(pu, ps, bu, bs, level)  # A = unseen, B = seen -> B_minus_A = seen - unseen (불이익)
        results[k] = {"seen": _summary_json(pr["B"]), "unseen": _summary_json(pr["A"]),
                      "penalty_seen_minus_unseen": _summary_json(pr["B_minus_A"])}
        for q, d in (("seen", pr["B"]), ("unseen", pr["A"]), ("penalty_seen_minus_unseen", pr["B_minus_A"])):
            for s, v in zip(seeds, d["by_seed"]):
                metric_rows.append({"quantity": q, "metric": k, "seed": s, "value": float(v)})
            metric_rows.append({"quantity": q, "metric": k, "seed": "mean", "value": d["mean"], "ci_low": d["ci_low"],
                                "ci_high": d["ci_high"], "ci_low_gt_0": d.get("ci_low_gt_0"), "n_resamples": R})
    per_class = {}
    for which in SETS:
        f1 = np.stack([class_f1(cl[(which, s)].sum(0)) for s in seeds])
        per_class[which] = {c: {"by_seed": [float(x) for x in f1[:, i]], "mean": float(f1[:, i].mean())}
                            for i, c in enumerate(names)}
    per_class["penalty_seen_minus_unseen"] = {
        c: {"by_seed": [a - b for a, b in zip(per_class["seen"][c]["by_seed"], per_class["unseen"][c]["by_seed"])],
            "mean": per_class["seen"][c]["mean"] - per_class["unseen"][c]["mean"]} for c in names}
    for q, d in per_class.items():
        for c in names:
            for s, v in zip(seeds, d[c]["by_seed"]):
                metric_rows.append({"quantity": q, "metric": f"f1_{c}", "seed": s, "value": v})
            metric_rows.append({"quantity": q, "metric": f"f1_{c}", "seed": "mean", "value": d[c]["mean"]})
    counts_info = {}
    for which in SETS:
        sel = [r for r in rows if r["set"] == which]
        counts_info[which] = {
            "n_rows_by_seed": {str(s): sum(1 for r in sel if r["seed"] == s) for s in seeds},
            "n_clips": len({r["clip_id"] for r in sel}),
            "n_speakers": len({r["speaker_id"] for r in sel}),
            "label_counts_seed0": {names[c]: int(n) for c, n in enumerate(cl[(which, seeds[0])].sum((0, 2)))}}
    results["per_class_f1"] = per_class
    results["counts"] = counts_info
    results["bootstrap"] = {"unit": "speaker_id", "n_clusters": K, "n_resamples": R, "seed": bseed, "ci_level": level,
                            "ci_method": "percentile (numpy.percentile linear)",
                            "joint": "한 번 뽑은 화자 표본을 seen, unseen, 모든 seed에 함께 쓴다",
                            "indices_sha256": sha256_bytes(np.ascontiguousarray(idx).tobytes())}
    return results, metric_rows


def prediction_rows(manifest, sentence, preds, names):
    """preds: {(집합, seed, fold): (clip_id 목록, float32 logits)} -> 행 목록 (집합, seed, fold, manifest 순)."""
    rows = []
    for (which, s, f) in sorted(preds, key=lambda k: (SETS.index(k[0]), k[1], k[2])):
        ids, logits = preds[(which, s, f)]
        prob, pred = E.softmax64(logits), np.asarray(logits).argmax(1)
        for i, c in enumerate(ids):
            rows.append({"set": which, "seed": s, "fold_id": f, "clip_id": c, "speaker_id": manifest.speaker_of(c),
                         "sentence_code": sentence[c], "label_id": manifest.label_of(c), "pred": int(pred[i]),
                         **{f"prob_{n}": float(prob[i, j]) for j, n in enumerate(names)}})
    return rows


# ---------- 실행 ----------
def run(cfg_path, group_dir, device_name, sources=None):
    """관문, 대조, 예측, 지표. (결과 dict, 예측 CSV 바이트, 지표 CSV 바이트). 쓰지 않는다."""
    cfg, cfg_bytes, cfg_sha = E._config(cfg_path)
    e1 = check_e1_config(cfg)
    group_dir = Path(group_dir)
    try:
        device = T.resolve_device(device_name)
    except T.RunError as e:
        raise E.EvalError(str(e)) from e
    seeds, epochs = list(cfg["training"]["seeds"]), cfg["training"]["epochs"]
    plan = [(f, s) for s in seeds for f in range(cfg["data"]["n_folds"])]
    names_run = {(f, s): T.run_name(f, s, MODEL) for f, s in plan}
    gate = check_gate(cfg, cfg_bytes, group_dir)
    if gate["problems"]:
        raise E.NotReady(f"관문: 모델 A 실행 {len(plan)}개가 모두 complete여야 한다. 어긋난 항목 {len(gate['problems'])}건. "
                         "아무것도 계산하지 않았다:\n  " + "\n  ".join(gate["problems"]))
    train_commits = gate["environment"].get("code_commit") or []
    code = SP.code_state(group_dir.parent, train_commits)
    if code["changed_since_training"]:
        raise E.EvalError(f"지금 코드의 src/, configs/가 학습 커밋 {train_commits[0]}와 다르다: "
                          f"{code['changed_since_training'][:10]}. 학습과 같은 모델과 입력 코드에서만 돈다")
    if code["changed_since_training"] is None:
        print("주의: 지금 코드의 src/와 configs/가 학습 커밋과 같은지 git으로 확인하지 못했다 (기록만 한다)",
              file=sys.stderr, flush=True)
    set_cpu_threads(cfg["runtime"]["torch_threads"])
    det = T.set_determinism(cfg)
    data = E1Data(cfg, sources)

    problems, best_sha, plan_sha, never = [], {}, {}, {}
    for f, s in plan:  # 1단계: 대조만 한다
        name, d = names_run[(f, s)], group_dir / names_run[(f, s)]
        try:
            meta = json.loads((d / T.RUN_META).read_text(encoding="utf-8"))
            best_sha[name] = sha256_file(d / T.CKPT_DIR / T.BEST)
            best = T.load_checkpoint(d / T.CKPT_DIR / T.BEST)
        except Exception as e:  # noqa: BLE001  읽지 못한 이유를 모두 모아 알린다
            problems.append(f"{name}: run_meta.json이나 best.pt를 읽을 수 없다 ({type(e).__name__}: {e})")
            continue
        problems += E.verify_run(cfg, cfg_sha, data, d, f, s, MODEL, best, meta)
        if (meta.get("data") or {}).get("clip_filter") != data.manifest.clip_filter:
            problems.append(f"{name}: run_meta.json의 clip_filter가 지금 manifest의 E1 규칙과 다르다")
        pp, plan_sha[name] = plan_check(data.plans_dir, f, s, best.get("identity") or {})
        problems += [f"{name}: {p}" for p in pp]
        del best
        if not pp:
            never[name] = never_drawn_speakers(data.plans_dir, data.folds[f], s, data.manifest, epochs)
    if problems:
        raise E.EvalError(f"대조에서 {len(problems)}건이 어긋났다. 아무것도 계산하지 않았다:\n  " + "\n  ".join(problems))

    bs, nw = cfg["runtime"]["eval_batch_size"], cfg["runtime"]["num_workers"]
    preds = {}
    for f, s in plan:  # 2단계: 예측
        name = names_run[(f, s)]
        p = group_dir / name / T.CKPT_DIR / T.BEST
        if sha256_file(p) != best_sha[name]:
            raise E.EvalError(f"{name}: 대조 뒤 best.pt가 바뀌었다")
        try:
            best = T.load_checkpoint(p)
            net = E._load_model(cfg, MODEL, s, best["model_state"], device)
        except Exception as e:  # noqa: BLE001
            raise E.EvalError(f"{name}: best.pt를 모델에 싣지 못했다 ({type(e).__name__}: {e})") from e
        del best
        fold = data.folds[f]
        for which in SETS:
            try:
                ds = eval_dataset(cfg, fold, which, data.manifest, data.cache, data.stats[f])
            except E.INPUT_ERRORS as e:
                raise E.EvalError(f"{name} {which}: Dataset을 만들 수 없다 ({type(e).__name__}: {e})") from e
            logits, ids = E.infer(net, ds, device, bs, nw)
            if ids != list(ds.clip_ids):
                raise E.EvalError(f"{name} {which}: 예측 순서가 Dataset과 다르다")
            check_eval_rows(ids, fold, data.manifest, which)
            preds[(which, s, f)] = (ids, logits)
        del net
        print(f"[{name}] seen {len(preds[('seen', s, f)][0])}개, unseen {len(preds[('unseen', s, f)][0])}개 예측",
              flush=True)

    names = list(cfg["labels"]["class_names"])
    rows = prediction_rows(data.manifest, data.sentence, preds, names)
    results, metric_rows = compute_results(cfg, data.manifest, rows)
    pred_cols = ("set", "seed", "fold_id", "clip_id", "speaker_id", "sentence_code", "label_id", "pred",
                 *(f"prob_{n}" for n in names))
    pred_bytes = E._csv_bytes(pred_cols, rows)
    metric_bytes = E._csv_bytes(METRIC_COLUMNS, metric_rows)
    stats_files = {str(f): data.stats[f].clip_list_sha256 for f in sorted(data.stats)}
    out = {
        "format": E1_FORMAT,
        "note": "scripts/eval_e1.py가 쓴다. 추가 실험 E1(docs/design.md 13.1)의 사후 평가다. 학습과 선택에 쓰지 않는다. 숫자만 "
                "낸다. 같은 입력, 코드, 장치면 바이트 단위로 같다",
        "run_group": group_dir.name,
        "definition": {
            "held_out": data.manifest.clip_filter,
            "sets": {"seen": "fold마다 train 화자의 평가 문장 clip (화자는 train이었던 fold마다 들어간다)",
                     "unseen": "fold마다 test 화자의 평가 문장 clip (clip마다 한 번)"},
            "prediction": "fold 실행의 best.pt (val Macro-F1이 처음 최대인 epoch). 그 fold의 E1 train 통계로 정규화, 증강 "
                          "없음, autocast 끔, float32 logits argmax (같은 값이면 앞 클래스), 확률은 softmax float64",
            "label": "VoiceVote (manifest label_id)",
            "metric": "seed마다 fold 5개 예측을 합친 pooled 지표 (src.eval_stats.cm_metrics), seed 3개 평균",
            "penalty": "seen - unseen (seed별 차이의 평균). CI 하한이 0보다 크면 처음 보는 화자에 대한 불이익을 측정 가능한 "
                       "크기로 확인했다. 크기는 v2 P1 OOF Macro-F1 B - A (docs/results.md)와 나란히 보고한다",
            "bootstrap": "화자 cluster. 한 번 뽑은 화자 표본을 seen, unseen, 모든 seed에 함께 쓴다. seen에서는 그 화자가 "
                         "train이었던 fold의 예측을 모두 쓴다",
        },
        "inputs": {"config": {"name": Path(cfg_path).name, "sha256": cfg_sha, "e1": e1},
                   "manifest_sha256": data.manifest.sha256,
                   "fold_file_sha256": {str(k): v.sha256 for k, v in sorted(data.folds.items())},
                   "norm_stats_file_sha256": data.stats_file_sha256,
                   "norm_stats_clip_list_sha256": stats_files,
                   "cache_data_sha256": data.cache.data_sha256,
                   "feature_config_sha256": data.cache.feature_config_sha256,
                   "batch_plan_sha256": plan_sha,
                   "best_pt_sha256": {n: best_sha[n] for n in names_run.values()}},
        "gate": {"rule": "모델 A 실행 15개가 run_final_cv 판정 complete (last.pt는 요구하지 않는다), 실패 기록 없음, 환경 "
                         "대조 통과", "states": gate["states"],
                 "training_device_name": gate["environment"].get("device_name")},
        "code": code,
        "packages": T.package_info(),
        "inference": {"device": T.device_info(device), "dtype": "float32", "autocast": False,
                      "model_input": "x, n_real (Speaker ID 없음)", "normalization": "그 fold의 E1 train 통계",
                      "batch_size": bs, "num_workers": nw, "determinism": det},
        "results": results,
        "reference_notes": {
            "train_speakers_never_drawn_in_plan": never,
            "rule": "실행마다 batch plan의 앞 training.epochs epoch에서 한 번도 뽑히지 않은 train 화자. 그 화자의 평가 문장 "
                    "clip도 seen에 들어간다 (정의대로). 판정에 쓰지 않는 참고 기록이다"},
    }
    return out, pred_bytes, metric_bytes


# ---------- 출력 ----------
def output_paths(out):
    out = Path(out)
    return out, out.with_name(out.stem + PRED_SUFFIX), out.with_name(out.stem + METRICS_SUFFIX)


def format_table(result):
    r = result["results"]
    lines = [f"E1 평가 ({result['run_group']}. 모델 A, 평가 문장 {', '.join(result['definition']['held_out']['held_out_codes'])})",
             f"  {'지표':<10} {'seen':>10} {'unseen':>10} {'seen-unseen':>12}  CI(불이익)"]
    for k in POOLED_METRICS:
        p = r[k]["penalty_seen_minus_unseen"]
        lines.append(f"  {k:<10} {r[k]['seen']['mean']:>10.4f} {r[k]['unseen']['mean']:>10.4f} {p['mean']:>+12.4f}  "
                     f"[{p['ci_low']:+.4f}, {p['ci_high']:+.4f}] 하한>0 {p['ci_low_gt_0']}")
    c = r["counts"]
    lines.append(f"  행 수 seen {c['seen']['n_rows_by_seed']}, unseen {c['unseen']['n_rows_by_seed']}")
    nd = {k: v for k, v in result["reference_notes"]["train_speakers_never_drawn_in_plan"].items() if v}
    if nd:
        lines.append(f"  참고: batch plan에서 한 번도 뽑히지 않은 train 화자 {nd}")
    return "\n".join(lines)


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/eval_e1.py",
                                 description="추가 실험 E1 평가 (docs/design.md 13.1). 학습과 선택에 쓰지 않는다")
    ap.add_argument("--runs-dir", type=Path, required=True, help="실행 기록 위치 (<runs dir>/<run group>/)")
    ap.add_argument("--run-group", required=True, help="실행 묶음 이름 (e1_p1)")
    ap.add_argument("--config", type=Path, required=True, help="E1 학습 설정 (configs/e1_p1.yaml, 실행 폴더의 사본과 같아야 한다)")
    ap.add_argument("--device", default="cpu", help="cpu 또는 cuda:N")
    ap.add_argument("--out", type=Path, required=True,
                    help=f"결과 JSON. 같은 폴더에 <이름>{PRED_SUFFIX}, <이름>{METRICS_SUFFIX}도 쓴다. 있으면 덮어쓰지 않는다")
    return ap


def main(argv=None, *, sources=None):
    """종료 코드. sources(E1Sources)는 테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    try:
        if args.out.suffix != ".json":
            raise E.EvalError(f"--out은 .json 파일이다: {args.out}")
        paths = output_paths(args.out)
        present = [str(p) for p in paths if p.exists()]
        if present:
            raise E.EvalError(f"{present}가 이미 있다. 덮어쓰지 않는다")
        result, pred_bytes, metric_bytes = run(args.config, Path(args.runs_dir).resolve() / args.run_group, args.device,
                                               sources)
        result["files"] = {paths[1].name: sha256_bytes(pred_bytes), paths[2].name: sha256_bytes(metric_bytes)}
        E.write_all_new(args.out.parent, [(paths[1].name, pred_bytes), (paths[2].name, metric_bytes),
                                          (paths[0].name, json_bytes(result))])
    except E.NotReady as e:
        print(f"시작하지 않음: {e}", file=sys.stderr)
        return EXIT_NOT_READY
    except (E.EvalError, LeakageError, OSError, *E.INPUT_ERRORS) as e:
        print(f"멈춤: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(format_table(result), flush=True)
    print(f"썼다: {', '.join(str(p) for p in output_paths(args.out))}", flush=True)
    return EXIT_OK


__all__ = ["E1Data", "E1Sources", "check_e1_config", "check_eval_rows", "check_gate", "class_f1", "compute_results",
           "eval_clips", "eval_dataset", "joint_bootstrap", "main", "never_drawn_speakers", "plan_check",
           "prediction_rows", "run", "set_confusions"]

if __name__ == "__main__":
    sys.exit(main())
