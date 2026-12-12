"""RAVDESS zero-shot 평가 (docs/design.md 13.2절 E2). 학습 없음. 탐색 결과이며 판정과 선택에 쓰지 않는다.

정의 (design.md 13.2절. 결과를 보고 바꾸지 않는다)
  모델: run group(final_p1 또는 final_p2)의 checkpoints/best.pt 30개 (fold x seed x A, B). 다시 학습하지 않는다.
    last.pt는 쓰지 않고 없어도 된다.
  입력: scripts/build_ravdess_cache.py가 만든 정규화 전 log-mel (16 kHz, 앞에서부터 4.5초). 모델마다 그 모델이 학습한 fold의
    train 통계(outputs/stage1/norm_stats.json)로 정규화하고 오른쪽을 0으로 채운다. MELD와 같은 src.meld.MeldLogMelDataset을 쓴다.
    설정의 normalization.level이 utterance_mean(E3-L, configs/e3_l.yaml)이면 통계는 그 설정의 cache.stage1_dir에 있고, 정규화
    전에 clip의 바닥값이 아닌 bin 평균을 뺀다 (src/level_norm.py, docs/design.md 14.5).
  추론: src.evaluate.infer 그대로 (eval 모드, inference_mode, autocast 끔, float32, 모델 입력은 x와 n_real뿐). 예측은 float32
    logits의 argmax(같은 값이면 앞 클래스), 확률은 src.evaluate.softmax64 (float64).
  지표: src/evaluate.py compute_metrics의 MELD 집계와 같다. 모델(fold, seed)마다 Macro-F1, UAR, accuracy, 클래스별 recall
    (src.eval_stats.cm_metrics, 클래스 6개 전체). seed 값 = 그 seed의 fold 모델 값 평균, mean = seed 값의 평균, std_ddof1 = seed
    값의 표준편차, models_std_ddof1 = 모델 15개 값의 표준편차. B - A는 같은 fold와 seed의 차이다.
  신뢰구간: 배우 cluster bootstrap. 배우 순서는 sorted(set(actor), key=str) (MELD 대화 단위와 같은 방식), 추출은
    src.eval_stats.bootstrap_indices(배우 수, evaluation.bootstrap_resamples, evaluation.bootstrap_seed) 한 번이고 모든 모델과 두
    표본에 같은 추출을 쓴다. 뽑힌 횟수만큼 배우별 confusion을 더해 지표를 다시 계산하고, seed별 값(fold 평균)과 그 B - A의 seed
    평균에 대한 백분위수 (src.eval_stats.paired, numpy.percentile linear). recall 행에는 신뢰구간이 없다 (MELD와 같다).
  표본: ravdess = 평가 목록 전체(1,056개), ravdess_strong = intensity 02이거나 neutral인 clip(576개, design.md 13.2절 보조).
  RAVDESS 값(라벨 대응, 목록, 캐시 위치)은 설정 sha256이 학습 기록과 달라지지 않게 scripts/build_ravdess_list.py에 둔다.

관문 (하나라도 어긋나면 모델과 데이터를 열기 전에 멈춘다. 종료 코드 1)
  - src.evaluate.check_runs_complete (test 평가와 같은 관문): 실행 30개가 모두 complete (끝까지 학습, 실패 기록 없음, config.yaml
    사본과 설정 sha256이 --config와 같음, 지금 best.pt에 대한 verify pass, A와 B 대조 통과), 실행 기록의 환경이 하나다.
    last.pt는 보지 않는다 (verify pass 기록이 있으면 complete다).
  - test 평가가 끝났다: <run group>/evaluation/predictions_meta.json이 있고 형식과 설정 sha256이 맞고 실행 30개의 best.pt sha256이
    지금 파일과 같다 (scripts/speaker_probe.py check_evaluated). 예측 파일과 지표 파일은 읽지 않는다.
대조 (어긋나면 멈춘다. 종료 코드 2)
  - 코드: 학습 커밋(실행 기록의 커밋)의 소스와 지금 작업 트리의 소스를 함수 단위로 대조한다. INFERENCE_CODE(모델, 입력, 추론,
    지표 함수)가 지금 작업 트리에서 같아야 하고, 캐시 meta의 feature_code_sha256(캐시를 만든 전처리 함수)이 학습 커밋의 같은
    함수와 같아야 한다. 다른 파일과 함수의 변경(다른 실험의 코드)은 막지 않고 커밋과 dirty만 기록한다. git으로 학습 커밋을
    읽지 못하면 멈추지 않고 경고와 함께 null로 남긴다.
  - 실행마다 src.evaluate.verify_run (설정, 전처리 해시, manifest, fold, train과 val clip 목록, CREMA-D 캐시, fold train 통계,
    val Macro-F1 best epoch 규칙). best.pt를 읽지 못하거나 strict로 싣지 못하면 멈춘다.
  - RAVDESS 목록 sha256이 meta와 같고, RAVDESS 캐시가 그 목록으로 만든 것이고(데이터 sha256 확인) 전처리 설정 해시가 CREMA-D
    캐시, 정규화 통계와 같다.
누수 방지: CREMA-D test 예측(oof_predictions.csv), MELD 목록과 캐시와 예측을 읽지 않는다. CREMA-D Dataset을 만들지 않는다.
  CREMA-D manifest, fold, 캐시, 정규화 통계는 체크포인트 대조(verify_run)와 정규화에만 쓴다.

산출물: --out을 줄 때만 쓴다. <out>(JSON)과 같은 폴더의 <out 이름>_predictions.csv(예측과 확률, MELD 예측 파일과 같은 열),
  <out 이름>_by_model.csv(표본과 모델별 지표), <out 이름>_summary.csv(src/evaluate.py metrics_summary.csv와 같은 열). 하나라도
  이미 있으면 계산하지 않고 멈춘다 (덮어쓰지 않는다). CSV를 먼저, JSON을 마지막에 쓴다. 시각과 절대 경로를 넣지 않아 같은 입력,
  코드, 장치면 바이트 단위로 같다. --out이 없으면 표만 출력하고 아무것도 쓰지 않는다.
  --smoke: 관문, 대조를 모두 하고 첫 실행 하나만 예측해 걸린 시간과 30개 예상 시간을 출력한다. 점수는 계산하지 않고 아무것도
  쓰지 않는다 (--out과 함께 쓸 수 없다).
종료 코드: 0 정상, 1 관문을 통과하지 못해 시작하지 않음, 2 대조 실패, 기존 산출물, 인자나 입력 오류 (아무것도 쓰지 않았다).

사용법 (저장소 루트에서)
  LOGMEL_CACHE_DIR=<CREMA-D 캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/eval_ravdess.py \\
      --runs-dir <runs dir> --run-group final_p1 --config configs/v2_p1.yaml --device cpu --out <저장소 밖>/ravdess_p1.json
"""
import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import build_ravdess_cache as BC  # noqa: E402
import build_ravdess_list as BL  # noqa: E402
import speaker_probe as SP  # noqa: E402
import src.evaluate as E  # noqa: E402
import src.train as T  # noqa: E402
from src.audio_features import LeakageError, LogMelCache, load_norm_stats  # noqa: E402
from src.config import (cache_dir, input_kind, json_bytes, repo_path, set_cpu_threads, sha256_bytes,  # noqa: E402
                        sha256_file)
from src.dataset import load_folds, load_manifest  # noqa: E402
from src.eval_stats import (POOLED_METRICS, boot_confusion, bootstrap_indices, cluster_confusion, cm_metrics,  # noqa: E402
                            paired, resample_counts)

RAVDESS_FORMAT = "tone_emotion_ravdess_eval_v1"
SUBSETS = ("ravdess", "ravdess_strong")
PRED_SUFFIX, MODEL_SUFFIX, SUMMARY_SUFFIX = "_predictions.csv", "_by_model.csv", "_summary.csv"
MODEL_COLUMNS_HEAD = ("subset", "fold", "seed", "model", "n")
# 결과를 정하는 함수. 학습 커밋의 소스와 같아야 한다 (None은 파일 전체)
INFERENCE_CODE = {
    "src/models.py": None,
    "src/dataset.py": ("make_input",),
    "src/meld.py": ("MeldLogMelDataset",),
    "src/level_norm.py": ("level_of", "floor_db", "level_settings", "settings_sha256", "utterance_mean", "UtteranceCenter",
                          "center_of", "check_stats", "input_transform"),  # E3-L (MeldLogMelDataset이 부른다)
    "src/audio_features.py": ("Moments", "IndexRow", "_parse_index", "LogMelCache", "NormStats", "load_norm_stats"),
    "src/train.py": ("load_checkpoint",),
    "src/evaluate.py": ("infer", "softmax64", "_load_model"),
    "src/eval_stats.py": ("_safe_div", "cm_metrics", "cluster_confusion", "bootstrap_indices", "resample_counts",
                          "boot_confusion", "percentile_ci", "seed_summary", "paired"),
}
# 파형 입력(E3-W, design.md 14.3절)의 같은 대조 대상. 캐시를 만든 함수는 scripts/build_wave_cache.py의 FEATURE_CODE다
WAVE_INFERENCE_CODE = {
    "src/models.py": None,
    "src/models_wavlm.py": None,
    "src/input_waveform.py": ("pad_wave", "WaveRow", "WaveCache", "_check_cache", "MeldWaveDataset", "audio_config_hash"),
    "src/train.py": ("load_checkpoint",),
    "src/evaluate.py": ("infer", "softmax64", "_load_model"),
    "src/eval_stats.py": INFERENCE_CODE["src/eval_stats.py"],
}
EXIT_OK, EXIT_NOT_READY, EXIT_REFUSED = E.EXIT_OK, E.EXIT_NOT_READY, E.EXIT_REFUSED


@dataclass(frozen=True)
class RavdessSources:
    """입력 위치를 바꾼다. 테스트 전용이고 명령행에는 없다. None이면 설정의 고정 경로와 meta 대조를 쓴다."""
    manifest_path: Path = None
    folds_dir: Path = None
    cache_dir: Path = None
    stats_path: Path = None
    verify_meta: bool = True
    ravdess_list: Path = None
    ravdess_meta: Path = None
    ravdess_cache_dir: Path = None


class RavdessData:
    """CREMA-D manifest, fold 전체, CREMA-D 캐시(데이터 sha256 확인), fold별 train 통계 (verify_run이 읽는 이름 그대로),
    RAVDESS 목록과 캐시. MELD와 CREMA-D 예측은 열지 않는다."""

    def __init__(self, cfg, sources=None):
        src = sources or RavdessSources()
        try:
            self.manifest = load_manifest(cfg, src.manifest_path, src.verify_meta)
            self.folds = {f.fold_id: f for f in load_folds(cfg, self.manifest, src.folds_dir, src.verify_meta)}
            cdir = Path(src.cache_dir) if src.cache_dir is not None else cache_dir(cfg)
            kind = input_kind(cfg)
            if kind == "waveform":  # E3-W: 파형 캐시 (RAVDESS도), 정규화 통계 없음 (fold마다 None)
                from src.input_waveform import WaveCache, ravdess_wave_cache_dir
                cache_cls, default_rdir = WaveCache, ravdess_wave_cache_dir(cfg)
                self.cache = WaveCache(cdir, cfg, self.manifest.sha256, verify_data=True)
                self.stats_path = self.stats_file_sha256 = None
                self.stats = {f: None for f in self.folds}
            elif kind == "ast_fbank":  # E3-T: AST fbank 캐시 (RAVDESS도, 시험용 캐시 거부), AudioSet 고정 정규화
                from src import input_ast as IA
                cache_cls, default_rdir = IA.open_eval_cache, IA.ravdess_cache_dir(cfg)
                self.cache = IA.open_eval_cache(cdir, cfg, self.manifest.sha256)
                self.stats_path = self.stats_file_sha256 = None
                self.stats = IA.fold_norms(cfg, self.folds, self.cache)
            else:
                cache_cls, default_rdir = LogMelCache, BL.ravdess_cache_dir()
                self.cache = LogMelCache(cdir, cfg, self.manifest.sha256, verify_data=True)
                self.stats_path = Path(src.stats_path) if src.stats_path is not None \
                    else repo_path(cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
                self.stats_file_sha256 = sha256_file(self.stats_path)
                self.stats = {f: load_norm_stats(self.stats_path, f) for f in self.folds}
            self.rlist = BL.load_ravdess_list(cfg, src.ravdess_list, src.ravdess_meta)
            self.rmeta_path = Path(src.ravdess_meta) if src.ravdess_meta is not None else repo_path(BL.META_PATH)
            rdir = Path(src.ravdess_cache_dir) if src.ravdess_cache_dir is not None else default_rdir
            self.rcache = cache_cls(rdir, cfg, self.rlist.sha256, verify_data=True)
        except E.INPUT_ERRORS as e:
            raise E.EvalError(f"입력이 규칙과 맞지 않는다. {type(e).__name__}: {e}") from e
        if self.rcache.feature_config_sha256 != self.cache.feature_config_sha256:
            raise E.EvalError("RAVDESS 캐시와 CREMA-D 캐시의 전처리 설정 해시가 다르다")
        if tuple(self.rcache.clip_ids) != self.rlist.clip_ids:
            raise E.EvalError("RAVDESS 캐시의 clip 목록이 평가 목록과 다르다")
        self.rcache_meta_sha256 = sha256_file(self.rcache.dir / "meta.json")
        self.n_truncated = sum(1 for r in self.rcache.rows if r.truncated)


# ---------- 코드 대조 ----------
def code_state(runs_dir, train_commits, cache_meta, inference_code=None, feature_code=None):
    """지금 코드의 커밋과 dirty, 학습 커밋과의 함수 단위 대조. changed가 None이면 git으로 확인하지 못했다.
    inference_code와 feature_code가 None이면 log-mel 입력의 INFERENCE_CODE와 BC.FEATURE_CODE다 (E3-W는 WAVE_INFERENCE_CODE와
    build_wave_cache.FEATURE_CODE, E3-T는 INFERENCE_CODE에 src/input_ast.py의 INFERENCE_CODE를 더한 것과 그 FEATURE_CODE)."""
    inference_code = inference_code or INFERENCE_CODE
    feature_code = feature_code or BC.FEATURE_CODE
    code = T.resolve_commit(torch.device("cpu"), True, runs_dir)
    out = {"commit": code.get("commit"), "source": code.get("source"), "dirty": code.get("dirty"),
           "n_status_lines": code.get("n_status_lines"), "training_code_commit": list(train_commits),
           "checked_inference_code": {k: (list(v) if v else "파일 전체") for k, v in inference_code.items()},
           "checked_feature_code": {k: list(v) for k, v in feature_code.items()},
           "rule": "학습 커밋의 소스(git show)와 지금 작업 트리의 INFERENCE_CODE, 캐시 meta의 feature_code_sha256을 함수 단위 "
                   "sha256으로 대조한다. 다른 함수와 파일의 변경은 막지 않는다. null이면 git으로 확인하지 못했다",
           "changed_inference_code": None, "changed_feature_code": None}
    if len(train_commits) != 1 or train_commits[0] in (None, "unknown"):
        return out
    c = train_commits[0]

    def at_commit(path):
        return T._git("show", f"{c}:{path}")

    ref_inf, ref_feat = BL.code_digests(inference_code, at_commit), BL.code_digests(feature_code, at_commit)
    if any(v is None for v in (*ref_inf.values(), *ref_feat.values())):
        return out
    cur_inf = BL.code_digests(inference_code, BL.worktree_source)
    cache_feat = cache_meta.get("feature_code_sha256") or {}

    def diff(ref, cur):
        return [f"{p}:{n}" for p, d in ref.items() for n, h in d.items() if h is None or (cur.get(p) or {}).get(n) != h]

    out["changed_inference_code"] = diff(ref_inf, cur_inf)
    out["changed_feature_code"] = diff(ref_feat, cache_feat)
    return out


# ---------- 지표 ----------
def compute_metrics(cfg, rlist, preds):
    """preds {(fold, seed, model): 예측 [N]} -> (summary 행, 모델 행, 요약 dict, bootstrap 정보).
    src/evaluate.py compute_metrics의 MELD 집계와 같은 계산이고 cluster 단위만 배우다."""
    ev = cfg["evaluation"]
    if ev["ci_method"] != "percentile":
        raise E.EvalError(f"evaluation.ci_method {ev['ci_method']!r}는 지원하지 않는다 (percentile)")
    seeds = list(cfg["training"]["seeds"])
    folds_ids = list(range(cfg["data"]["n_folds"]))
    names = list(cfg["labels"]["class_names"])
    C, level, R, bseed = len(names), ev["ci_level"], ev["bootstrap_resamples"], ev["bootstrap_seed"]
    if set(preds) != set(E.expected_runs(cfg)):
        raise E.EvalError("예측의 (fold, seed, model) 조합이 설정과 다르다")
    y = np.array(rlist.label, dtype=np.int64)
    levels = {v: i for i, v in enumerate(sorted(set(rlist.actor), key=str))}
    g = np.array([levels[v] for v in rlist.actor], dtype=np.int64)
    K = len(levels)
    idx = bootstrap_indices(K, R, bseed)
    counts = resample_counts(idx, K)
    masks = {"ravdess": np.ones(len(y), dtype=bool), "ravdess_strong": np.array(rlist.strong, dtype=bool)}
    summary, model_rows, brief = [], [], {}
    for ds, mask in masks.items():
        per_model = {}
        for (f, s, m), p in sorted(preds.items()):
            cl = cluster_confusion(y[mask], np.asarray(p, dtype=np.int64)[mask], g[mask], K, C)
            cm = cl.sum(0)
            mm = cm_metrics(cm)
            boot = cm_metrics(boot_confusion(counts, cl))
            per_model[(f, s, m)] = {"point": {k: float(mm[k]) for k in POOLED_METRICS}, "recall": mm["recall"],
                                    "boot": {k: boot[k] for k in POOLED_METRICS}}
            model_rows.append([ds, f, s, m, int(cm.sum()), *(float(mm[k]) for k in POOLED_METRICS),
                               *(float(v) for v in mm["recall"])])

        def seed_level(m, metric, kind="point", ci=None):
            out = []
            for s in seeds:
                if kind == "point":
                    v = [per_model[(f, s, m)]["point"][metric] if ci is None else per_model[(f, s, m)]["recall"][ci]
                         for f in folds_ids]
                else:
                    v = [per_model[(f, s, m)]["boot"][metric] for f in folds_ids]
                out.append(np.mean(v, axis=0))
            return np.array(out)

        def model_std(metric, ci=None):
            def val(f, s, m):
                x = per_model[(f, s, m)]
                return x["point"][metric] if ci is None else x["recall"][ci]
            vals = {m: [val(f, s, m) for s in seeds for f in folds_ids] for m in E.MODELS}
            vals["B_minus_A"] = [val(f, s, "B") - val(f, s, "A") for s in seeds for f in folds_ids]
            return {k: {"models_std_ddof1": float(np.std(v, ddof=1)) if len(v) >= 2 else None, "n_models": len(v)}
                    for k, v in vals.items()}

        brief[ds] = {}
        for metric in POOLED_METRICS:
            pr = paired(seed_level("A", metric), seed_level("B", metric), seed_level("A", metric, "boot"),
                        seed_level("B", metric, "boot"), level)
            extra = model_std(metric)
            summary += E._rows_for(ds, metric, pr, seeds, R, extra=extra)
            brief[ds][metric] = {
                k: {"by_seed": {str(s): float(v) for s, v in zip(seeds, pr[k]["by_seed"])}, "mean": pr[k]["mean"],
                    "std_ddof1": pr[k]["std_ddof1"], "ci_low": pr[k]["ci_low"], "ci_high": pr[k]["ci_high"],
                    **({"ci_low_gt_0": pr[k]["ci_low_gt_0"]} if k == "B_minus_A" else {}),
                    "models_std_ddof1": extra[k]["models_std_ddof1"], "n_models": extra[k]["n_models"]}
                for k in ("A", "B", "B_minus_A")}
        for ci, cname in enumerate(names):
            pr = paired(seed_level("A", None, ci=ci), seed_level("B", None, ci=ci))
            summary += E._rows_for(ds, f"recall_{cname}", pr, seeds, R, extra=model_std(None, ci))
    boot_info = {"unit": "actor", "n_clusters": K, "clusters": sorted(levels, key=str), "resamples": R, "seed": bseed,
                 "level": level, "method": "numpy.random.default_rng(seed).integers(0, K, (resamples, K)) 한 번 "
                                           "(src.eval_stats.bootstrap_indices). 모든 모델과 두 표본에 같은 추출",
                 "ci": "percentile, numpy.percentile linear"}
    return summary, model_rows, brief, boot_info


# ---------- 실행 ----------
def run(cfg_path, group_dir, device_name, sources=None, smoke=False):
    """관문, 대조, 예측, 지표. 산출물 dict (쓰지 않는다). smoke면 첫 실행만 예측하고 시간만 돌려준다."""
    cfg, cfg_bytes, cfg_sha = E._config(cfg_path)
    group_dir = Path(group_dir)
    try:
        device = T.resolve_device(device_name)
    except T.RunError as e:
        raise E.EvalError(str(e)) from e
    expected = E.expected_runs(cfg)
    names = [T.run_name(f, s, m) for f, s, m in expected]
    gate = E.check_runs_complete(cfg, cfg_bytes, group_dir)
    best_sha = {}
    for n in names:
        p = group_dir / n / T.CKPT_DIR / T.BEST
        if p.is_file():
            best_sha[n] = sha256_file(p)
    ev_problems, evaluated = SP.check_evaluated(cfg, cfg_sha, group_dir, best_sha)
    problems = gate["problems"] + ev_problems
    if problems:
        raise E.NotReady(f"관문: {len(expected)}개 실행이 모두 complete이고 test 평가가 끝나야 한다. 어긋난 항목 "
                         f"{len(problems)}건. 아무것도 계산하지 않았다:\n  " + "\n  ".join(problems))
    train_commits = gate["environment"].get("code_commit") or []
    set_cpu_threads(cfg["runtime"]["torch_threads"])
    det = T.set_determinism(cfg)
    data = RavdessData(cfg, sources)
    if input_kind(cfg) == "waveform":  # E3-W: 파형 입력의 추론 함수와 파형 캐시를 만든 함수로 대조한다
        import build_wave_cache as BW
        code = code_state(group_dir.parent, train_commits, data.rcache.meta, WAVE_INFERENCE_CODE, BW.FEATURE_CODE)
    elif input_kind(cfg) == "ast_fbank":  # E3-T: AST 입력과 모델 함수, AST 캐시를 만든 함수도 대조한다
        from src.input_ast import FEATURE_CODE as AST_FEATURE_CODE, INFERENCE_CODE as AST_INFERENCE_CODE
        code = code_state(group_dir.parent, train_commits, data.rcache.meta, {**INFERENCE_CODE, **AST_INFERENCE_CODE},
                          AST_FEATURE_CODE)
    else:
        code = code_state(group_dir.parent, train_commits, data.rcache.meta)
    changed = (code["changed_inference_code"] or []) + [f"캐시 {x}" for x in code["changed_feature_code"] or []]
    if changed:
        raise E.EvalError(f"학습 커밋 {train_commits[0]}와 소스가 다른 함수가 있다: {changed[:10]}. 학습과 같은 모델, 입력, "
                          "추론, 지표 코드에서만 돈다")
    if code["changed_inference_code"] is None:
        print("주의: 지금 코드와 캐시의 전처리 함수가 학습 커밋과 같은지 git으로 확인하지 못했다 (기록만 한다)",
              file=sys.stderr, flush=True)

    problems = []
    for (f, s, m), name in zip(expected, names):  # 1단계: 대조만 한다
        d = group_dir / name
        try:
            meta = json.loads((d / T.RUN_META).read_text(encoding="utf-8"))
            best = T.load_checkpoint(d / T.CKPT_DIR / T.BEST)
        except Exception as e:  # noqa: BLE001  읽지 못한 이유를 모두 모아 알린다
            problems.append(f"{name}: run_meta.json이나 best.pt를 읽을 수 없다 ({type(e).__name__}: {e})")
            continue
        problems += E.verify_run(cfg, cfg_sha, data, d, f, s, m, best, meta)
        del best
    if problems:
        raise E.EvalError(f"대조에서 {len(problems)}건이 어긋났다. 아무것도 계산하지 않았다:\n  " + "\n  ".join(problems))

    bs, nw = cfg["runtime"]["eval_batch_size"], cfg["runtime"]["num_workers"]
    rl = data.rlist
    logits_by, seconds = {}, []
    for (f, s, m), name in zip(expected, names):  # 2단계: 예측
        p = group_dir / name / T.CKPT_DIR / T.BEST
        if sha256_file(p) != best_sha[name]:
            raise E.EvalError(f"{name}: 대조 뒤 best.pt가 바뀌었다")
        try:
            best = T.load_checkpoint(p)
            net = E._load_model(cfg, m, s, best["model_state"], device)
        except Exception as e:  # noqa: BLE001
            raise E.EvalError(f"{name}: best.pt를 모델에 싣지 못했다 ({type(e).__name__}: {e})") from e
        del best
        try:
            ds = E.list_eval_dataset(cfg, rl, data.rcache, data.stats[f], f)
        except E.INPUT_ERRORS as e:
            raise E.EvalError(f"{name}: RAVDESS Dataset을 만들 수 없다 ({type(e).__name__}: {e})") from e
        t0 = time.perf_counter()
        logits, ids = E.infer(net, ds, device, bs, nw)
        seconds.append(time.perf_counter() - t0)
        del net
        if ids != list(rl.clip_ids):
            raise E.EvalError(f"{name}: 예측 순서가 평가 목록과 다르다")
        if not np.isfinite(logits).all():
            raise E.EvalError(f"{name}: logits에 NaN이나 Inf가 있다")
        logits_by[(f, s, m)] = logits
        print(f"[{name}] RAVDESS {len(ids)}개 예측 ({seconds[-1]:.1f}초)", flush=True)
        if smoke:
            return {"smoke": True, "run": name, "n_clips": len(ids), "seconds": seconds[-1],
                    "estimated_seconds_all_runs": seconds[-1] * len(expected), "n_runs": len(expected)}

    preds = {k: v.argmax(1) for k, v in logits_by.items()}
    summary, model_rows, brief, boot_info = compute_metrics(cfg, rl, preds)
    cls = list(cfg["labels"]["class_names"])
    pred_rows = []
    for (f, s, m) in sorted(logits_by, key=lambda k: (k[1], k[2], k[0])):  # src.evaluate predict와 같은 (seed, model, fold) 순
        pr, pd_ = E.softmax64(logits_by[(f, s, m)]), preds[(f, s, m)]
        for i, c in enumerate(rl.clip_ids):
            pred_rows.append([c, rl.label[i], f, s, m, int(pd_[i]), *pr[i].tolist()])
    strong = np.array(rl.strong, dtype=bool)
    yl = np.array(rl.label)
    return {
        "format": RAVDESS_FORMAT,
        "note": "scripts/eval_ravdess.py가 쓴다. RAVDESS zero-shot 평가(docs/design.md 13.2절 E2)이며 탐색 결과다. 판정과 선택에 "
                "쓰지 않는다. 숫자만 낸다. 같은 입력, 코드, 장치면 바이트 단위로 같다",
        "run_group": group_dir.name,
        "definition": {
            "data": "RAVDESS 음성 단독 발화, 의도 감정을 정답으로 6감정에 대응 (calm, surprised 제외)",
            "label_map": dict(BL.LABEL_MAP), "class_names": cls,
            "subsets": {"ravdess": "평가 목록 전체", "ravdess_strong": "intensity 02이거나 neutral"},
            "preprocessing": "scripts/build_ravdess_cache.py (16 kHz resample_poly, int16 반올림, 앞에서부터 4.5초, "
                             "CREMA-D, MELD와 같은 log-mel). 정규화는 모델이 학습한 fold의 train 통계"
            if data.stats_file_sha256 is not None else
            "scripts/build_wave_cache.py --dataset ravdess (16 kHz resample_poly, int16 반올림, 앞에서부터 4.5초 파형). "
            "정규화 없음 (E3-W, design.md 14.3절)",
            "inference": "src.evaluate.infer, float32 logits argmax, softmax float64",
            "metrics": "src/evaluate.py compute_metrics의 MELD 집계와 같다. seed 값 = fold 모델 값의 평균, mean = seed 평균, "
                       "B_minus_A = 같은 fold와 seed의 B - A",
            "bootstrap": boot_info,
        },
        "inputs": {"config": {"name": Path(cfg_path).name, "sha256": cfg_sha},
                   "manifest_sha256": data.manifest.sha256,
                   "fold_file_sha256": {str(k): v.sha256 for k, v in sorted(data.folds.items())},
                   "norm_stats_file_sha256": data.stats_file_sha256,
                   "cache_data_sha256": data.cache.data_sha256,
                   "feature_config_sha256": data.cache.feature_config_sha256,
                   "ravdess_list_sha256": rl.sha256, "ravdess_meta_sha256": sha256_file(data.rmeta_path),
                   "ravdess_cache": {"data_sha256": data.rcache.data_sha256,
                                     "index_sha256": data.rcache.meta["index_sha256"],
                                     "meta_sha256": data.rcache_meta_sha256},
                   "predictions_meta_sha256": evaluated["file_sha256"],
                   "best_pt_sha256": {n: best_sha[n] for n in names}},
        "gate": {"rule": "src.evaluate.check_runs_complete 통과, predictions_meta.json의 best.pt sha256이 지금 파일과 같다. "
                         "last.pt는 보지 않는다",
                 "pair_states": gate["states"], "evaluation": evaluated,
                 "training_device_name": gate["environment"].get("device_name")},
        "code": code,
        "packages": T.package_info(),
        "inference": {"device": T.device_info(device), "dtype": "float32", "autocast": False,
                      "model_input": "x, n_real (Speaker ID 없음)",
                      "normalization": "그 fold의 train 통계" if data.stats_file_sha256 is not None else "없음 (파형 입력)",
                      "batch_size": bs, "num_workers": nw, "determinism": det},
        "counts": {"clips": len(rl), "strong": int(strong.sum()), "actors": boot_info["n_clusters"],
                   "by_class": {c: int((yl == i).sum()) for i, c in enumerate(cls)},
                   "strong_by_class": {c: int(((yl == i) & strong).sum()) for i, c in enumerate(cls)},
                   "n_truncated": data.n_truncated, "n_truncated_strong": int(sum(
                       1 for r, st in zip(data.rcache.rows, rl.strong) if r.truncated and st)),
                   "models": len(expected)},
        "results": brief,
        "_tables": {"predictions": pred_rows, "by_model": model_rows, "summary": summary},
    }


# ---------- 출력 ----------
def output_paths(out):
    out = Path(out)
    return {"json": out, "predictions": out.with_name(out.stem + PRED_SUFFIX),
            "by_model": out.with_name(out.stem + MODEL_SUFFIX), "summary": out.with_name(out.stem + SUMMARY_SUFFIX)}


def table_files(cfg, result, out):
    """[(이름, 바이트)] CSV 세 개와 JSON (JSON이 마지막). result의 _tables를 꺼내고 CSV sha256을 JSON에 넣는다."""
    tables = result.pop("_tables")
    cls = list(cfg["labels"]["class_names"])
    prob = [f"prob_{c}" for c in cls]
    paths = output_paths(out)
    specs = [("predictions", ["clip_id", "label_id", "fold", "seed", "model", "pred_label_id", *prob]),
             ("by_model", [*MODEL_COLUMNS_HEAD, *POOLED_METRICS, *(f"recall_{c}" for c in cls)]),
             ("summary", list(E.SUMMARY_COLUMNS))]
    files, rec = [], {}
    for key, cols in specs:
        b = E._csv_bytes(cols, tables[key])
        files.append((paths[key].name, b))
        rec[key] = {"name": paths[key].name, "sha256": sha256_bytes(b), "rows": len(tables[key]), "columns": cols}
    result["outputs"] = rec
    files.append((paths["json"].name, json_bytes(result)))
    return files


def format_table(result):
    lines = [f"RAVDESS zero-shot ({result['run_group']}, 배우 {result['counts']['actors']}명 bootstrap. 탐색, 판정과 선택에 "
             "쓰지 않는다)"]
    for ds, d in result["results"].items():
        lines.append(f"  [{ds}]  {'metric':>9}  {'A':>8}  {'B':>8}  {'B-A':>9}  95% CI")
        for metric, v in d.items():
            ba = v["B_minus_A"]
            lines.append(f"  {'':>{len(ds) + 2}}  {metric:>9}  {v['A']['mean']:>8.4f}  {v['B']['mean']:>8.4f}  "
                         f"{ba['mean']:>+9.4f}  [{ba['ci_low']:+.4f}, {ba['ci_high']:+.4f}]")
    return "\n".join(lines)


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/eval_ravdess.py",
                                 description="RAVDESS zero-shot 평가 (docs/design.md 13.2절 E2). test 평가 뒤에만 돈다")
    ap.add_argument("--runs-dir", type=Path, required=True, help="실행 기록 위치 (<runs dir>/<run group>/)")
    ap.add_argument("--run-group", required=True, help="실행 묶음 이름 (final_p1, final_p2)")
    ap.add_argument("--config", type=Path, required=True, help="그 run group의 학습 설정 (실행 폴더의 config.yaml 사본과 같아야 한다)")
    ap.add_argument("--device", default="cpu", help="cpu 또는 cuda:N")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"결과 JSON. 같은 폴더에 <이름>{PRED_SUFFIX}, <이름>{MODEL_SUFFIX}, <이름>{SUMMARY_SUFFIX}도 쓴다. "
                         "주지 않으면 아무것도 쓰지 않는다. 있으면 덮어쓰지 않는다")
    ap.add_argument("--smoke", action="store_true", help="첫 실행 하나만 예측해 시간을 잰다. 점수를 내지 않고 쓰지 않는다")
    return ap


def main(argv=None, *, sources=None):
    """종료 코드. sources(RavdessSources)는 테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    try:
        if args.smoke and args.out is not None:
            raise E.EvalError("--smoke는 --out과 함께 쓸 수 없다 (smoke는 아무것도 쓰지 않는다)")
        if args.out is not None:
            present = [str(p) for p in output_paths(args.out).values() if p.exists()]
            if present:
                raise E.EvalError(f"{present}가 이미 있다. 덮어쓰지 않는다")
        cfg, _, _ = E._config(args.config)
        result = run(args.config, Path(args.runs_dir).resolve() / args.run_group, args.device, sources, args.smoke)
        if args.smoke:
            print(f"smoke: {result['run']} 하나를 {result['n_clips']}개 clip에 {result['seconds']:.1f}초. 실행 "
                  f"{result['n_runs']}개 예상 {result['estimated_seconds_all_runs'] / 60:.1f}분 (모델 대조 시간 제외). "
                  "점수는 계산하지 않았고 아무것도 쓰지 않았다", flush=True)
            return EXIT_OK
        files = table_files(cfg, result, args.out) if args.out is not None else None
        if files is None:
            result.pop("_tables")
        else:
            E.write_all_new(args.out.parent, files)
    except E.NotReady as e:
        print(f"시작하지 않음: {e}", file=sys.stderr)
        return EXIT_NOT_READY
    except (E.EvalError, LeakageError, OSError, *E.INPUT_ERRORS) as e:
        print(f"멈춤: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(format_table(result), flush=True)
    if args.out is not None:
        print(f"썼다: {', '.join(str(p) for p in output_paths(args.out).values())}", flush=True)
    return EXIT_OK


__all__ = ["INFERENCE_CODE", "RavdessData", "RavdessSources", "code_state", "compute_metrics", "main", "output_paths",
           "run", "table_files"]

if __name__ == "__main__":
    sys.exit(main())
