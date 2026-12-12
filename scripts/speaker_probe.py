"""화자 ID probe 진단 (docs/design.md 7절). 판정과 선택에 쓰지 않는다. test 평가가 끝난 뒤에만 돈다.

목적: SAC가 특징의 화자 정보를 줄였는지 해석하기 위한 진단 숫자를 낸다. 이 숫자로 체크포인트, 설정, 실행을 고르지 않고
  주 판정(design.md 8절)을 바꾸지 않는다. 숫자 밖의 주장은 하지 않는다.

정의 (고정. 결과를 보고 바꾸지 않는다. probe 값은 학습 설정 파일에 넣으면 설정 sha256이 학습 기록과 달라지므로 이 파일에
고정하고 산출물에 기록한다)
  특징: 실행(fold F, seed S, 모델 A 또는 B)마다 그 실행의 checkpoints/best.pt를 실행 폴더의 config.yaml 사본(--config와 같아야
    한다)으로 학습과 같은 구조(src.models.build_model, 사전학습 가중치 없이 만든 뒤 best.pt 가중치를 strict로 싣는다, float32)로
    만들고 eval 모드에서 fold F의 val clip 전부의 h [512] (forward_features(x, n_real), 마스킹 풀링)를 낸다. 입력은 val 평가와
    같다: fold F train 통계로 정규화, 오른쪽 0 채움, 증강 없음, autocast 끔, 순서대로 읽기. Speaker ID는 모델에 넣지 않는다.
  나누기: manifest의 sentence_code(CREMA-D 문장 12개)를 알파벳 순으로 정렬해 짝수 위치(0, 2, ..., 10)를 half1, 홀수
    위치(1, 3, ..., 11)를 half2로 둔다. val clip을 문장 코드로 두 반에 나눈다 (같은 문장이 두 반에 함께 들지 않는다).
  probe: sklearn Pipeline(StandardScaler, LogisticRegression(C=1.0, max_iter=2000, random_state=0)). 다중 클래스는 기본값
    (lbfgs, multinomial). 정답은 speaker_id. half1로 학습해 half2 정확도, half2로 학습해 half1 정확도를 내고 둘의 평균을
    probe 정확도로 쓴다. chance = 1 / (그 fold의 val 화자 수). lbfgs 반복 수가 max_iter에 닿으면 converged false로 남긴다.
  요약: (seed, 모델)마다 fold 평균, seed별 B - A, 그 seed 평균. (fold, seed)마다 짝지은 B - A와 그 평균, 최솟값, 최댓값.
    bootstrap은 하지 않는다.
  방향: B - A가 0보다 작으면 B의 val 특징에서 이 선형 probe가 화자를 덜 맞혔다 (이 probe로 읽히는 화자 정보가 B에서 적다).

관문 (하나라도 어긋나면 모델과 데이터를 열기 전에 멈춘다. 종료 코드 1)
  - src.evaluate.check_runs_complete (test 평가와 같은 관문): 설정의 fold x seed x (A, B) 실행(30개)이 모두 있고
    scripts/run_final_cv.py 판정이 complete다 (끝까지 학습, 실패 기록 없음, config.yaml 사본과 식별 정보의 설정 sha256이
    --config와 같음, 지금 best.pt에 대한 verify pass, A와 B 대조 통과). 실행 기록의 커밋, 패키지, 장치가 하나다.
  - test 평가가 끝났다: <run group>/<evaluation.dir>/predictions_meta.json이 있고, 형식과 설정 sha256이 맞고, 실행 30개의
    best.pt sha256이 지금 파일과 같다 (test 예측에 쓴 체크포인트를 그대로 본다). 예측 파일과 지표 파일은 읽지 않는다.
대조 (어긋나면 멈춘다. 종료 코드 2)
  - 지금 코드의 src/와 configs/가 학습 커밋과 같다 (git diff --name-only <학습 커밋> -- src configs, 작업 트리 기준). git으로
    확인하지 못하면 멈추지 않고 경고와 함께 null로 남긴다.
  - 실행마다 src.evaluate.verify_run (설정, 전처리 해시, manifest, fold, train과 val clip 목록, 캐시, fold train 통계,
    val Macro-F1 best epoch 규칙). best.pt를 읽지 못하거나 strict로 싣지 못하면 멈춘다.
누수 방지
  - val 역할 Dataset만 만든다. test 역할 Dataset, MELD 목록과 캐시, soft label, batch plan을 열지 않는다.
  - 특징을 낸 clip의 화자가 모두 그 fold의 val 화자인지 확인한다 (train이나 test 화자면 LeakageError).

산출물: --out을 줄 때만 쓴다. <out>(JSON)과 같은 폴더의 <out 이름>_runs.csv(실행별 행). 둘 가운데 하나라도 이미 있으면
  계산하지 않고 멈춘다 (덮어쓰지 않는다). CSV를 먼저, JSON을 마지막에 쓴다. 시각과 절대 경로를 넣지 않아 같은 입력, 코드,
  장치면 바이트 단위로 같다. --out이 없으면 표만 출력하고 아무것도 쓰지 않는다.
종료 코드: 0 정상, 1 관문을 통과하지 못해 시작하지 않음, 2 대조 실패, 기존 산출물, 인자나 입력 오류 (아무것도 쓰지 않았다).

사용법 (저장소 루트에서. 인스턴스 명령은 docs/runbook.md)
  LOGMEL_CACHE_DIR=<캐시> OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run python scripts/speaker_probe.py \\
      --runs-dir <runs dir> --run-group final_p1 --config configs/v2_p1.yaml --device cuda:0 --out <저장소 밖>/probe_p1.json
"""
import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import src.evaluate as E  # noqa: E402
import src.train as T  # noqa: E402
from src.audio_features import LeakageError, LogMelCache, load_norm_stats  # noqa: E402
from src.config import cache_dir, json_bytes, repo_path, set_cpu_threads, sha256_bytes, sha256_file  # noqa: E402
from src.dataset import CremaLogMelDataset, load_folds, load_manifest  # noqa: E402

PROBE_FORMAT = "tone_emotion_speaker_probe_v1"
PROBE_C = 1.0
PROBE_MAX_ITER = 2000
PROBE_RANDOM_STATE = 0
CODE_PATHS = ("src", "configs")  # 학습 커밋과 같아야 하는 경로 (모델, 입력, 설정)
RUNS_CSV_SUFFIX = "_runs.csv"
RUN_COLUMNS = ("run", "fold", "seed", "model", "best_epoch", "n_val_clips", "n_val_speakers", "chance",
               "n_half1", "n_half2", "n_speakers_half1", "n_speakers_half2", "acc_train_half1_eval_half2",
               "acc_train_half2_eval_half1", "probe_accuracy", "n_iter_half1", "n_iter_half2", "converged",
               "features_sha256")
DIRECTION = ("B_minus_A가 0보다 작으면 B의 val 특징에서 이 선형 probe가 화자를 덜 맞혔다 (이 probe로 읽히는 화자 정보가 "
             "B에서 적다). 0보다 크면 그 반대다. 진단 숫자이며 판정과 선택에 쓰지 않는다")
EXIT_OK, EXIT_NOT_READY, EXIT_REFUSED = E.EXIT_OK, E.EXIT_NOT_READY, E.EXIT_REFUSED


@dataclass(frozen=True)
class ProbeSources:
    """입력 위치를 바꾼다. 테스트 전용이고 명령행에는 없다. None이면 설정의 고정 경로와 meta 대조를 쓴다."""
    manifest_path: Path = None
    folds_dir: Path = None
    cache_dir: Path = None
    stats_path: Path = None
    verify_meta: bool = True


# ---------- 정의 ----------
def split_codes(codes):
    """문장 코드를 알파벳 순으로 정렬해 (짝수 위치 half1, 홀수 위치 half2)."""
    s = sorted(set(codes))
    return tuple(s[0::2]), tuple(s[1::2])


def fit_probe(x_train, y_train, x_eval, y_eval):
    """StandardScaler + LogisticRegression을 학습 반에서 맞추고 평가 반의 정확도. (정확도, lbfgs 반복 수)."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=PROBE_C, max_iter=PROBE_MAX_ITER,
                                                             random_state=PROBE_RANDOM_STATE))
    clf.fit(x_train, y_train)
    return float(np.mean(clf.predict(x_eval) == y_eval)), int(np.max(clf[-1].n_iter_))


def probe_run(h, speakers, codes, half1, half2):
    """h [N, D], speakers [N], codes [N]. 두 방향 정확도와 그 평균 (probe 정확도)."""
    h = np.asarray(h, dtype=np.float64)
    speakers, codes = np.asarray(speakers), np.asarray(codes)
    m1, m2 = np.isin(codes, half1), np.isin(codes, half2)
    if (m1 & m2).any() or not (m1 | m2).all():
        raise E.EvalError("두 반 가운데 정확히 하나에 들지 않는 문장 코드가 있다")
    n_spk = {}
    for name, m in (("half1", m1), ("half2", m2)):
        n_spk[name] = len(set(speakers[m].tolist()))
        if n_spk[name] < 2:
            raise E.EvalError(f"{name}의 화자가 {n_spk[name]}명이라 probe를 학습할 수 없다")
    a12, it1 = fit_probe(h[m1], speakers[m1], h[m2], speakers[m2])
    a21, it2 = fit_probe(h[m2], speakers[m2], h[m1], speakers[m1])
    return {"n_half1": int(m1.sum()), "n_half2": int(m2.sum()), "n_speakers_half1": n_spk["half1"],
            "n_speakers_half2": n_spk["half2"], "acc_train_half1_eval_half2": a12, "acc_train_half2_eval_half1": a21,
            "probe_accuracy": (a12 + a21) / 2, "n_iter_half1": it1, "n_iter_half2": it2,
            "converged": it1 < PROBE_MAX_ITER and it2 < PROBE_MAX_ITER}


def summarize(rows, seeds, n_folds):
    """실행별 행에서 (seed, 모델)별 fold 평균, seed별 B - A와 seed 평균, (fold, seed) 짝 차이의 평균, 최솟값, 최댓값."""
    acc = {(r["fold"], r["seed"], r["model"]): r["probe_accuracy"] for r in rows}
    folds = list(range(n_folds))
    want = {(f, s, m) for f in folds for s in seeds for m in E.MODELS}
    if set(acc) != want or len(rows) != len(want):
        raise E.EvalError(f"실행별 행이 fold x seed x 모델 {len(want)}개와 다르다")
    by_seed = {}
    for s in seeds:
        a = float(np.mean([acc[(f, s, "A")] for f in folds]))
        b = float(np.mean([acc[(f, s, "B")] for f in folds]))
        by_seed[str(s)] = {"A": a, "B": b, "B_minus_A": b - a}
    seed_mean = {k: float(np.mean([by_seed[str(s)][k] for s in seeds])) for k in ("A", "B", "B_minus_A")}
    paired = {f"fold{f}_seed{s}": acc[(f, s, "B")] - acc[(f, s, "A")] for s in seeds for f in folds}
    v = list(paired.values())
    chance = {f"fold{r['fold']}": r["chance"] for r in rows}
    return {"by_seed": by_seed, "seed_mean": seed_mean,
            "paired_fold_seed": {"B_minus_A": paired, "n": len(v), "mean": float(np.mean(v)), "min": min(v),
                                 "max": max(v)},
            "chance_by_fold": {k: chance[k] for k in sorted(chance)},
            "chance_mean": float(np.mean([chance[f"fold{f}"] for f in folds])),
            "n_not_converged": sum(1 for r in rows if not r["converged"])}


# ---------- 입력 ----------
def read_sentence_codes(manifest):
    """{clip_id: sentence_code}. manifest 파일이 load_manifest 때와 같고 clip 순서가 같아야 한다."""
    if sha256_file(manifest.path) != manifest.sha256:
        raise E.EvalError(f"{manifest.path}: 읽는 사이에 manifest가 바뀌었다")
    df = pd.read_csv(manifest.path, usecols=["clip_id", "sentence_code"], dtype=str, keep_default_na=False)
    if tuple(df.clip_id) != manifest.clip_ids or any(not c for c in df.sentence_code):
        raise E.EvalError(f"{manifest.path}: sentence_code 열이 비었거나 clip 순서가 다르다")
    return dict(zip(df.clip_id, df.sentence_code))


class ProbeData:
    """manifest, fold 전체, 캐시(데이터 sha256 확인), fold별 train 통계, 문장 코드. MELD와 soft label은 열지 않는다.
    src.evaluate.verify_run이 읽는 이름(manifest, folds, cache, stats)을 그대로 쓴다."""

    def __init__(self, cfg, sources=None):
        src = sources or ProbeSources()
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
        self.sentence = read_sentence_codes(self.manifest)


def check_evaluated(cfg, cfg_sha, group_dir, best_sha):
    """test 평가(predict)가 끝났는지. (어긋난 항목 목록, 기록할 dict 또는 None). predictions_meta.json만 읽는다."""
    rel = f"{cfg['evaluation']['dir']}/{E.PRED_META}"
    p = Path(group_dir) / rel
    if not p.is_file():
        return [f"{rel}가 없다. 이 진단은 test 평가(src.evaluate predict)가 끝난 뒤에만 돈다"], None
    try:
        pm = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as e:
        return [f"{rel}를 읽을 수 없다 ({e})"], None
    problems = []
    if pm.get("format") != E.EVAL_FORMAT:
        problems.append(f"{rel}의 형식 {pm.get('format')!r}가 {E.EVAL_FORMAT}가 아니다")
    if (pm.get("config") or {}).get("sha256") != cfg_sha:
        problems.append(f"{rel}의 설정 sha256이 --config 파일과 다르다")
    rec = {r.get("name"): r.get("best_sha256") for r in pm.get("runs") or []}
    if set(rec) != set(best_sha):
        problems.append(f"{rel}의 실행 목록이 지금 best.pt가 있는 실행 목록과 다르다")
    bad = sorted(n for n in best_sha if n in rec and rec[n] != best_sha[n])
    if bad:
        problems.append(f"best.pt가 test 예측 때와 다르다 ({len(bad)}개): {bad[:5]}")
    return problems, {"file_sha256": sha256_file(p), "run_group": pm.get("run_group"),
                      "prediction_code_commit": (pm.get("eval_environment") or {}).get("commit")}


def code_state(runs_dir, train_commits):
    """지금 코드의 커밋과 dirty (src.train.resolve_commit 규칙), 학습 커밋 뒤 src/와 configs/의 변경 (None이면 확인 못 함)."""
    code = T.resolve_commit(torch.device("cpu"), True, runs_dir)
    changed = None
    if len(train_commits) == 1 and train_commits[0] not in (None, "unknown"):
        out = T._git("diff", "--name-only", train_commits[0], "--", *CODE_PATHS)
        changed = None if out is None else [ln for ln in out.splitlines() if ln.strip()]
    return {"commit": code.get("commit"), "source": code.get("source"), "dirty": code.get("dirty"),
            "n_status_lines": code.get("n_status_lines"), "training_code_commit": list(train_commits),
            "changed_since_training": changed,
            "changed_rule": "git diff --name-only <학습 커밋> -- " + " ".join(CODE_PATHS)
                            + " (작업 트리 기준). 비어 있어야 돈다. null이면 git으로 확인하지 못했다"}


# ---------- 특징 ----------
def extract_features(model, dataset, device, batch_size, num_workers=0):
    """dataset 전체를 순서대로 h로 바꾼다. (float32 numpy [N, D], clip_id 목록). 모델에는 x와 n_real만 넣는다."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers,
                        pin_memory=device.type == "cuda")
    model.eval()
    feats, ids = [], []
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
        for batch in loader:
            x = batch["x"].to(device=device, dtype=torch.float32, non_blocking=True)
            n_real = batch["n_real"].to(device=device, non_blocking=True)
            h = model.forward_features(x, n_real)
            if h.dtype != torch.float32 or h.dim() != 2 or h.shape[0] != x.shape[0]:
                raise E.EvalError(f"특징 {tuple(h.shape)} {h.dtype} (float32 [B, D]여야 한다)")
            feats.append(h.cpu())
            ids.extend(batch["clip_id"])
    return torch.cat(feats).numpy(), ids


def check_val_rows(clip_ids, fold, manifest):
    """특징을 낸 clip의 화자가 모두 fold의 val 화자이고 train, test 화자가 아닌지. 어기면 LeakageError."""
    bad = []
    for c in clip_ids:
        spk = manifest.speaker_of(c)
        if spk not in fold.val or spk in fold.train or spk in fold.test:
            bad.append((c, spk, fold.role_of(spk)))
    if bad:
        raise LeakageError(f"fold {fold.fold_id}: val 화자가 아닌 clip {len(bad)}개의 특징을 냈다 (예: {bad[:3]})")


# ---------- 실행 ----------
def run(cfg_path, group_dir, device_name, sources=None):
    """관문, 대조, 특징, probe, 요약. 산출물 dict (쓰지 않는다)."""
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
    ev_problems, evaluated = check_evaluated(cfg, cfg_sha, group_dir, best_sha)
    problems = gate["problems"] + ev_problems
    if problems:
        raise E.NotReady(f"관문: {len(expected)}개 실행이 모두 complete이고 test 평가가 끝나야 한다. 어긋난 항목 "
                         f"{len(problems)}건. 아무것도 계산하지 않았다:\n  " + "\n  ".join(problems))
    train_commits = gate["environment"].get("code_commit") or []
    code = code_state(group_dir.parent, train_commits)
    if code["changed_since_training"]:
        raise E.EvalError(f"지금 코드의 {'/, '.join(CODE_PATHS)}/가 학습 커밋 {train_commits[0]}와 다르다: "
                          f"{code['changed_since_training'][:10]}. 학습과 같은 모델과 입력 코드에서만 돈다")
    if code["changed_since_training"] is None:
        print("주의: 지금 코드의 src/와 configs/가 학습 커밋과 같은지 git으로 확인하지 못했다 (기록만 한다)",
              file=sys.stderr, flush=True)
    set_cpu_threads(cfg["runtime"]["torch_threads"])
    det = T.set_determinism(cfg)
    data = ProbeData(cfg, sources)
    codes_sorted = sorted(set(data.sentence.values()))
    half1, half2 = split_codes(codes_sorted)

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
    rows = []
    for (f, s, m), name in zip(expected, names):  # 2단계: 특징과 probe
        p = group_dir / name / T.CKPT_DIR / T.BEST
        if sha256_file(p) != best_sha[name]:
            raise E.EvalError(f"{name}: 대조 뒤 best.pt가 바뀌었다")
        try:
            best = T.load_checkpoint(p)
            net = E._load_model(cfg, m, s, best["model_state"], device)
        except Exception as e:  # noqa: BLE001
            raise E.EvalError(f"{name}: best.pt를 모델에 싣지 못했다 ({type(e).__name__}: {e})") from e
        best_epoch = best["epoch"]
        del best
        fold = data.folds[f]
        try:
            ds = CremaLogMelDataset(cfg, fold, "val", data.manifest, data.cache, data.stats[f])
        except E.INPUT_ERRORS as e:
            raise E.EvalError(f"{name}: val Dataset을 만들 수 없다 ({type(e).__name__}: {e})") from e
        h, ids = extract_features(net, ds, device, bs, nw)
        del net
        if ids != list(ds.clip_ids):
            raise E.EvalError(f"{name}: 특징 순서가 val Dataset과 다르다")
        check_val_rows(ids, fold, data.manifest)
        res = probe_run(h, [data.manifest.speaker_of(c) for c in ids], [data.sentence[c] for c in ids], half1, half2)
        n_spk = len(fold.val)
        rows.append({"run": name, "fold": f, "seed": s, "model": m, "best_epoch": best_epoch, "n_val_clips": len(ids),
                     "n_val_speakers": n_spk, "chance": 1.0 / n_spk, **res,
                     "features_sha256": sha256_bytes(np.ascontiguousarray(h, dtype=np.float32).tobytes())})
        print(f"[{name}] val clip {len(ids)}개, 화자 {n_spk}명, probe 정확도 {res['probe_accuracy']:.4f} "
              f"(half1->half2 {res['acc_train_half1_eval_half2']:.4f}, half2->half1 "
              f"{res['acc_train_half2_eval_half1']:.4f}, chance {1.0 / n_spk:.4f})", flush=True)

    seeds = list(cfg["training"]["seeds"])
    return {
        "format": PROBE_FORMAT,
        "note": "scripts/speaker_probe.py가 쓴다. 화자 ID probe 진단(docs/design.md 7절)이다. 판정과 선택에 쓰지 않고 test "
                "평가가 끝난 뒤에만 돈다. 숫자만 낸다. 같은 입력, 코드, 장치면 바이트 단위로 같다",
        "run_group": group_dir.name,
        "definition": {
            "features": "실행마다 best.pt를 학습과 같은 구조로 만들어(사전학습 가중치 없이, strict, float32) eval 모드에서 그 "
                        "fold의 val clip 전부의 h = forward_features(x, n_real) (마스킹 풀링). 입력은 val 평가와 같다: fold "
                        "train 통계로 정규화, 오른쪽 0 채움, 증강 없음, autocast 끔",
            "split": {"rule": "manifest의 sentence_code를 알파벳 순으로 정렬해 짝수 위치(0부터)를 half1, 홀수 위치를 half2로 "
                              "두고 val clip을 문장 코드로 나눈다",
                      "sentence_codes_sorted": codes_sorted, "half1": list(half1), "half2": list(half2)},
            "probe": {"pipeline": "StandardScaler -> LogisticRegression", "C": PROBE_C, "max_iter": PROBE_MAX_ITER,
                      "random_state": PROBE_RANDOM_STATE, "solver": "lbfgs (기본)", "multiclass": "multinomial (기본)",
                      "target": "speaker_id", "input_dtype": "float64 (h를 바꾼다)"},
            "metric": "half1로 학습한 half2 정확도와 half2로 학습한 half1 정확도의 평균",
            "chance": "1 / (그 fold의 val 화자 수)",
            "aggregate": "(seed, 모델)마다 fold 평균, seed별 B - A, seed 평균. (fold, seed)마다 짝지은 B - A의 평균, 최솟값, "
                         "최댓값. bootstrap 없음",
            "direction": DIRECTION,
        },
        "inputs": {"config": {"name": Path(cfg_path).name, "sha256": cfg_sha},
                   "manifest_sha256": data.manifest.sha256,
                   "fold_file_sha256": {str(k): v.sha256 for k, v in sorted(data.folds.items())},
                   "norm_stats_file_sha256": data.stats_file_sha256,
                   "cache_data_sha256": data.cache.data_sha256,
                   "feature_config_sha256": data.cache.feature_config_sha256,
                   "predictions_meta_sha256": evaluated["file_sha256"],
                   "best_pt_sha256": {n: best_sha[n] for n in names}},
        "gate": {"rule": "src.evaluate.check_runs_complete 통과, predictions_meta.json의 best.pt sha256이 지금 파일과 같다",
                 "pair_states": gate["states"], "evaluation": evaluated,
                 "training_device_name": gate["environment"].get("device_name")},
        "code": code,
        "packages": {**T.package_info(), "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
        "inference": {"device": T.device_info(device), "dtype": "float32", "autocast": False,
                      "model_input": "x, n_real (Speaker ID 없음)", "normalization": "그 fold의 train 통계",
                      "batch_size": bs, "num_workers": nw, "determinism": det},
        "runs": rows,
        "summary": summarize(rows, seeds, cfg["data"]["n_folds"]),
    }


# ---------- 출력 ----------
def runs_csv_path(out):
    out = Path(out)
    return out.with_name(out.stem + RUNS_CSV_SUFFIX)


def format_table(result):
    """사람이 읽는 표 (stdout용)."""
    sm = result["summary"]
    lines = [f"화자 ID probe ({result['run_group']}. val 화자, 문장 코드 반씩 양방향 평균. 판정과 선택에 쓰지 않는다)",
             f"  {'seed':>6}  {'A':>10}  {'B':>10}  {'B-A':>11}"]
    for s, v in sm["by_seed"].items():
        lines.append(f"  {s:>6}  {v['A']:>10.6f}  {v['B']:>10.6f}  {v['B_minus_A']:>+11.6f}")
    m = sm["seed_mean"]
    lines.append(f"  {'mean':>6}  {m['A']:>10.6f}  {m['B']:>10.6f}  {m['B_minus_A']:>+11.6f}")
    p = sm["paired_fold_seed"]
    lines.append(f"  (fold, seed) 짝 B-A {p['n']}개: 평균 {p['mean']:+.6f}, 최소 {p['min']:+.6f}, 최대 {p['max']:+.6f}")
    lines.append(f"  chance 평균 {sm['chance_mean']:.6f}, 수렴하지 않은 probe가 든 실행 {sm['n_not_converged']}개")
    lines.append(f"  방향: {DIRECTION}")
    return "\n".join(lines)


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/speaker_probe.py",
                                 description="화자 ID probe 진단 (docs/design.md 7절). test 평가 뒤에만 돈다")
    ap.add_argument("--runs-dir", type=Path, required=True, help="실행 기록 위치 (<runs dir>/<run group>/)")
    ap.add_argument("--run-group", required=True, help="실행 묶음 이름 (final_p1, final_p2)")
    ap.add_argument("--config", type=Path, required=True, help="그 run group의 학습 설정 (실행 폴더의 config.yaml 사본과 같아야 한다)")
    ap.add_argument("--device", default="cpu", help="cpu 또는 cuda:N")
    ap.add_argument("--out", type=Path, default=None,
                    help=f"결과 JSON. 같은 폴더에 <이름>{RUNS_CSV_SUFFIX}도 쓴다. 주지 않으면 아무것도 쓰지 않는다. 있으면 덮어쓰지 않는다")
    return ap


def main(argv=None, *, sources=None):
    """종료 코드. sources(ProbeSources)는 테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    try:
        if args.out is not None:
            present = [str(p) for p in (args.out, runs_csv_path(args.out)) if p.exists()]
            if present:
                raise E.EvalError(f"{present}가 이미 있다. 덮어쓰지 않는다")
        result = run(args.config, Path(args.runs_dir).resolve() / args.run_group, args.device, sources)
        if args.out is not None:
            csv_name = runs_csv_path(args.out).name
            csv_bytes = E._csv_bytes(RUN_COLUMNS, result["runs"])
            result["runs_csv"] = {"name": csv_name, "sha256": sha256_bytes(csv_bytes), "columns": list(RUN_COLUMNS)}
            E.write_all_new(args.out.parent, [(csv_name, csv_bytes), (args.out.name, json_bytes(result))])
    except E.NotReady as e:
        print(f"시작하지 않음: {e}", file=sys.stderr)
        return EXIT_NOT_READY
    except (E.EvalError, LeakageError, OSError, *E.INPUT_ERRORS) as e:
        print(f"멈춤: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_REFUSED
    print(format_table(result), flush=True)
    if args.out is not None:
        print(f"썼다: {args.out}, {runs_csv_path(args.out)}", flush=True)
    return EXIT_OK


__all__ = ["ProbeData", "ProbeSources", "check_evaluated", "check_val_rows", "code_state", "extract_features",
           "fit_probe", "main", "probe_run", "read_sentence_codes", "run", "split_codes", "summarize"]

if __name__ == "__main__":
    sys.exit(main())
