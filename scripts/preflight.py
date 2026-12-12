"""학습 전 환경 점검 (학습 인스턴스). 학습하지 않는다. 내려받지 않는다.

기준: docs/design.md 2절(고정 파일), 9절(누수 방지), 10절(단계와 관문). v1의 scripts/kaggle_preflight.py에서 Kaggle 전용
안내를 빼고 soft label 검사를 더했다. scripts/remote/pilot.sh와 final_cv.sh가 학습 전에 부른다.

항목 (상태: pass, warn, fail, skip. fail이 하나라도 있으면 종료 코드 1)
  environment   Python, torch, torchvision, numpy, CUDA, cuDNN, transformers, safetensors 버전(src.train.package_info), GPU 수와
                이름과 메모리.
                GPU가 2개 미만이면 warn이다 (실패가 아니다. run_pair.py에 같은 장치를 주면 A, B 순서로 돈다)
  config        설정 파일을 학습 루프가 받아들이는가 (src.train.read_config, check_train_config)
  code_commit   코드 커밋 (git, 없으면 환경변수 TONE_EMOTION_COMMIT). 커밋을 모르거나 커밋되지 않은 변경이 있으면 fail
                (src.train.check_pair가 두 경우를 어긋남으로 센다). git이 없어 환경변수를 쓰면 warn (변경 여부를 모른다)
  data          manifest와 fold 파일 sha256을 manifest_meta.json과 대조한다 (src.dataset.load_manifest, load_fold)
  soft_labels   manifests/soft_labels.csv를 soft_labels_meta.json, manifest와 대조한다 (src.soft_labels.load_soft_labels.
                학습과 같은 검사)
  cache         입력 종류(input.kind)마다 학습과 같은 캐시와 Dataset 검사 (src.train.Data와 같은 클래스)
                logmel     캐시 폴더의 logmel.npy sha256이 meta.json과 같은가(src.audio_features.LogMelCache, verify_data),
                           설정 cache.stage1_dir의 norm_stats.json의 fold별 cache_data_sha256이 그 캐시와 같은가
                           (load_norm_stats와 src.dataset.CremaLogMelDataset의 train 역할 검사. normalization.level 검사 포함)
                waveform   파형 캐시(E3-W, src.input_waveform.WaveCache)의 wave.npy sha256, 시험용 부분 캐시가 아닌가,
                           fold마다 CremaWaveDataset의 train 역할 검사 (정규화 통계는 없다)
                ast_fbank  AST fbank 캐시(E3-T, src.input_ast.AstFbankCache)의 sha256, 시험용 부분 캐시가 아닌가, fold마다
                           AudioSet 고정 정규화(fixed_norm)와 CremaAstDataset의 train 역할 검사
  batch_plans   manifests/batch_plans/에 fold x training.seeds 쌍이 모두 있고 다른 파일이 없는가 (같은 fold의 다른 seed plan은
                허용하고 값에 남긴다: E3는 v2 plan 폴더에서 seed 2026만 쓴다), 그리고
                scripts/build_batch_plans.py 검증 모드(--seeds training.seeds)가 통과하는가 (다시 계산한 plan이 바이트 단위로
                같은지와 읽기 검사. 다른 플랫폼에서 재계산한 plan이 같은지도 여기서 확인된다)
  weights       설정이 사전학습 가중치를 쓰면 확인한다 (src.train.backbone_weights_record, 학습과 같은 함수). resnet18은 torch hub
                캐시에 가중치 파일이 있고 sha256이 파일 이름의 접두어와 맞는가 (src.train.pretrained_weights_record).
                wavlm_base_plus와 ast_audioset은 HF_WEIGHTS_DIR(없으면 outputs/weights)의 고정 파일 크기와 sha256
                (src/pretrained_hf.py). 없거나 다르면 둘 곳(경로)을 알려 주고 fail
  runs_dir      실행 기록 위치(--runs-dir, 환경변수 RUNS_DIR, 설정 runs.dir)에 쓸 수 있는가. 남은 디스크 공간(숫자만)
산출물: --out (기본 <runs dir>/preflight/preflight_<UTC 시각>[_n].json). 기존 파일을 덮어쓰지 않는다.

종료 코드: 0 fail 없음(warn은 있을 수 있다), 1 fail이 있다, 2 인자 오류.

사용법 (저장소 루트에서)
  LOGMEL_CACHE_DIR=/workspace/inputs/logmel RUNS_DIR=/workspace/runs python scripts/preflight.py --config configs/v2_p1.yaml
  E3: 그 설정의 cache.dir_env(CREMA_WAVE_CACHE_DIR, AST_FBANK_CACHE_DIR)와 HF_WEIGHTS_DIR을 주고 --config configs/e3_<w|t>.yaml
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import torch  # noqa: E402

import src.train as T  # noqa: E402
from src.audio_features import LogMelCache, clip_list_sha256, load_norm_stats  # noqa: E402
from src.batch_sampler import plan_file_names  # noqa: E402
from src.config import (DEFAULT_CONFIG, cache_dir, input_kind, json_bytes, repo_path, sha256_bytes,  # noqa: E402
                        sha256_file)
from src.dataset import CremaLogMelDataset, load_fold, load_manifest  # noqa: E402
from src.soft_labels import load_soft_labels  # noqa: E402

PASS, WARN, FAIL, SKIP = "pass", "warn", "fail", "skip"
HF_BACKBONES = ("wavlm_base_plus", "ast_audioset")  # 가중치를 HF_WEIGHTS_DIR에서 확인하는 백본 (src/pretrained_hf.py)
PLAN_SCRIPT = REPO / "scripts" / "build_batch_plans.py"
EXIT_OK, EXIT_FAIL = 0, 1


def build_parser():
    ap = argparse.ArgumentParser(prog="python scripts/preflight.py", description="학습 전 환경 점검 (학습하지 않는다)")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--runs-dir", type=Path, default=None, help="실행 기록 위치 (기본: 환경변수 RUNS_DIR, 설정 runs.dir)")
    ap.add_argument("--out", type=Path, default=None, help="결과 JSON (기본: <runs dir>/preflight/preflight_<시각>.json)")
    return ap


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


class Items:
    def __init__(self):
        self.items = []

    def add(self, key, status, detail, values=None):
        self.items.append({"id": key, "status": status, "detail": detail, "values": values})
        print(f"[{status.upper():4}] {key}: {detail}", flush=True)


def check_environment(it):
    pk = T.package_info()
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpus = []
    for i in range(n):
        p = torch.cuda.get_device_properties(i)
        gpus.append({"index": i, "name": p.name, "total_memory_mb": p.total_memory / 2 ** 20})
    vals = {"packages": pk, "cuda_available": torch.cuda.is_available(), "n_gpus": n, "gpus": gpus}
    ver = (f"Python {pk['python']}, torch {pk['torch']}, torchvision {pk['torchvision']}, numpy {pk['numpy']}, "
           f"CUDA {pk['cuda']}, cuDNN {pk['cudnn']}, transformers {pk['transformers']}, safetensors {pk['safetensors']}")
    names = ", ".join(f"cuda:{g['index']} {g['name']} {g['total_memory_mb']:.0f} MB" for g in gpus) or "없음"
    if n < 2:
        it.add("environment", WARN, f"{ver}. GPU {n}개 ({names}). 2개 미만이다. run_pair.py에 같은 장치를 주면 A, B "
                                    "순서로 돈다", vals)
    else:
        it.add("environment", PASS, f"{ver}. GPU {n}개 ({names})", vals)


def check_config(it, path):
    try:
        cfg, raw = T.read_config(path)
        T.check_train_config(cfg)
    except Exception as e:  # noqa: BLE001
        it.add("config", FAIL, f"{path}: {type(e).__name__}: {e}")
        return None
    it.add("config", PASS, f"{path}, sha256 {sha256_bytes(raw)}", {"path": str(path), "sha256": sha256_bytes(raw)})
    return cfg


def check_commit(it, runs_dir):
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    try:
        info = T.resolve_commit(device, False, runs_dir)
    except T.RunError as e:
        it.add("code_commit", FAIL, str(e))
        return
    if info["commit"] == "unknown":
        it.add("code_commit", FAIL, f"코드 커밋을 모른다. git 저장소에서 실행하거나 환경변수 {T.COMMIT_ENV}를 준다", info)
    elif info["dirty"]:
        it.add("code_commit", FAIL, f"커밋 {info['commit']}에 커밋되지 않은 변경 {info['n_status_lines']}줄이 있다 "
                                    f"(예: {info['status_lines'][:5]})", info)
    elif info["source"] == "env":
        it.add("code_commit", WARN, f"git 작업 트리가 아니라 환경변수 {T.COMMIT_ENV}의 커밋 {info['commit']}를 쓴다. "
                                    "커밋되지 않은 변경이 있는지 확인할 수 없다", info)
    else:
        it.add("code_commit", PASS, f"커밋 {info['commit']} (git, 변경 없음)", info)


def check_data(it, cfg, src):
    try:
        man = load_manifest(cfg, src.manifest_path, src.verify_meta)
        folds = [load_fold(cfg, f, man, src.folds_dir, src.verify_meta) for f in range(cfg["data"]["n_folds"])]
    except Exception as e:  # noqa: BLE001
        it.add("data", FAIL, f"manifest나 fold를 읽지 못했다 {type(e).__name__}: {e}")
        return None, None
    vals = {"manifest": str(man.path), "manifest_sha256": man.sha256, "n_clips": len(man),
            "fold_file_sha256": {f.fold_id: f.sha256 for f in folds}, "verified_against_manifest_meta": src.verify_meta}
    it.add("data", PASS, f"manifest {len(man)}개 clip, sha256 {man.sha256}, fold {len(folds)}개", vals)
    return man, folds


def check_soft_labels(it, cfg, src, man):
    try:
        soft = load_soft_labels(cfg, man, src.soft_labels_path, None, src.verify_meta)
    except Exception as e:  # noqa: BLE001
        it.add("soft_labels", FAIL, f"soft label을 읽지 못했다 {type(e).__name__}: {e}")
        return
    vals = {"path": str(soft.path), "sha256": soft.sha256, "n_clips": len(soft.clip_ids),
            "verified_against_meta": src.verify_meta}
    it.add("soft_labels", PASS, f"{soft.path.name} {len(soft.clip_ids)}개 clip, sha256 {soft.sha256}", vals)


def check_cache(it, cfg, src, man, folds):
    kind = input_kind(cfg)
    if kind in ("waveform", "ast_fbank"):
        return check_e3_cache(it, cfg, src, man, folds, kind)
    cdir = Path(src.cache_dir) if src.cache_dir is not None else cache_dir(cfg)
    stats_path = Path(src.stats_path) if src.stats_path is not None \
        else repo_path(cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
    vals = {"cache_dir": str(cdir), "cache_dir_env": cfg["cache"]["dir_env"],
            "cache_dir_env_set": bool(os.environ.get(cfg["cache"]["dir_env"])), "stats_path": str(stats_path)}
    try:
        cache = LogMelCache(cdir, cfg, man.sha256, True)  # logmel.npy sha256을 meta.json과 대조한다
    except Exception as e:  # noqa: BLE001
        it.add("cache", FAIL, f"캐시 {cdir}를 열지 못했다 {type(e).__name__}: {e}", vals)
        return
    vals.update({"cache_data_sha256": cache.data_sha256, "cache_format": cache.meta.get("cache_format"),
                 "index_sha256": cache.meta.get("index_sha256"), "partial": cache.partial})
    problems, per_fold = [], {}
    try:
        vals["stats_file_sha256"] = sha256_file(stats_path)
    except OSError as e:
        it.add("cache", FAIL, f"통계 파일 {stats_path}를 읽지 못했다 {e}", vals)
        return
    for fold in folds:
        try:
            st = load_norm_stats(stats_path, fold.fold_id)
            CremaLogMelDataset(cfg, fold, "train", man, cache, st)  # 학습과 같은 통계, 캐시, manifest 대조
            train_sha = clip_list_sha256(man.clips_of(fold.train))
            if st.clip_list_sha256 != train_sha:
                problems.append(f"fold {fold.fold_id}: 통계의 clip 목록 sha256이 train clip 목록과 다르다")
            per_fold[fold.fold_id] = {"cache_data_sha256": st.cache_data_sha256, "mean": st.mean, "std": st.std,
                                      "complete": st.complete}
        except Exception as e:  # noqa: BLE001
            problems.append(f"fold {fold.fold_id}: {type(e).__name__}: {e}")
    vals["stats"] = per_fold
    if problems:
        it.add("cache", FAIL, "; ".join(problems), vals)
    else:
        it.add("cache", PASS, f"logmel.npy sha256 {cache.data_sha256}가 meta.json, 통계 fold {len(folds)}개의 "
                              "cache_data_sha256과 같다", vals)


def check_e3_cache(it, cfg, src, man, folds, kind):
    """파형(E3-W)과 AST fbank(E3-T) 캐시. src.train.Data와 같은 클래스로 열고 fold마다 train Dataset을 만든다."""
    cdir = Path(src.cache_dir) if src.cache_dir is not None else cache_dir(cfg)
    vals = {"input_kind": kind, "cache_dir": str(cdir), "cache_dir_env": cfg["cache"]["dir_env"],
            "cache_dir_env_set": bool(os.environ.get(cfg["cache"]["dir_env"])), "stats_path": None}
    if kind == "waveform":
        from src.input_waveform import CremaWaveDataset, WaveCache as cache_cls

        def train_ds(fold, cache):
            CremaWaveDataset(cfg, fold, "train", man, cache)
    else:
        from src import input_ast as IA
        cache_cls = IA.AstFbankCache

        def train_ds(fold, cache):
            IA.CremaAstDataset(cfg, fold, "train", man, cache, IA.fixed_norm(cfg, fold.fold_id, cache))
    try:
        cache = cache_cls(cdir, cfg, man.sha256, True)  # 데이터 파일 sha256을 meta.json과 대조한다
    except Exception as e:  # noqa: BLE001
        it.add("cache", FAIL, f"캐시 {cdir}를 열지 못했다 {type(e).__name__}: {e}", vals)
        return
    vals.update({"cache_data_sha256": cache.data_sha256, "cache_format": cache.meta.get("cache_format"),
                 "index_sha256": cache.meta.get("index_sha256"), "partial": cache.partial})
    problems = [f"{cdir}는 시험용 부분 캐시(selection.partial)다. 학습에 쓰지 않는다"] if cache.partial else []
    for fold in folds:
        try:
            train_ds(fold, cache)  # 학습과 같은 manifest, 캐시 대조 (Dataset이 캐시에 없는 clip이나 누수를 막는다)
        except Exception as e:  # noqa: BLE001
            problems.append(f"fold {fold.fold_id}: {type(e).__name__}: {e}")
    if problems:
        it.add("cache", FAIL, "; ".join(problems), vals)
    else:
        it.add("cache", PASS, f"{kind} 캐시 데이터 sha256 {cache.data_sha256}가 meta.json과 같고 fold {len(folds)}개의 "
                              "train Dataset 검사를 통과했다", vals)


def plan_script_command(config_path, seeds):
    return [sys.executable, str(PLAN_SCRIPT), "--config", str(Path(config_path).resolve()),
            "--seeds", *[str(s) for s in seeds]]


def run_plan_script(config_path, seeds):
    """scripts/build_batch_plans.py 검증 모드. (종료 코드, 출력)."""
    r = subprocess.run(plan_script_command(config_path, seeds), cwd=str(REPO), capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def check_plans(it, cfg, config_path, plan_runner):
    plans_dir = repo_path(cfg["sampler"]["batch_plans_dir"])
    seeds = cfg["training"]["seeds"]
    n_folds = cfg["data"]["n_folds"]
    want = {n for f in range(n_folds) for s in seeds for n in plan_file_names(f, s)}
    have = {p.name for p in plans_dir.iterdir() if not p.name.startswith(".")} if plans_dir.is_dir() else set()
    missing = sorted(want - have)
    # 같은 fold의 다른 seed plan (예: E3는 seed 2026만 쓰고 폴더에는 v2의 seed 2027, 2028 plan도 있다). 학습은 읽지 않는다
    other = {n for n in have - want
             if (m := re.fullmatch(r"fold(\d+)_seed(\d+)\.(npy|json)", n)) and int(m.group(1)) < n_folds
             and int(m.group(2)) not in seeds and n in plan_file_names(int(m.group(1)), int(m.group(2)))}
    extra = sorted(have - want - other)
    vals = {"plans_dir": str(plans_dir), "n_expected_files": len(want), "missing": missing, "extra": extra,
            "other_seed_files": sorted(other)}
    rc, text = plan_runner(config_path, seeds)
    vals.update({"script_returncode": rc, "script_output": text})
    tail = [ln for ln in text.splitlines() if ln.startswith(("PASS", "FAIL"))]
    vals["script_pass_lines"] = sum(ln.startswith("PASS") for ln in tail)
    vals["script_fail_lines"] = sum(ln.startswith("FAIL") for ln in tail)
    problems = []
    if missing:
        problems.append(f"없는 파일 {missing}")
    if extra:
        problems.append(f"규칙 밖의 파일 {extra}")
    if rc != 0:
        problems.append(f"build_batch_plans.py 검증 실패 (종료 코드 {rc}, FAIL 줄 {vals['script_fail_lines']}개)")
    n_pairs = len(want) // 2
    if problems:
        it.add("batch_plans", FAIL, "; ".join(problems), vals)
    else:
        it.add("batch_plans", PASS, f"{plans_dir}의 plan {n_pairs}쌍: 재계산 대조와 읽기 검사 통과 "
                                    f"(PASS 줄 {vals['script_pass_lines']}개)"
                                    + (f". 설정 밖 seed의 plan 파일 {len(other)}개는 읽지 않는다" if other else ""), vals)


def weights_target():
    name = Path(urlparse(T.PRETRAINED_WEIGHTS.url).path).name
    return Path(torch.hub.get_dir()) / "checkpoints" / name


def check_weights(it, cfg):
    backbone = cfg["model"]["backbone"]
    if backbone in HF_BACKBONES:
        return check_hf_weights(it, cfg, backbone)
    target = weights_target()
    vals = {"expected_path": str(target), "url": T.PRETRAINED_WEIGHTS.url,
            "torch_home_env": os.environ.get("TORCH_HOME")}
    if not cfg["model"]["pretrained"]:
        it.add("weights", SKIP, "설정 model.pretrained가 false라 확인하지 않았다", vals)
        return
    try:
        rec = T.pretrained_weights_record()
    except T.RunError as e:
        it.add("weights", FAIL, f"{e}. 내려받지 않는다. 가중치 파일({target.name})을 {target}에 둔다 "
                                "(scripts/remote/setup.sh가 받아 sha256을 대조한다). 위치를 바꾸려면 환경변수 TORCH_HOME을 "
                                "쓴다", vals)
        return
    vals.update(rec)
    it.add("weights", PASS, f"{target} sha256 {rec['sha256']} (접두어 {rec['prefix']})", vals)


def check_hf_weights(it, cfg, backbone):
    """E3-W(wavlm_base_plus), E3-T(ast_audioset): 학습이 시작할 때 부르는 src.train.backbone_weights_record와 같은 확인."""
    from src import pretrained_hf as P
    target = P.model_dir(backbone)
    vals = {"backbone": backbone, "expected_dir": str(target), "weights_dir_env": P.ENV_DIR,
            "weights_dir_env_set": bool(os.environ.get(P.ENV_DIR))}
    if not cfg["model"]["pretrained"]:
        it.add("weights", SKIP, "설정 model.pretrained가 false라 확인하지 않았다", vals)
        return
    try:
        rec = T.backbone_weights_record(cfg)
    except T.RunError as e:
        it.add("weights", FAIL, f"{e}. 내려받지 않는다. 고정 파일을 {target}에 둔다 (scripts/remote/setup.sh가 "
                                f"scripts/fetch_weights.py로 받아 대조한다. 위치는 환경변수 {P.ENV_DIR})", vals)
        return
    vals.update(rec)
    it.add("weights", PASS, f"{target}: 고정 파일 {len(rec.get('files') or {})}개의 크기와 sha256이 같다 "
                            f"(가중치 sha256 {rec.get('sha256')})", vals)


def check_runs_dir(it, cfg, cli):
    runs = T.resolve_runs_dir(cfg, cli)
    vals = {"runs_dir": str(runs), "runs_dir_env": cfg["runs"]["dir_env"],
            "runs_dir_env_set": bool(os.environ.get(cfg["runs"]["dir_env"])),
            "inside_repo": runs.is_relative_to(REPO.resolve())}
    try:
        runs.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=runs, prefix=".preflight_write_test_") as fp:
            fp.write(b"x")
            fp.flush()
        du = shutil.disk_usage(runs)
        vals.update({"free_gb": du.free / 2 ** 30, "total_gb": du.total / 2 ** 30})
    except OSError as e:
        it.add("runs_dir", FAIL, f"{runs}에 쓸 수 없다 {e}", vals)
        return runs, False
    it.add("runs_dir", PASS, f"{runs}에 쓸 수 있다. 남은 공간 {vals['free_gb']:.1f} GB", vals)
    return runs, True


def write_new(path_or_dir, stem):
    """--out이 없으면 dir/stem.json, 있으면 그 경로. 이미 있으면 _2, _3을 붙인다 (덮어쓰지 않는다)."""
    def _open(p):
        return open(p, "xb")

    if path_or_dir.suffix == ".json":
        base, parent = path_or_dir.stem, path_or_dir.parent
    else:
        base, parent = stem, path_or_dir
    parent.mkdir(parents=True, exist_ok=True)
    for i in range(1, 10000):
        p = parent / (f"{base}.json" if i == 1 else f"{base}_{i}.json")
        try:
            return p, _open(p)
        except FileExistsError:
            continue
    raise RuntimeError(f"{parent}에 새 파일을 만들지 못했다")


def main(argv=None, *, sources=None, plan_runner=None):
    """종료 코드를 돌려준다. sources(src.train.DataSources)와 plan_runner(설정 경로, seeds) -> (종료 코드, 출력)은
    테스트 전용이다 (명령행에는 없다)."""
    args = build_parser().parse_args(argv)
    src = sources or T.DataSources()
    it = Items()
    print(f"preflight {_now()} (학습하지 않는다)", flush=True)
    check_environment(it)
    cfg = check_config(it, args.config)
    runs, writable = (None, False)
    if cfg is not None:
        runs, writable = check_runs_dir(it, cfg, args.runs_dir)
        check_commit(it, runs)
        man, folds = check_data(it, cfg, src)
        if man is not None:
            check_soft_labels(it, cfg, src, man)
            check_cache(it, cfg, src, man, folds)
        else:
            it.add("soft_labels", FAIL, "manifest를 읽지 못해 확인하지 않았다")
            it.add("cache", FAIL, "manifest를 읽지 못해 확인하지 않았다")
        check_plans(it, cfg, args.config, plan_runner or run_plan_script)
        check_weights(it, cfg)
    st = [x["status"] for x in it.items]
    code = EXIT_FAIL if FAIL in st else EXIT_OK
    out = {"format": "tone_emotion_v2_preflight_v1", "checked_at": _now(), "repo": str(REPO),
           "summary": {k: st.count(k) for k in (PASS, WARN, FAIL, SKIP)}, "exit_code": code, "items": it.items}
    print(f"결과: pass {st.count(PASS)}, warn {st.count(WARN)}, fail {st.count(FAIL)}, skip {st.count(SKIP)} "
          f"(종료 코드 {code})", flush=True)
    target = args.out if args.out is not None else (runs / "preflight" if writable else None)
    if target is None:
        print("결과 JSON을 쓸 곳이 없다 (실행 기록 위치에 쓸 수 없다). --out으로 위치를 준다", flush=True)
        return code
    path, fp = write_new(Path(target), f"preflight_{_stamp()}")
    with fp:
        fp.write(json_bytes(out))
    print(f"결과 파일 {path}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
