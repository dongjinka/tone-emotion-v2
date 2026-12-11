"""I. 학습 루프, 체크포인트, 실행 기록 (docs/design.md 5절, 6절, 7절, src/train.py).

이 Mac에서는 학습을 돌리지 않는다. 학습 흐름은 합성 world(tests/conftest.py의 SynthWorld, 화자 6명 x clip 6개)로 본다.
  합성 설정: sampler 3화자 x 3감정(batch 9, fold 0 train 18 clip이라 epoch당 2 step), epochs 2 또는 3, warmup 1 epoch,
  seeds [2026]. sampler.plan_epochs는 epochs와 같게 둔다 (e2of3만 3 epoch plan의 앞 2개를 쓴다). 입력은
  run(..., sources=DataSources(...))로 넣는다 (명령행에는 없다).
  ResNet18(사전학습 없음)로 도는 것: A와 B 2 epoch 한 번씩, B를 1 epoch 뒤 resume, 평가 상태와 SAC gradient 확인,
  P2(어댑터) A와 B smoke.
  나머지(끊김 지점, best 규칙, 학습률 일정, NaN)는 같은 인터페이스의 작은 모델(Tiny)로 본다.
실제 데이터로 도는 것은 --smoke-steps 1 하나뿐이다 (전체 캐시가 없으면 skip).
CUDA가 필요한 것(FP32 CUDA 실행과 resume)은 CUDA가 없으면 skip한다 (vast.ai에서 돈다).
"""
import ast
import builtins
import copy
import csv
import hashlib
import inspect
import io
import json
import math
import random
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from conftest import SynthWorld
from sklearn import metrics as skm
from torch.utils.data import DataLoader

import src.audio_features as af
import src.train as T
from src.audio_features import LogMelCache, compute_norm_stats
from src.batch_sampler import build_batch_plan, load_batch_plan
from src.config import REPO, cache_dir, data_root, feature_config_hash, load_config, repo_path, sha256_bytes
from src.dataset import load_fold, load_manifest
from src.losses import soft_cross_entropy, speaker_aware_contrastive_loss
from src.models import build_model, derive_seed

SEED = 2026
GROUP = "t"
FEATURE_HASH = "9202ec5cb978b20a930a0a567c18dbd2ba9b1ff107d297f4da8e9ff13f474f71"
REAL_GIT_INFO = T.git_commit_info
CPU = torch.device("cpu")


# ---------- 공통 도우미 ----------
class Crash(BaseException):
    """프로세스가 죽은 것처럼 어떤 except에도 잡히지 않는 예외."""


class Tiny(nn.Module):
    """src.models의 모델과 같은 인터페이스(1채널 입력, forward_features(x, n_real))의 작은 모델. BatchNorm이 있다.
    n_real은 받기만 한다 (기록, resume, 멈춤 흐름만 볼 때)."""

    def __init__(self, model_type, seed):
        super().__init__()
        self.pretrained = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive_seed(seed, "tiny_test_model"))
            self.backbone = nn.Sequential(nn.Conv2d(1, 4, 5, stride=(8, 16)), nn.BatchNorm2d(4), nn.ReLU(),
                                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.classifier = nn.Linear(4, 6)
            if model_type == "B":
                self.projector = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))

    def forward_features(self, x, n_real):
        return self.backbone(x)

    def classify(self, h):
        return self.classifier(h)

    def project(self, h):
        return F.normalize(self.projector(h), dim=1)

    def forward(self, x, n_real):
        return self.classify(self.forward_features(x, n_real))


def use_tiny(mp):
    mp.setattr(T, "build_model", lambda model_type, cfg, seed, pretrained=None: Tiny(model_type, seed))


class LoudTiny(Tiny):
    """특징에 상수를 곱해 gradient norm을 키운 Tiny. gradient clipping이 끼어들면 gradient가 바뀌게 한다."""
    GAIN = 1000.0

    def forward_features(self, x, n_real):
        return self.backbone(x) * self.GAIN


def fix_commit(mp, commit="test-commit"):
    """저장소의 실제 git 상태(커밋되지 않은 변경)에 기대지 않게 커밋을 환경변수로 고정한다."""
    mp.setattr(T, "git_commit_info", lambda exclude=(): None)
    mp.setenv(T.COMMIT_ENV, commit)


def use_script(mp, values):
    """epoch별 val Macro-F1을 정해 둔다 (나머지 val 지표는 실제 계산 그대로)."""
    real = T.evaluate

    def fake(r, epoch, max_batches=None):
        out = real(r, epoch, max_batches)
        out["val_macro_f1"] = values[epoch]
        out["metrics"] = {**out["metrics"], "macro_f1": values[epoch]}
        return out

    mp.setattr(T, "evaluate", fake)


class Synth:
    """합성 world, fold별 train 통계, batch plan, 설정 사본 (모듈마다 한 번 만든다)."""

    def __init__(self, root, cfg):
        (root / "world").mkdir()
        self.root, self.world = root, SynthWorld(root / "world", cfg)
        w = self.world
        cache = LogMelCache(w.cache_dir, cfg, w.manifest.sha256)
        self.stats_path = root / "norm_stats.json"
        self.stats_path.write_text(json.dumps(
            {"folds": [compute_norm_stats(cache, w.folds[f], w.manifest).to_dict() for f in (0, 1)]}), encoding="utf-8")
        self.sources = T.DataSources(manifest_path=w.manifest_path, folds_dir=w.folds_dir, cache_dir=w.cache_dir,
                                     stats_path=self.stats_path, soft_labels_path=w.soft_labels_path,
                                     verify_meta=False)
        self.cfg, self.plans, self.dicts = {}, {}, {}
        for epochs in (2, 3):
            name = f"e{epochs}"
            c = copy.deepcopy(cfg)
            c["sampler"].update(n_speakers=3, n_emotions=3, fallback=[], stop_min_batch_size=9, plan_epochs=epochs)
            c["training"].update(epochs=epochs, seeds=[SEED])
            c["scheduler"]["warmup_epochs"] = 1  # W = 2 step
            self.cfg[name] = root / f"config_{name}.yaml"
            self.cfg[name].write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
            self.dicts[name], _ = T.read_config(self.cfg[name])
            self.plans[name] = root / f"plans_{name}"
            self.plans[name].mkdir()
            plan = build_batch_plan(self.dicts[name], w.manifest, w.folds[0], SEED)
            assert plan.steps_per_epoch == 2 and plan.meta["stop_criterion"]["passed"]
            for p, b in plan.files(self.plans[name]).items():
                p.write_bytes(b)
        # e2x: e2와 같은 plan을 쓰고 loss와 val batch 크기만 다르다. lambda와 temperature가 서로 다르고 1도 아니어서
        # 한쪽 자리에 다른 값을 넣으면 드러난다. val 6개가 batch 4, 2로 나뉜다 (plan 곁파일은 sampler 설정만 본다)
        self._variant("e2x", "e2", loss={"lambda_sac": 0.3, "temperature": 0.07}, runtime={"eval_batch_size": 4})
        # e2of3: e3의 plan(3 epoch) 가운데 앞 2 epoch만 학습한다 (design.md 2절: 고정 plan의 앞 training.epochs개)
        self._variant("e2of3", "e3", training={"epochs": 2})
        # e2p2: 입력 조건 P2(어댑터). e2와 plan이 같다 (plan 곁파일은 sampler 설정만 본다)
        self._variant("e2p2", "e2", input={"channel_mode": "adapter"})

    def _variant(self, name, base, **sections):
        c = copy.deepcopy(self.dicts[base])
        for sec, upd in sections.items():
            c[sec].update(upd)
        self.cfg[name] = self.root / f"config_{name}.yaml"
        self.cfg[name].write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.dicts[name], _ = T.read_config(self.cfg[name])
        self.plans[name] = self.plans[base]

    def data(self, name="e2"):
        return T.Data(self.dicts[name], 0, SEED, self.plans[name], CPU, 0, self.sources)


def argv(synth, runs, model="B", cfg="e2", *extra, seed=SEED, plans=None):
    return ["--fold", "0", "--seed", str(seed), "--model", model, "--run-group", GROUP, "--device", "cpu",
            "--no-pretrained", "--config", str(synth.cfg[cfg]), "--plans-dir", str(plans or synth.plans[cfg]),
            "--runs-dir", str(runs), *extra]


def train(synth, runs, model="B", cfg="e2", *extra, **kw):
    sources = kw.pop("sources", synth.sources)
    return T.main(argv(synth, runs, model, cfg, *extra, **kw), sources=sources)


def run_dir(runs, model, seed=SEED):
    return Path(runs) / GROUP / T.run_name(0, seed, model)


def ckpt(d, name):
    return torch.load(Path(d) / T.CKPT_DIR / name, map_location="cpu", weights_only=True)


def records(d):
    """기록 파일 내용 (시간과 VRAM 열을 뺀다)."""
    out = {}
    for name in (T.TRAIN_LOG, T.STEP_LOG):
        with open(Path(d) / name, newline="", encoding="utf-8") as fp:
            out[name] = [{k: v for k, v in row.items() if k not in T.TIME_COLUMNS} for row in csv.DictReader(fp)]
    out[T.VAL_LOG] = [json.loads(x) for x in (Path(d) / T.VAL_LOG).read_text(encoding="utf-8").splitlines()]
    return out


def meta(d):
    return json.loads((Path(d) / T.RUN_META).read_text(encoding="utf-8"))


def csv_rows(path):
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def assert_same(a, b, path="root"):
    """dict, list, tensor를 비트 단위로 비교한다."""
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), path
        assert a.dtype == b.dtype and a.shape == b.shape, path
        assert a.detach().cpu().contiguous().numpy().tobytes() == b.detach().cpu().contiguous().numpy().tobytes(), path
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), (path, sorted(set(a) ^ set(b)) if isinstance(b, dict) else b)
        for k in a:
            assert_same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    else:
        assert type(a) is type(b) and (a == b or (a != a and b != b)), f"{path}: {a!r} != {b!r}"


def snapshot_files(d):
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in sorted(Path(d).rglob("*")) if p.is_file()}


@pytest.fixture(autouse=True)
def keep_global_rng():
    """학습이 바꾼 전역 RNG 상태를 테스트가 끝나면 되돌린다 (다른 테스트 파일에 영향을 주지 않게)."""
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    yield
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])


@pytest.fixture(autouse=True)
def fixed_commit(monkeypatch):
    fix_commit(monkeypatch)


@pytest.fixture(scope="module")
def synth(cfg, tmp_path_factory):
    return Synth(tmp_path_factory.mktemp("synth"), cfg)


@pytest.fixture(scope="module")
def pair(synth, tmp_path_factory):
    """ResNet18(사전학습 없음) A와 B를 같은 fold, seed, plan으로 2 epoch씩 끊지 않고 돈 실행 폴더."""
    runs = tmp_path_factory.mktemp("pair_runs")
    with pytest.MonkeyPatch.context() as mp:
        fix_commit(mp)
        for m in ("A", "B"):
            assert train(synth, runs, m, "e2", "--record", "container_image=img:1") == T.EXIT_OK
    return {m: run_dir(runs, m) for m in "AB"}


# ---------- 설정과 인자 ----------
def test_default_config_supported_and_design_values(cfg):
    """기본 설정(P1)을 학습 루프가 받아들이고 값이 design.md 3~5절과 같다. 전처리 해시는 v1 캐시와 같다.
    P2 설정은 input.channel_mode 하나만 다르다."""
    T.check_train_config(cfg)
    assert feature_config_hash(cfg) == FEATURE_HASH
    assert cfg["input"]["channel_mode"] == "replicate"
    assert (cfg["model"]["pooling"], cfg["model"]["pool_time_stride"]) == ("masked_mean", 32)
    lo = cfg["loss"]
    assert (lo["target"], lo["lambda_sac"], lo["temperature"], lo["sac_labels"], lo["sac_float32"]) == \
        ("soft", 0.1, 0.1, "voice_vote", True)
    o = cfg["optimizer"]
    assert (o["name"], o["lr_backbone"], o["lr_heads"], o["weight_decay"]) == ("AdamW", 1e-4, 1e-3, 1e-4)
    assert (cfg["scheduler"]["name"], cfg["scheduler"]["warmup_epochs"]) == ("warmup_cosine", 2)
    tr = cfg["training"]
    assert (tr["epochs"], tr["early_stopping"], tr["checkpoint_metric"], tr["precision"], tr["seeds"]) == \
        (20, False, "val_macro_f1", "float32", [2026, 2027, 2028])
    assert cfg["sampler"]["plan_epochs"] == 45  # 고정 plan 파일의 길이. 학습은 앞 20개
    a = cfg["augment"]
    assert (a["name"], a["freq_masks"], a["freq_max_width"], a["time_masks"], a["time_max_width"], a["time_max_ratio"],
            a["mask_value"]) == ("specaugment", 2, 15, 2, 40, 0.2, 0.0)
    rt = cfg["runtime"]
    assert (rt["eval_batch_size"], rt["cudnn_deterministic"], rt["cudnn_benchmark"], rt["seed_stream"]) == \
        (64, True, False, "train_loop")
    assert cfg["runs"] == {"dir": "outputs/runs", "dir_env": "RUNS_DIR"}
    p2 = load_config(REPO / "configs" / "v2_p2.yaml")
    T.check_train_config(p2)
    assert p2["input"] == {"channel_mode": "adapter"}
    assert {k: v for k, v in p2.items() if k != "input"} == {k: v for k, v in cfg.items() if k != "input"}


@pytest.mark.parametrize("section,key,value", [
    ("input", "channel_mode", "rgb"), ("model", "pooling", "mean"), ("model", "pool_time_stride", 0),
    ("loss", "target", "hard"), ("loss", "sac_labels", "soft"), ("loss", "sac_float32", False),
    ("loss", "lambda_sac", 0.0), ("loss", "temperature", float("nan")), ("augment", "name", "mixup"),
    ("augment", "time_max_ratio", 1.5), ("augment", "freq_masks", -1), ("optimizer", "name", "SGD"),
    ("optimizer", "weight_decay", -1.0), ("scheduler", "name", "cosine"), ("scheduler", "warmup_epochs", -1),
    ("scheduler", "warmup_epochs", 20), ("scheduler", "warmup_epochs", 1.0), ("sampler", "plan_epochs", 19),
    ("training", "epochs", 0), ("training", "early_stopping", True), ("training", "checkpoint_metric", "val_uar"),
    ("training", "precision", "float16"), ("training", "seeds", []), ("training", "seeds", [2026, 2026]),
    ("training", "seeds", [True]), ("training", "seeds", 2026), ("diagnostics", "saturation_margin", -0.1),
    ("runtime", "eval_batch_size", 0), ("runtime", "num_workers", -1), ("runtime", "torch_threads", 0),
    ("runtime", "cudnn_benchmark", "no"), ("runtime", "seed_stream", ""), ("runtime", "seed_stream", "projection_head"),
    ("augment", "rng_stream", "train_loop"), ("runs", "dir", ""),
])
def test_unsupported_config_rejected(cfg, section, key, value):
    c = copy.deepcopy(cfg)
    c[section][key] = value
    with pytest.raises(T.RunError):
        T.check_train_config(c)


@pytest.mark.parametrize("section,key", [
    ("input", "channel_mode"), ("model", "pool_time_stride"), ("loss", "target"), ("augment", "rng_stream"),
    ("scheduler", "warmup_epochs"), ("sampler", "plan_epochs"), ("training", "precision"),
    ("diagnostics", "saturation_margin"), ("diagnostics", "val_batches_stream")])
def test_required_keys(cfg, section, key):
    """값의 기본값을 코드에 두지 않는다. 키가 없으면 학습하지 않는다."""
    c = copy.deepcopy(cfg)
    del c[section][key]
    with pytest.raises(T.RunError):
        T.check_train_config(c)


@pytest.mark.parametrize("epochs,warmup,plan_epochs,ok", [
    (20, 2, 45, True), (45, 2, 45, True), (46, 2, 45, False), (20, 19, 45, True), (20, 20, 45, False),
    (2, 0, 2, True), (3, 1, 2, False)])
def test_epochs_warmup_plan_bounds(cfg, epochs, warmup, plan_epochs, ok):
    """warmup_epochs < epochs <= plan_epochs (design.md 2절, 5절). 각 값이 올바른 정수여도 서로 맞지 않으면 받지 않는다."""
    c = copy.deepcopy(cfg)
    c["training"]["epochs"], c["scheduler"]["warmup_epochs"], c["sampler"]["plan_epochs"] = epochs, warmup, plan_epochs
    if ok:
        T.check_train_config(c)
    else:
        with pytest.raises(T.RunError):
            T.check_train_config(c)


@pytest.mark.parametrize("order", ["least_exposed", "REUSE_AWARE", "", None, "없음"])
def test_speaker_order_must_be_reuse_aware(cfg, order):
    """학습이 받는 화자 선택 규칙은 reuse_aware 하나다 ("없음"은 키를 지운 경우)."""
    c = copy.deepcopy(cfg)
    if order == "없음":
        del c["sampler"]["speaker_order"]
    else:
        c["sampler"]["speaker_order"] = order
    with pytest.raises(T.RunError, match="sampler.speaker_order"):
        T.check_train_config(c)


@pytest.mark.parametrize("config", ["v2_p1.yaml", "v2_p2.yaml"])
@pytest.mark.parametrize("extra", [[], ["--stop-after-epoch", "1"], ["--stop-after-epoch", "20"],
                                   ["--smoke-steps", "2"]])
def test_condition_configs_pass_for_runs_and_smoke(cfg, monkeypatch, config, extra):
    """두 조건의 설정 파일로 본 실행, --stop-after-epoch, smoke가 설정 검사와 인자 검사를 지난다.

    검사 다음 단계(parse_records)에서 멈추게 해 아무것도 읽거나 쓰지 않는다.
    """
    assert cfg["training"]["epochs"] == 20
    assert cfg["sampler"]["speaker_order"] == T.SUPPORTED_SPEAKER_ORDER == "reuse_aware"

    class Reached(Exception):
        pass

    def stop(*a, **k):
        raise Reached

    monkeypatch.setattr(T, "parse_records", stop)
    with pytest.raises(Reached):
        T.main(["--fold", "0", "--seed", "2026", "--model", "B", "--run-group", "pilot", "--device", "cpu",
                "--config", str(REPO / "configs" / config), *extra])


def test_least_exposed_config_with_its_plans_rejected(synth, tmp_path, monkeypatch, capsys):
    """옛 규칙(least_exposed)의 설정과 그 설정으로 만든 plan을 함께 줘도 학습하지 않고 종료 코드 2.

    plan은 그 설정과 맞으므로(load_batch_plan이 받는다) 거부 이유는 설정 검사의 speaker_order다. 합성 world로 본다.
    """
    w = synth.world
    c = copy.deepcopy(synth.dicts["e2"])
    c["sampler"]["speaker_order"] = "least_exposed"
    cfg_path = tmp_path / "config_least_exposed.yaml"
    cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    c, _ = T.read_config(cfg_path)
    plans = tmp_path / "plans_least_exposed"
    plans.mkdir()
    plan = build_batch_plan(c, w.manifest, w.folds[0], SEED)
    assert plan.meta["sampler"]["speaker_order"] == "least_exposed"
    for p, b in plan.files(plans).items():
        p.write_bytes(b)
    load_batch_plan(plans, c, w.manifest, w.folds[0], SEED)

    def no_cache(*a, **k):
        raise AssertionError("설정 검사를 지나 캐시를 읽으려 했다")

    monkeypatch.setattr(T, "LogMelCache", no_cache)
    runs = tmp_path / "runs"
    rc = T.main(["--fold", "0", "--seed", str(SEED), "--model", "B", "--run-group", GROUP, "--device", "cpu",
                 "--no-pretrained", "--config", str(cfg_path), "--plans-dir", str(plans), "--runs-dir", str(runs)],
                sources=synth.sources)
    err = capsys.readouterr().err
    assert rc == T.EXIT_RUN_ERROR
    assert "sampler.speaker_order" in err and "BatchPlanError" not in err
    assert not runs.exists()


@pytest.mark.parametrize("extra", [
    ["--fold", "5"], ["--seed", "7"], ["--seed", "-1"], ["--run-group", "../x"], ["--run-group", "a/b"],
    ["--stop-after-epoch", "0"], ["--stop-after-epoch", "21"], ["--smoke-steps", "0"],
    ["--smoke-steps", "1", "--resume"], ["--smoke-steps", "1", "--stop-after-epoch", "1"],
    ["--allow-commit-change"], ["--num-workers", "-1"], ["--record", "novalue"], ["--record", "k=1", "--record", "k=2"],
    ["--device", "mps"], ["--device", "cuda:99"],
])
def test_bad_args_exit_2_before_anything(tmp_path, extra):
    """인자가 규칙과 맞지 않으면 아무 파일도 만들지 않고 종료 코드 2 (실제 설정, --seed는 training.seeds 안이어야 한다)."""
    base = {"--fold": "0", "--seed": "2026", "--model": "B", "--run-group": "g", "--device": "cpu",
            "--runs-dir": str(tmp_path / "runs")}
    rest, i = [], 0
    while i < len(extra):
        if extra[i] in base:
            base[extra[i]] = extra[i + 1]
            i += 2
        else:
            rest.append(extra[i])
            i += 1
    args = [x for kv in base.items() for x in kv] + ["--no-pretrained"] + rest
    assert T.main(args) == T.EXIT_RUN_ERROR
    assert not (tmp_path / "runs").exists()


def test_seed_required_and_must_be_in_config(synth, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        T.main(["--fold", "0", "--model", "A", "--run-group", "g"])
    assert e.value.code == 2
    assert train(synth, tmp_path, "B", "e2", seed=2027) == T.EXIT_RUN_ERROR  # 합성 설정의 seeds는 [2026]
    assert "training.seeds" in capsys.readouterr().err
    assert not (tmp_path / GROUP).exists()


def test_cli_has_no_data_source_option():
    """합성 입력 주입은 run과 main의 키워드 인자뿐이다. 명령행에는 manifest, fold, 캐시, 통계 위치를 바꾸는 옵션이 없다."""
    dests = {a.dest for a in T.build_parser()._actions}
    assert dests == {"help", "fold", "seed", "model", "run_group", "device", "stop_after_epoch", "resume",
                     "allow_commit_change", "smoke_steps", "num_workers", "plans_dir", "runs_dir", "config",
                     "no_pretrained", "record"}
    assert inspect.signature(T.main).parameters["sources"].kind is inspect.Parameter.KEYWORD_ONLY


def test_runs_dir_resolution(cfg, tmp_path, monkeypatch):
    monkeypatch.delenv("RUNS_DIR", raising=False)
    assert T.resolve_runs_dir(cfg) == (REPO / "outputs" / "runs").resolve()
    monkeypatch.setenv("RUNS_DIR", str(tmp_path / "env"))
    assert T.resolve_runs_dir(cfg) == (tmp_path / "env").resolve()
    assert T.resolve_runs_dir(cfg, tmp_path / "cli") == (tmp_path / "cli").resolve()


# ---------- 입력 데이터 오류 ----------
def _tamper(synth, tmp_path, case):
    """(sources, plans_dir, 기대 예외 이름)."""
    s, plans = synth.sources, synth.plans["e2"]
    if case == "plan_missing":
        plans = tmp_path / "empty"
        plans.mkdir()
        return s, plans, "FileNotFoundError"
    if case == "plan_meta_changed":
        plans = tmp_path / "plans"
        shutil.copytree(synth.plans["e2"], plans)
        p = plans / "fold0_seed2026.json"
        m = json.loads(p.read_text(encoding="utf-8"))
        m["note"] += " (changed)"
        p.write_text(json.dumps(m), encoding="utf-8")
        return s, plans, "BatchPlanError"
    if case == "plan_other_epochs":
        return s, synth.plans["e3"], "BatchPlanError"
    if case == "stats_missing":
        return T.DataSources(**{**vars(s), "stats_path": tmp_path / "none.json"}), plans, "FileNotFoundError"
    if case == "stats_fold_missing":
        p = tmp_path / "stats.json"
        d = json.loads(synth.stats_path.read_text(encoding="utf-8"))
        p.write_text(json.dumps({"folds": [f for f in d["folds"] if f["fold_id"] != 0]}), encoding="utf-8")
        return T.DataSources(**{**vars(s), "stats_path": p}), plans, "KeyError"
    if case == "cache_swapped":  # 같은 manifest, 다른 캐시 데이터 (통계의 캐시 sha256과 다르다)
        (tmp_path / "w").mkdir()
        other = SynthWorld(tmp_path / "w", synth.dicts["e2"], seed=1)
        return T.DataSources(**{**vars(s), "cache_dir": other.cache_dir}), plans, "CacheMismatchError"
    if case == "manifest_missing":
        return T.DataSources(**{**vars(s), "manifest_path": tmp_path / "none.csv"}), plans, "FileNotFoundError"
    if case == "soft_missing":
        return T.DataSources(**{**vars(s), "soft_labels_path": tmp_path / "none.csv"}), plans, "FileNotFoundError"
    if case == "soft_bad_sum":  # 첫 clip의 soft label 합이 1이 아니다
        lines = synth.world.soft_labels_path.read_text(encoding="utf-8").splitlines()
        parts = lines[1].split(",")
        lines[1] = ",".join(parts[:2] + ["0.5"] * (len(parts) - 2))
        p = tmp_path / "soft.csv"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return T.DataSources(**{**vars(s), "soft_labels_path": p}), plans, "SoftLabelError"
    raise AssertionError(case)


@pytest.mark.parametrize("case", ["plan_missing", "plan_meta_changed", "plan_other_epochs", "stats_missing",
                                  "stats_fold_missing", "cache_swapped", "manifest_missing", "soft_missing",
                                  "soft_bad_sum"])
def test_data_errors_exit_2_without_training(synth, tmp_path, monkeypatch, capsys, case):
    """입력이 규칙과 맞지 않아 기존 모듈이 내는 예외는 학습과 실행 폴더 없이 종료 코드 2와 예외 이름으로 끝난다."""
    sources, plans, name = _tamper(synth, tmp_path, case)
    monkeypatch.setattr(T, "train_one_epoch", lambda *a, **k: pytest.fail("학습을 시작했다"))
    rc = train(synth, tmp_path / "runs", "B", "e2", plans=plans, sources=sources)
    err = capsys.readouterr().err
    assert rc == T.EXIT_RUN_ERROR, err
    assert name in err and "학습을 시작하지 않는다" in err
    assert not (tmp_path / "runs").exists()


def test_stats_of_other_clip_list_rejected(synth, tmp_path, monkeypatch, capsys):
    """다른 fold(1)의 train 통계를 fold 0 번호로 넣으면(설정, manifest, 캐시 해시는 같다) 통계의 clip 목록 sha256이
    이 fold의 train clip 목록과 달라 학습과 실행 폴더 없이 종료 코드 2로 끝난다."""
    d = json.loads(synth.stats_path.read_text(encoding="utf-8"))
    other = next(f for f in d["folds"] if f["fold_id"] == 1)
    p = tmp_path / "stats.json"
    p.write_text(json.dumps({"folds": [{**other, "fold_id": 0}]}), encoding="utf-8")
    sources = T.DataSources(**{**vars(synth.sources), "stats_path": p})
    monkeypatch.setattr(T, "train_one_epoch", lambda *a, **k: pytest.fail("학습을 시작했다"))
    rc = train(synth, tmp_path / "runs", "B", "e2", sources=sources)
    err = capsys.readouterr().err
    assert rc == T.EXIT_RUN_ERROR, err
    assert "통계의 clip 목록" in err
    assert not (tmp_path / "runs").exists()


def test_unexpected_exception_not_swallowed(synth, tmp_path, monkeypatch):
    def boom(*a, **k):
        raise ZeroDivisionError("예상하지 못한 오류")

    monkeypatch.setattr(T, "load_manifest", boom)
    with pytest.raises(ZeroDivisionError):
        train(synth, tmp_path, "B", "e2")


# ---------- 모델, 손실, 최적화 ----------
def _p2(cfg):
    c = copy.deepcopy(cfg)
    c["input"]["channel_mode"] = "adapter"
    return c


def test_ab_same_initial_backbone_and_classifier(cfg):
    """같은 seed의 A와 B는 backbone과 분류 헤드(P2는 어댑터도) 초기값이 같다 (전역 RNG 상태와 무관). seed가 다르면
    다르다. P2의 backbone과 분류 헤드 초기값은 P1과 같다 (어댑터는 그 뒤에 만든다)."""
    torch.manual_seed(1)
    a = build_model("A", cfg, SEED, pretrained=False)
    torch.manual_seed(999)
    b = build_model("B", cfg, SEED, pretrained=False)
    ha, hb = T.init_hashes(a, "A"), T.init_hashes(b, "B")
    assert ha["backbone_classifier"] == hb["backbone_classifier"] and set(hb) == {"backbone_classifier", "projector"}
    assert set(ha) == {"backbone_classifier"}
    assert T.init_hashes(build_model("A", cfg, 2027, pretrained=False), "A") != ha
    torch.manual_seed(5)
    a2 = T.init_hashes(build_model("A", _p2(cfg), SEED, pretrained=False), "A")
    b2 = T.init_hashes(build_model("B", _p2(cfg), SEED, pretrained=False), "B")
    assert set(a2) == {"backbone_classifier", "adapter"} and set(b2) == {"backbone_classifier", "adapter", "projector"}
    assert a2["adapter"] == b2["adapter"] and a2["backbone_classifier"] == b2["backbone_classifier"]
    assert a2["backbone_classifier"] == ha["backbone_classifier"] and b2["projector"] == hb["projector"]


def _small_batch():
    """1채널 입력 6개(mel 40, 프레임 64), 실제 프레임 수, soft target, VoiceVote 라벨, 화자."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(6, 1, 40, 64, generator=g)
    n_real = torch.tensor([64, 40, 64, 33, 64, 20])
    q = torch.softmax(torch.randn(6, 6, generator=g), dim=1)
    return x, n_real, q, torch.tensor([0, 1, 0, 1, 0, 1]), torch.tensor([1, 1, 2, 2, 3, 3])


def test_losses_and_sac_gradient_path(cfg):
    """A는 soft CE뿐, B는 soft CE + lambda SAC (design.md 4절). hard CE(VoiceVote)는 기록만 하고 gradient가 없다.
    SAC의 gradient는 분류 헤드로 가지 않고 backbone과 projection head로 간다."""
    loss_cfg = cfg["loss"]
    x, nr, q, y, s = _small_batch()
    a = build_model("A", cfg, SEED, pretrained=False)
    out = T.compute_losses(a, "A", x, nr, q, y, None, loss_cfg)
    assert set(out) == {"logits", "ce", "hard_ce", "sac", "total", "sac_stats", "z"}
    assert out["sac"] is None and out["sac_stats"] is None and out["z"] is None and out["total"] is out["ce"]
    assert torch.equal(out["ce"], soft_cross_entropy(out["logits"], q))
    torch.testing.assert_close(out["ce"], -(q * F.log_softmax(out["logits"], dim=1)).sum(1).mean())
    assert not out["hard_ce"].requires_grad
    torch.testing.assert_close(out["hard_ce"], F.cross_entropy(out["logits"].detach(), y))
    with pytest.raises(ValueError):
        T.compute_losses(a, "A", x, nr, q, y, s, loss_cfg)

    b = build_model("B", cfg, SEED, pretrained=False)
    out = T.compute_losses(b, "B", x, nr, q, y, s, loss_cfg)
    ce, sac = out["ce"], out["sac"]
    assert torch.equal(out["total"], ce + loss_cfg["lambda_sac"] * sac)
    sac.backward(retain_graph=True)
    assert all(p.grad is None for p in b.classifier.parameters())
    assert all(p.grad is not None for p in b.projector.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in b.backbone.parameters())
    b.zero_grad(set_to_none=True)
    ce.backward()
    assert all(p.grad is None for p in b.projector.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in b.classifier.parameters())


def test_speaker_id_not_in_forward(cfg):
    """모델에는 x와 n_real만 들어간다. Speaker ID를 바꿔도 logits는 비트 단위로 같고 SAC만 달라진다."""
    x, nr, q, y, s = _small_batch()
    b = build_model("B", cfg, SEED, pretrained=False)
    for m in (b, build_model("A", cfg, SEED, pretrained=False)):
        assert list(inspect.signature(m.forward).parameters) == ["x", "n_real"]
        assert list(inspect.signature(m.forward_features).parameters) == ["x", "n_real"]
    calls = []
    real = b.forward_features
    b.forward_features = lambda *a, **k: calls.append((a, k)) or real(*a, **k)
    out1 = T.compute_losses(b, "B", x, nr, q, y, s, cfg["loss"])
    out2 = T.compute_losses(b, "B", x, nr, q, y, torch.tensor([3, 3, 1, 1, 2, 2]), cfg["loss"])
    out3 = T.compute_losses(b, "B", x, nr, q, y, torch.tensor([1, 1, 1, 2, 2, 2]), cfg["loss"])
    assert torch.equal(out1["logits"], out2["logits"]) and torch.equal(out1["logits"], out3["logits"])
    assert not torch.equal(out1["sac"], out3["sac"])
    assert all(len(a) == 2 and not k and a[0] is x and a[1] is nr for a, k in calls)


@pytest.mark.parametrize("channel_mode", ["replicate", "adapter"])
def test_param_groups_and_weight_decay(cfg, channel_mode):
    """AdamW 그룹 backbone(P2는 어댑터 포함), classifier, projector(B만)의 학습률과 weight decay가 설정과 같다. 파라미터는
    정확히 한 번씩. scheduler는 step 단위 LambdaLR이고 첫 step의 배율은 1 / W다."""
    c = copy.deepcopy(cfg)
    c["input"]["channel_mode"] = channel_mode
    o = c["optimizer"]
    for mt in ("A", "B"):
        model = build_model(mt, c, SEED, pretrained=False)
        opt = T.build_optimizer(model, mt, c)
        assert isinstance(opt, torch.optim.AdamW)
        want = {"backbone": o["lr_backbone"], "classifier": o["lr_heads"]} | (
            {"projector": o["lr_heads"]} if mt == "B" else {})
        assert {g["name"]: g["lr"] for g in opt.param_groups} == want
        assert all(g["weight_decay"] == o["weight_decay"] for g in opt.param_groups)  # BatchNorm, bias도 같다
        assert all(g["betas"] == (0.9, 0.999) and g["eps"] == 1e-8 for g in opt.param_groups)
        ids = [id(p) for g in opt.param_groups for p in g["params"]]
        assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
        backbone = {id(p) for p in opt.param_groups[0]["params"]}
        if channel_mode == "adapter":
            assert {id(p) for p in model.adapter.parameters()} <= backbone
        else:
            assert getattr(model, "adapter", None) is None
        sched = T.build_scheduler(opt, c, 10)
        assert isinstance(sched, torch.optim.lr_scheduler.LambdaLR) and T.schedule_steps(c, 10) == (20, 200)
        assert {g["name"]: g["initial_lr"] for g in opt.param_groups} == want
        assert {g["name"]: g["lr"] for g in opt.param_groups} == pytest.approx({k: v / 20 for k, v in want.items()})


@pytest.mark.parametrize("spe", [1, 2, 189])
def test_lr_factor_key_steps(cfg, spe):
    """warmup cosine 배율 (design.md 5절): W = warmup_epochs x epoch당 step, S = epochs x epoch당 step.
    f(0) = 1 / W, f(W - 1) = f(W) = 1, warmup에서 늘고 그 뒤로 줄며 가운데에서 0.5, 마지막 step은 0에 가깝고 S부터 0."""
    W, S = T.schedule_steps(cfg, spe)
    assert (W, S) == (2 * spe, 20 * spe)

    def f(s):
        return T.lr_factor(s, W, S)

    assert f(0) == 1 / W and f(W - 1) == 1.0 and f(W) == 1.0
    assert all(f(s) < f(s + 1) for s in range(W - 1))
    assert all(f(s) > f(s + 1) for s in range(W, S - 1))
    assert f(W + (S - W) // 2) == pytest.approx(0.5)  # S - W는 짝수다 (18 x spe)
    assert 0 < f(S - 1) < 0.01 and f(S) == 0.0 and f(S + 5) == 0.0
    assert T.lr_factor(0, 0, S) == 1.0  # warmup 0이면 첫 step부터 cosine


def test_group_grad_norms_projector_required(cfg):
    """gradient가 없는 그룹은 건너뛰지만 required(모델 B의 projector)에 gradient가 하나도 없으면 RuntimeError."""
    x, nr, q, y, s = _small_batch()
    model = Tiny("B", SEED)
    opt = T.build_optimizer(model, "B", cfg)
    out = T.compute_losses(model, "B", x, nr, q, y, s, cfg["loss"])
    out["ce"].backward(retain_graph=True)  # SAC가 빠진 backward: projector에 gradient가 없다
    assert set(T.group_grad_norms(opt)) == {"backbone", "classifier", "total"}  # 다른 그룹과 A의 동작은 그대로
    with pytest.raises(RuntimeError, match="projector"):
        T.group_grad_norms(opt, required=("projector",))
    opt.zero_grad(set_to_none=True)
    out["total"].backward()
    assert set(T.group_grad_norms(opt, required=("projector",))) == {"backbone", "classifier", "projector", "total"}


@pytest.mark.parametrize("model_type", ["A", "B"])
def test_b_without_sac_gradient_stops(synth, monkeypatch, model_type):
    """B의 backward에 SAC가 빠져 projector gradient가 없으면 optimizer step 전에 멈춘다. A는 그대로 학습한다."""
    real = T.compute_losses

    def ce_only(*a, **k):
        out = real(*a, **k)
        return {**out, "total": out["ce"]}

    monkeypatch.setattr(T, "compute_losses", ce_only)
    r = _hand_run(synth, Tiny(model_type, SEED), model_type)
    before = _params(r.model)
    if model_type == "A":
        T.train_one_epoch(r, 1, max_steps=1)
        assert not torch.equal(before["classifier.weight"], r.model.classifier.weight)
        return
    with pytest.raises(RuntimeError, match="projector"):
        T.train_one_epoch(r, 1, max_steps=1)
    assert_same(_params(r.model), before)


@pytest.mark.filterwarnings("ignore:Seems like `optimizer.step\\(\\)` has been overridden")
def test_one_step_matches_hand_computation(synth, monkeypatch):
    """B 한 step의 기록(soft CE, hard CE, SAC, total, 학습률 배율, 그룹별 gradient norm), optimizer가 받은 gradient,
    step 뒤 가중치를 따로 계산한 값과 대조한다. 설정 e2x는 lambda 0.3, temperature 0.07이다.
    잡는 것: total 대신 ce로 backward, soft target 대신 VoiceVote 라벨로 CE, SAC temperature 자리에 다른 값(1.0, lambda),
    gradient clipping(optimizer가 받은 gradient가 줄어든다. AdamW 첫 step은 gradient 크기에 거의 무관해서 가중치만으로는
    잡히지 않으므로 step 직전의 gradient를 직접 본다), 첫 step 학습률에 warmup 배율 빠짐."""
    c = synth.dicts["e2x"]
    lam, tau = c["loss"]["lambda_sac"], c["loss"]["temperature"]
    assert len({lam, tau, 1.0}) == 3
    model = LoudTiny("B", SEED)
    ref = copy.deepcopy(model)
    r = _hand_run(synth, model, "B", name="e2x")
    seen, at_step = [], []
    real_losses = T.compute_losses

    def losses_(m, mt, x, nr, q, y, sid, loss_cfg):
        seen.append(tuple(t.clone() for t in (x, nr, q, y, sid)))
        return real_losses(m, mt, x, nr, q, y, sid, loss_cfg)

    real_step = r.optimizer.step  # 학습률 scheduler가 감싼 step

    def step_(*a, **k):
        at_step.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        return real_step(*a, **k)

    monkeypatch.setattr(T, "compute_losses", losses_)
    r.optimizer.step = step_
    summ, rows = T.train_one_epoch(r, 1, max_steps=1)
    assert len(seen) == 1 and len(at_step) == 1

    # 따로 계산: 같은 초기 가중치, 같은 batch(SpecAugment 적용 뒤), soft CE + lambda * SAC(temperature)
    x, nr, q, y, s = seen[0]
    ref.train()
    h = ref.forward_features(x, nr)
    logits = ref.classify(h)
    ce = -(q * F.log_softmax(logits, dim=1)).sum(1).mean()
    sac, _ = speaker_aware_contrastive_loss(ref.project(h), y, s, tau)
    total = ce + lam * sac
    total.backward()
    g_ref = {n: p.grad.detach().clone() for n, p in ref.named_parameters()}
    row = rows[0]
    assert row["ce"] == pytest.approx(ce.item(), rel=1e-6)
    assert row["hard_ce"] == pytest.approx(F.cross_entropy(logits.detach(), y).item(), rel=1e-6)
    assert row["hard_ce"] != pytest.approx(row["ce"], rel=1e-3)
    assert row["sac"] == pytest.approx(sac.item(), rel=1e-6)
    assert row["total"] == pytest.approx(total.item(), rel=1e-6)
    W, S = T.schedule_steps(c, 2)
    assert (W, S) == (2, 4) and row["lr_scale"] == 0.5

    # optimizer가 받은 gradient (모든 파라미터. projector 포함)
    assert set(at_step[0]) == set(g_ref)
    for n, g in g_ref.items():
        torch.testing.assert_close(at_step[0][n], g, rtol=1e-5, atol=1e-7, msg=n)

    def norm(names):
        return float(torch.linalg.vector_norm(torch.cat([g_ref[n].double().reshape(-1) for n in names])))

    groups = {k: [n for n in g_ref if n.startswith(k + ".")] for k in T.GROUP_NAMES}
    want = {k: norm(v) for k, v in groups.items()} | {"total": norm(list(g_ref))}
    assert set(row["_norms"]) == set(want)
    for k, v in want.items():
        assert row["_norms"][k] == pytest.approx(v, rel=1e-5), k
    assert row["grad_norm_total"] == pytest.approx(want["total"], rel=1e-5)
    assert want["total"] > 200.0  # max_norm 200 이하의 clipping이면 optimizer가 받는 gradient가 바뀐다

    # step 뒤 가중치: AdamW 첫 step (bias 보정 뒤 p - lr wd p - lr g / (|g| + eps)), 학습률은 기본값 x f(0) = 기본값 / W
    o = c["optimizer"]
    before = _params(ref)  # ref는 step하지 않았다
    for n, p in model.named_parameters():
        lr = (o["lr_backbone"] if n.startswith("backbone.") else o["lr_heads"]) * T.lr_factor(0, W, S)
        p0, g = before[n].double(), g_ref[n].double()
        want_p = p0 * (1 - lr * o["weight_decay"]) - lr * g / (g.abs() + 1e-8)
        torch.testing.assert_close(p.detach().double(), want_p, rtol=0, atol=2e-7, msg=n)


def test_fp32_only_no_amp():
    """A와 B 모두 FP32다 (design.md 5절). 학습 코드에 autocast와 GradScaler가 없고 AMP용 함수도 없다."""
    src = (REPO / "src" / "train.py").read_text(encoding="utf-8")
    assert "autocast(" not in src and "GradScaler(" not in src and "scaler" not in src
    assert not any(hasattr(T, n) for n in ("amp_flags", "optimizer_step", "_autocast"))


# ---------- 끊지 않은 A, B 실행 (ResNet18) ----------
def test_ab_pair_same_init_and_batch_order(pair):
    ma, mb = meta(pair["A"]), meta(pair["B"])
    assert ma["model"]["init_sha256"]["backbone_classifier"] == mb["model"]["init_sha256"]["backbone_classifier"]
    assert "projector" in mb["model"]["init_sha256"] and "projector" not in ma["model"]["init_sha256"]
    ra, rb = records(pair["A"])[T.STEP_LOG], records(pair["B"])[T.STEP_LOG]
    keys = ("epoch", "step", "batch_size", "batch_clips_sha256", "specaug_sha256", "lr_scale")
    assert [tuple(r[k] for k in keys) for r in ra] == [tuple(r[k] for k in keys) for r in rb]
    assert len(ra) == 4 and len({r["batch_clips_sha256"] for r in ra}) == 4
    assert len({r["specaug_sha256"] for r in ra}) == 4 and all(len(r["specaug_sha256"]) == 64 for r in ra)


def test_check_pair_matching_is_empty(pair):
    assert T.check_pair(pair["A"], pair["B"]) == []


def _mutations():
    out = [(f"identity.{k}", k) for k in T.IDENTITY_KEYS if k != "model_type"]
    return out + [("model_type", "model_type"), ("data_sources", "data_sources"), ("init", "init_sha256"),
                  ("init_adapter", "init_sha256"), ("commit", "code_commit"), ("unknown", "code_commit"),
                  ("dirty", "dirty"), ("packages", "packages"), ("step_hash", "batch_clips_sha256"),
                  ("spec_hash", "specaug_sha256"), ("lr_scale", "lr_scale"), ("end_status", "end_status"),
                  ("failure", "failure"), ("last_epoch", "last_epoch"), ("step_keys", "step_keys")]


def _rewrite_csv(path, fn):
    rows = csv_rows(path)
    fields = list(rows[0])
    rows = fn(rows)
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _pair_records_copy(pair, root):
    """pair의 run_meta, step_log, train_log만 root/A, root/B로 복사한다."""
    d = {}
    for m in "AB":
        d[m] = root / m
        d[m].mkdir()
        for name in (T.RUN_META, T.STEP_LOG, T.TRAIN_LOG):
            shutil.copy(pair[m] / name, d[m] / name)
    return d


@pytest.mark.parametrize("what,key", _mutations())
def test_check_pair_reports_each_mismatch(pair, tmp_path, what, key):
    """대조 항목을 하나 바꿀 때마다 그 항목 하나만 보고한다."""
    d = _pair_records_copy(pair, tmp_path)
    a, b = meta(d["A"]), meta(d["B"])
    if what.startswith("identity."):
        b["identity"][key] = "changed"
    elif what == "model_type":
        a["model_type"] = "B"
    elif what == "data_sources":
        b["data_sources"] = None
    elif what == "init":
        b["model"]["init_sha256"]["backbone_classifier"] = "0" * 64
    elif what == "init_adapter":  # 한쪽만 어댑터가 있다 (P1과 P2를 섞었다)
        b["model"]["init_sha256"]["adapter"] = "0" * 64
    elif what == "commit":
        b["sessions"][0]["code"]["commit"] = "other"
    elif what == "unknown":
        a["sessions"][0]["code"]["commit"] = b["sessions"][0]["code"]["commit"] = "unknown"
    elif what == "dirty":
        b["sessions"][0]["code"]["dirty"] = True
    elif what == "packages":
        b["sessions"][0]["packages"]["torch"] = "0.0"
    elif what == "step_hash":
        _rewrite_csv(d["B"] / T.STEP_LOG, lambda rows: [{**r, "batch_clips_sha256": "0" * 64} if i == 1 else r
                                                        for i, r in enumerate(rows)])
    elif what == "spec_hash":
        _rewrite_csv(d["B"] / T.STEP_LOG, lambda rows: [{**r, "specaug_sha256": "0" * 64} if i == 1 else r
                                                        for i, r in enumerate(rows)])
    elif what == "lr_scale":
        _rewrite_csv(d["B"] / T.STEP_LOG, lambda rows: [{**r, "lr_scale": "0.125"} if i == 1 else r
                                                        for i, r in enumerate(rows)])
    elif what == "end_status":
        b["sessions"][-1]["end"]["status"] = "failed"
    elif what == "failure":
        (d["B"] / T.FAILURE).write_text("{}", encoding="utf-8")
    elif what == "last_epoch":
        _rewrite_csv(d["B"] / T.TRAIN_LOG, lambda rows: rows[:-1])
    elif what == "step_keys":
        _rewrite_csv(d["B"] / T.STEP_LOG, lambda rows: rows[:-1])
    for m, obj in (("A", a), ("B", b)):
        (d[m] / T.RUN_META).write_text(json.dumps(obj), encoding="utf-8")
    out = T.check_pair(d["A"], d["B"])
    assert len(out) == 1 and out[0].startswith(key), out


def test_check_pair_ignores_time_columns(pair, tmp_path):
    """시간 열(TIME_COLUMNS)은 같은 조건으로 다시 돌려도 달라지므로 대조하지 않는다."""
    d = _pair_records_copy(pair, tmp_path)
    _rewrite_csv(d["B"] / T.STEP_LOG, lambda rows: [{**r, "step_seconds": "99"} for r in rows])
    _rewrite_csv(d["B"] / T.TRAIN_LOG, lambda rows: [{**r, "train_seconds": "99", "epoch_seconds": "99"} for r in rows])
    assert T.check_pair(d["A"], d["B"]) == []


@pytest.mark.parametrize("sa,sb,same", [
    ("completed", "nothing_to_do", True), ("nothing_to_do", "completed", True), ("nothing_to_do", "nothing_to_do", True),
    ("stopped_after_epoch", "stopped_after_epoch", True), ("completed", "failed", False),
    ("nothing_to_do", "failed", False), ("completed", "stopped_after_epoch", False), ("completed", None, False),
    ("nothing_to_do", None, False)])
def test_check_pair_end_status_equivalence(pair, tmp_path, sa, sb, same):
    """completed와 nothing_to_do는 둘 다 끝까지 간 실행이라 같다. 한쪽만 그 밖의 상태(종료 기록 없음 포함)면 어긋남."""
    d = _pair_records_copy(pair, tmp_path)
    for m, st in (("A", sa), ("B", sb)):
        mt = meta(d[m])
        if st is None:
            mt["sessions"][-1].pop("end")
        else:
            mt["sessions"][-1]["end"]["status"] = st
        (d[m] / T.RUN_META).write_text(json.dumps(mt), encoding="utf-8")
    out = T.check_pair(d["A"], d["B"])
    assert out == ([] if same else [f"end_status: A {sa!r}, B {sb!r} (마지막 세션의 종료 상태)"])


def test_step_log_batches_follow_plan(pair, synth):
    """step_log의 batch clip sha256이 plan 파일의 그 epoch(번호 - 1), 그 step의 clip 목록과 같다 (plan을 직접 읽는다)."""
    plan = load_batch_plan(synth.plans["e2"], synth.dicts["e2"], synth.world.manifest, synth.world.folds[0], SEED)
    assert plan.epochs == 2 and plan.clip_batches(0) != plan.clip_batches(1)
    for m in "AB":
        rows = records(pair[m])[T.STEP_LOG]
        assert [(int(r["epoch"]), int(r["step"])) for r in rows] == [(1, 1), (1, 2), (2, 1), (2, 2)]
        for r in rows:
            clips = plan.clip_batches(int(r["epoch"]) - 1)[int(r["step"]) - 1]
            assert r["batch_clips_sha256"] == hashlib.sha256(("\n".join(clips) + "\n").encode("utf-8")).hexdigest()
            assert int(r["batch_size"]) == len(clips)


def test_training_uses_first_epochs_of_longer_plan(synth, tmp_path, monkeypatch):
    """plan 파일의 epoch(sampler.plan_epochs 3)가 training.epochs(2)보다 많으면 앞 2 epoch만 쓴다 (design.md 2절. 실제
    설정은 45 epoch plan의 앞 20개). 학습률 일정의 전체 step 수 S도 training.epochs로 정한다 (Tiny A)."""
    use_tiny(monkeypatch)
    c = synth.dicts["e2of3"]
    assert train(synth, tmp_path, "A", "e2of3") == T.EXIT_OK
    d = run_dir(tmp_path, "A")
    plan = load_batch_plan(synth.plans["e2of3"], c, synth.world.manifest, synth.world.folds[0], SEED)
    assert plan.epochs == c["sampler"]["plan_epochs"] == 3 and c["training"]["epochs"] == 2
    rows = records(d)[T.STEP_LOG]
    assert [(int(r["epoch"]), int(r["step"])) for r in rows] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    for r in rows:
        clips = plan.clip_batches(int(r["epoch"]) - 1)[int(r["step"]) - 1]
        assert r["batch_clips_sha256"] == hashlib.sha256(("\n".join(clips) + "\n").encode("utf-8")).hexdigest()
    assert [float(r["lr_scale"]) for r in rows] == pytest.approx([0.5, 1.0, 1.0, 0.5], abs=1e-15)
    mt = meta(d)
    assert (mt["batch_plan"]["epochs_in_file"], mt["batch_plan"]["epochs_used"]) == (3, 2)
    assert (mt["scheduler"]["warmup_steps"], mt["scheduler"]["total_steps"]) == (2, 4)
    assert mt["sessions"][-1]["end"]["status"] == "completed"


def test_p2_adapter_pair_smoke(synth, tmp_path):
    """입력 조건 P2(어댑터): A와 B를 ResNet18(사전학습 없음)로 smoke 1 step씩 돌린다. 어댑터는 backbone 그룹(lr_backbone)에
    들어가고, 초기 어댑터와 backbone, 분류 헤드가 A와 B에서 같으며(backbone과 분류 헤드는 P1과도 같다), 두 smoke 기록의
    대조에 어긋남이 없다."""
    for m in "AB":
        assert train(synth, tmp_path, m, "e2p2", "--smoke-steps", "1") == T.EXIT_OK
    a, b = (run_dir(tmp_path, m) / T.SMOKE_DIR for m in "AB")
    ma, mb = meta(a), meta(b)
    assert ma["config"]["channel_mode"] == mb["config"]["channel_mode"] == ma["model"]["channel_mode"] == "adapter"
    assert ma["model"]["init_sha256"]["adapter"] == mb["model"]["init_sha256"]["adapter"]
    assert T.check_pair(a, b) == []
    p1 = build_model("A", synth.dicts["e2"], SEED, pretrained=False)
    assert ma["model"]["init_sha256"]["backbone_classifier"] == T.init_hashes(p1, "A")["backbone_classifier"]
    n_p1 = sum(p.numel() for p in p1.backbone.parameters())
    n_adapter = sum(p.numel() for p in build_model("A", synth.dicts["e2p2"], SEED, pretrained=False).adapter.parameters())
    groups = {g["name"]: g for g in ma["optimizer"]["param_groups"]}
    assert n_adapter == 3 * 1 * 3 * 3 + 3 and groups["backbone"]["n_params"] == n_p1 + n_adapter
    assert groups["backbone"]["base_lr"] == synth.dicts["e2p2"]["optimizer"]["lr_backbone"]


def test_loss_records(pair, synth):
    """A의 total은 soft CE이고 SAC와 진단 열이 비어 있다. B의 total은 soft CE + lambda SAC다 (기록된 값 기준).
    hard CE(VoiceVote)는 둘 다 기록한다. 합성 fold 0의 val 화자는 1명이라 val 진단 batch를 만들 수 없고(design.md 7절은
    기록 전용이다) 그 이유가 run_meta에 남으며 val 진단 열은 비어 있다."""
    lam = synth.dicts["e2"]["loss"]["lambda_sac"]
    ra, rb = records(pair["A"]), records(pair["B"])
    sac_cols = ("sac", "valid_anchor_fraction", "mean_positive_count", "mean_negative_count", "sac_saturated_fraction",
                "pos_cos_mean", "neg_cos_mean")
    for r in ra[T.STEP_LOG]:
        assert r["total"] == r["ce"] and r["hard_ce"] != "" and all(r[c] == "" for c in sac_cols)
    for r in rb[T.STEP_LOG]:
        assert math.isclose(float(r["total"]), float(r["ce"]) + lam * float(r["sac"]), rel_tol=1e-6)
        assert float(r["valid_anchor_fraction"]) == 1.0 and r["hard_ce"] != ""
        assert all(r[c] != "" for c in sac_cols)
    tl_cols = ("train_sac_mean", "lambda_sac_over_ce", "lr_projector", "grad_norm_projector_mean",
               "valid_anchor_fraction_mean", "mean_positive_count", "train_sac_saturated_fraction",
               "train_pos_cos_mean")
    val_diag = ("val_diag_sac_mean", "val_diag_saturated_fraction", "val_diag_pos_cos_mean", "val_diag_neg_cos_mean")
    for r in ra[T.TRAIN_LOG]:
        assert all(r[c] == "" for c in tl_cols + val_diag) and r["train_total_mean"] == r["train_ce_mean"]
    for r in rb[T.TRAIN_LOG]:
        assert math.isclose(float(r["lambda_sac_over_ce"]),
                            lam * float(r["train_sac_mean"]) / float(r["train_ce_mean"]), rel_tol=1e-12)
        assert all(r[c] != "" for c in tl_cols) and all(r[c] == "" for c in val_diag)
    for m in "AB":
        vd = meta(pair[m])["val_diagnostic_batches"]
        assert vd["sha256"] is None and vd["reason"] and meta(pair[m])["identity"]["val_diag_batches_sha256"] is None
        assert all(v["val_diag"] is None for v in records(pair[m])[T.VAL_LOG])


def test_lr_columns_and_scheduler_state(pair, synth):
    """step마다 배율 f(s)로 학습률을 바꾼다 (W 2, S 4: 0.5, 1, 1, 0.5). train_log의 학습률 열은 그 epoch 첫 step의 값이다.
    scheduler의 지난 step 수는 global_step과 같고 마지막 step 뒤 학습률은 0이다."""
    c = synth.dicts["e2"]
    o = c["optimizer"]
    W, S = T.schedule_steps(c, 2)
    assert (W, S) == (2, 4)
    for m in "AB":
        rec = records(pair[m])
        assert [float(r["lr_scale"]) for r in rec[T.STEP_LOG]] == [T.lr_factor(s, W, S) for s in range(S)] \
            == pytest.approx([0.5, 1.0, 1.0, 0.5], abs=1e-15)
        for e, r in enumerate(rec[T.TRAIN_LOG]):
            f = T.lr_factor(2 * e, W, S)
            assert math.isclose(float(r["lr_backbone"]), o["lr_backbone"] * f, rel_tol=1e-12)
            assert math.isclose(float(r["lr_classifier"]), o["lr_heads"] * f, rel_tol=1e-12)
            assert r["lr_projector"] == ("" if m == "A" else r["lr_classifier"])
        last = ckpt(pair[m], T.LAST)
        st = last["scheduler_state"]
        assert st["last_epoch"] == last["global_step"] == S and st["_step_count"] == S + 1
        assert all(g["lr"] == 0.0 for g in last["optimizer_state"]["param_groups"])


def test_run_records_complete(pair, synth):
    """실행 기록에 필요한 항목이 모두 있고 config 사본이 원본과 바이트 단위로 같다."""
    c = synth.dicts["e2"]
    plan_json = (synth.plans["e2"] / "fold0_seed2026.json").read_bytes()
    for m in "AB":
        d = pair[m]
        assert (d / T.CONFIG_COPY).read_bytes() == synth.cfg["e2"].read_bytes()
        names = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
        assert names == {T.CONFIG_COPY, T.RUN_META, T.TRAIN_LOG, T.STEP_LOG, T.VAL_LOG, "checkpoints/last.pt",
                         "checkpoints/best.pt"}
        mt = meta(d)
        assert set(mt) == {"format", "note", "fold_id", "seed", "model_type", "run_group", "mode", "started_at", "argv",
                           "args", "code", "device", "packages", "identity", "config", "data", "norm_stats",
                           "batch_plan", "val_diagnostic_batches", "model", "optimizer", "scheduler", "loss", "augment",
                           "training", "diagnostics", "determinism", "class_mapping", "external", "data_sources",
                           "sessions"}
        assert (mt["fold_id"], mt["seed"], mt["model_type"], mt["run_group"]) == (0, SEED, m, GROUP)
        assert set(mt["identity"]) == set(T.IDENTITY_KEYS)
        assert mt["config"]["sha256"] == sha256_bytes(synth.cfg["e2"].read_bytes())
        assert mt["config"]["feature_config_sha256"] == FEATURE_HASH and mt["config"]["channel_mode"] == "replicate"
        soft_sha = sha256_bytes(synth.world.soft_labels_path.read_bytes())
        assert mt["data"]["soft_labels_sha256"] == mt["identity"]["soft_labels_sha256"] == soft_sha
        assert mt["batch_plan"]["meta_sha256"] == sha256_bytes(plan_json)
        assert mt["batch_plan"]["data_sha256"] == json.loads(plan_json)["data"]["sha256"] \
            == mt["identity"]["plan_data_sha256"]
        assert mt["batch_plan"]["seed"] == SEED and mt["batch_plan"]["steps_per_epoch"] == 2
        assert (mt["batch_plan"]["epochs_in_file"], mt["batch_plan"]["epochs_used"]) == (2, 2)
        assert {"python", "torch", "torchvision", "numpy", "cuda", "cudnn"} <= set(mt["packages"])
        assert mt["code"] == {"commit": "test-commit", "source": "env", "dirty": None, "status_lines": None,
                              "n_status_lines": None}
        assert mt["model"]["pretrained"] is False and mt["model"]["weights"] is None
        assert mt["determinism"]["cudnn_deterministic"] is True and mt["determinism"]["cudnn_benchmark"] is False
        assert mt["training"] == {"epochs": 2, "precision": "float32", "checkpoint_metric": "val_macro_f1",
                                  "eval_batch_size": 64, "num_workers": 0}
        sc = mt["scheduler"]
        assert (sc["name"], sc["warmup_epochs"], sc["warmup_steps"], sc["total_steps"], sc["steps_per_epoch"]) == \
            ("warmup_cosine", 1, 2, 4, 2)
        assert mt["augment"] == c["augment"] and mt["diagnostics"] == c["diagnostics"]
        assert mt["external"] == {"container_image": "img:1"}
        assert mt["data_sources"] == synth.sources.record()
        assert mt["norm_stats"]["mean"] == mt["identity"]["norm_mean"]
        groups = {g["name"]: g for g in mt["optimizer"]["param_groups"]}
        # run_meta는 학습 전에 쓴다. lr은 첫 step의 값(기본값 x f(0) = 기본값 / 2), base_lr은 설정 값이다
        assert groups["backbone"]["base_lr"] == c["optimizer"]["lr_backbone"]
        assert groups["backbone"]["lr"] == c["optimizer"]["lr_backbone"] / 2
        assert groups["classifier"]["base_lr"] == c["optimizer"]["lr_heads"]
        assert all(g["weight_decay"] == c["optimizer"]["weight_decay"] for g in groups.values())
        assert [s["end"]["status"] for s in mt["sessions"]] == ["completed"]
        with open(d / T.TRAIN_LOG, newline="", encoding="utf-8") as fp:
            head = next(csv.reader(fp))
        assert tuple(head) == T.train_log_columns(c["labels"]["class_names"])
        with open(d / T.STEP_LOG, newline="", encoding="utf-8") as fp:
            assert tuple(next(csv.reader(fp))) == T.STEP_LOG_COLUMNS
        rows = csv_rows(d / T.TRAIN_LOG)
        assert [r["epoch"] for r in rows] == ["1", "2"] and all(r["steps"] == "2" for r in rows)
        assert all(r["peak_vram_mb"] == "" and r["peak_vram_reserved_mb"] == "" for r in rows)  # CPU
        vm = records(d)[T.VAL_LOG]
        assert [v["epoch"] for v in vm] == [1, 2]
        for v in vm:
            assert {"confusion_matrix", "per_class", "macro_f1", "uar", "accuracy", "val_ce", "val_soft_ce", "is_best",
                    "val_diag"} <= set(v)
            assert sum(map(sum, v["confusion_matrix"])) == 6  # val 화자 1명의 clip 6개 전체


def test_checkpoints_load_weights_only(pair, synth):
    """last.pt와 best.pt는 torch.load(weights_only=True)로 읽힌다 (config, class_mapping, rng_state 포함)."""
    for m in "AB":
        last = torch.load(pair[m] / "checkpoints" / "last.pt", map_location="cpu", weights_only=True)
        best = torch.load(pair[m] / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
        assert last["config"] == synth.dicts["e2"] and best["config"] == synth.dicts["e2"]
        assert last["class_mapping"] == T.class_mapping(synth.dicts["e2"])
        assert {"python", "numpy", "torch_cpu"} <= set(last["rng_state"])
        for k in ("fold_id", "seed", "model_type", "epoch", "global_step", "model_state", "optimizer_state",
                  "scheduler_state", "best_val_metric", "best_epoch", "batch_plan_seed", "identity", "code_commit"):
            assert k in last, k
        assert last["kind"] == "last" and last["epoch"] == 2 and last["identity"] == meta(pair[m])["identity"]
        assert "scaler_state" not in last
        assert best["kind"] == "best" and best["epoch"] == last["best_epoch"] and "optimizer_state" not in best
        assert set(best) == set(T.BEST_KEYS) | {"kind"}
        assert best["val_metrics"]["epoch"] == best["epoch"]


def test_resume_bitwise_equal(pair, synth, tmp_path):
    """1 epoch에서 멈췄다 --resume으로 이은 실행이 끊지 않은 실행과 비트 단위로 같다 (ResNet18 B, CPU)."""
    assert train(synth, tmp_path, "B", "e2", "--stop-after-epoch", "1", "--record", "container_image=img:1") == 0
    d = run_dir(tmp_path, "B")
    assert ckpt(d, T.LAST)["epoch"] == 1
    assert ckpt(d, T.LAST)["scheduler_state"]["last_epoch"] == ckpt(d, T.LAST)["global_step"] == 2
    assert train(synth, tmp_path, "B", "e2", "--resume") == 0
    assert_same(ckpt(d, T.LAST), ckpt(pair["B"], T.LAST))  # 가중치, optimizer, scheduler, RNG, 지표 전부
    assert_same(ckpt(d, T.BEST), ckpt(pair["B"], T.BEST))
    assert records(d) == records(pair["B"])  # 학습률 열 포함 (시간과 VRAM 열만 뺀다)
    sessions = meta(d)["sessions"]
    assert [(s["start_epoch"], s["end"]["status"], s["end"]["last_epoch"]) for s in sessions] == \
        [(0, "stopped_after_epoch", 1), (1, "completed", 2)]
    # 이미 끝난 실행을 다시 resume하면 학습하지 않고 정상 종료한다
    before = snapshot_files(d)
    assert train(synth, tmp_path, "B", "e2", "--resume") == 0
    after = snapshot_files(d)
    assert {k: v for k, v in after.items() if k != T.RUN_META} == {k: v for k, v in before.items() if k != T.RUN_META}
    assert meta(d)["sessions"][-1]["end"]["status"] == "nothing_to_do"
    # 체크포인트보다 앞의 epoch에서 멈추라는 resume은 거부한다 (세션 기록도 남기지 않는다)
    n = len(meta(d)["sessions"])
    assert train(synth, tmp_path, "B", "e2", "--resume", "--stop-after-epoch", "1") == T.EXIT_RUN_ERROR
    assert len(meta(d)["sessions"]) == n


def test_existing_records_not_overwritten(pair, synth, tmp_path):
    runs = tmp_path / "runs"
    shutil.copytree(pair["B"], run_dir(runs, "B"))
    before = snapshot_files(run_dir(runs, "B"))
    assert train(synth, runs, "B", "e2") == T.EXIT_RUN_ERROR
    assert snapshot_files(run_dir(runs, "B")) == before


def test_resume_rejects_mismatch(pair, synth, tmp_path, monkeypatch, capsys):
    """체크포인트와 설정, model, 커밋이 다르면 resume하지 않는다. 커밋은 --allow-commit-change로만 넘어가고 기록된다."""
    runs = tmp_path / "runs"
    shutil.copytree(pair["B"], run_dir(runs, "B"))
    # 설정이 다르다 (lr만 바꾼 사본)
    c = copy.deepcopy(synth.dicts["e2"])
    c["optimizer"]["lr_heads"] = 2e-3
    other = tmp_path / "other.yaml"
    other.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    a = argv(synth, runs, "B", "e2", "--resume")
    a[a.index("--config") + 1] = str(other)
    assert T.main(a, sources=synth.sources) == T.EXIT_RUN_ERROR
    assert "config_sha256" in capsys.readouterr().err
    # B의 체크포인트를 A로 이으려 한다
    shutil.copytree(run_dir(runs, "B"), run_dir(runs, "A"))
    assert train(synth, runs, "A", "e2", "--resume") == T.EXIT_RUN_ERROR
    assert "model_type" in capsys.readouterr().err
    # 코드 커밋이 다르다
    before = snapshot_files(run_dir(runs, "B"))
    monkeypatch.setenv(T.COMMIT_ENV, "new-commit")
    assert train(synth, runs, "B", "e2", "--resume") == T.EXIT_RUN_ERROR
    assert "--allow-commit-change" in capsys.readouterr().err
    assert snapshot_files(run_dir(runs, "B")) == before
    assert train(synth, runs, "B", "e2", "--resume", "--allow-commit-change") == T.EXIT_OK
    s = meta(run_dir(runs, "B"))["sessions"][-1]
    assert s["commit_change"] == ["test-commit", "new-commit"] and s["code"]["commit"] == "new-commit"


@pytest.mark.parametrize("key", T.IDENTITY_KEYS)
def test_check_resume_identity_each_key(pair, key):
    ck = ckpt(pair["B"], T.LAST)
    identity = dict(ck["identity"])
    code = {"commit": ck["code_commit"]}
    assert T.check_resume_identity(ck, identity, code, False) is None
    identity[key] = "changed"
    with pytest.raises(T.RunError, match=key):
        T.check_resume_identity(ck, identity, code, False)


def test_check_resume_identity_kind_and_commit(pair):
    ck = ckpt(pair["B"], T.LAST)
    with pytest.raises(T.RunError):
        T.check_resume_identity(ckpt(pair["B"], T.BEST), ck["identity"], {"commit": ck["code_commit"]}, False)
    with pytest.raises(T.RunError):
        T.check_resume_identity(ck, ck["identity"], {"commit": "x"}, False)
    assert T.check_resume_identity(ck, ck["identity"], {"commit": "x"}, True) == (ck["code_commit"], "x")


# ---------- 평가가 학습 상태를 바꾸지 않는다 ----------
def _hand_run(synth, model, model_type, name="e2"):
    c = synth.dicts[name]
    data = synth.data(name)
    opt = T.build_optimizer(model, model_type, c)
    sched = T.build_scheduler(opt, c, data.plan.steps_per_epoch)
    args = SimpleNamespace(model=model_type, seed=SEED, fold=0, run_group=GROUP)
    return T.Run(c, args, CPU, data, model, opt, sched)


def test_evaluate_leaves_training_state(synth, cfg):
    """val 평가는 BatchNorm running 통계, 파라미터, gradient, optimizer 상태, 전역 RNG를 바꾸지 않는다 (ResNet18 B)."""
    model = build_model("B", synth.dicts["e2"], SEED, pretrained=False)
    r = _hand_run(synth, model, "B")
    T.train_one_epoch(r, 1, max_steps=1)
    state = copy.deepcopy(model.state_dict())
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    opt_state = copy.deepcopy(r.optimizer.state_dict())
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    assert any("running_mean" in k for k in state) and grads
    out = T.evaluate(r, 1)
    assert 0.0 <= out["val_macro_f1"] <= 1.0 and math.isfinite(out["val_soft_ce"])
    assert_same(model.state_dict(), state)
    assert_same({n: p.grad for n, p in model.named_parameters() if p.grad is not None}, grads)
    assert_same(r.optimizer.state_dict(), opt_state)
    assert random.getstate() == rng[0] and torch.equal(torch.get_rng_state(), rng[2])
    assert all(np.array_equal(x, y) for x, y in zip(np.random.get_state(), rng[1]))
    # 다음 epoch는 train 모드로 돈다
    seen = []
    bn = next(m for m in model.backbone.modules() if isinstance(m, nn.BatchNorm2d))
    bn.register_forward_pre_hook(lambda mod, inp: seen.append(mod.training))
    T.train_one_epoch(r, 2, max_steps=1)
    assert seen == [True]


def test_val_records_match_checkpoint_recomputed(synth, tmp_path, monkeypatch):
    """val 6개를 batch 4, 2로 나눠 평가한 기록(val_metrics.jsonl, train_log, 체크포인트의 val_metrics)이 체크포인트를
    다시 읽어 val 전체를 한 번에 예측하고 scikit-learn으로 계산한 값과 같다 (Tiny B, e2x).
    잡는 것: val_macro_f1에 accuracy를 넣음, 예측을 argmin으로, val의 첫 batch나 마지막 batch만 씀, val에 SpecAugment,
    soft CE와 hard CE를 바꿔 씀."""
    use_tiny(monkeypatch)
    assert train(synth, tmp_path, "B", "e2x") == T.EXIT_OK
    d = run_dir(tmp_path, "B")
    data = synth.data("e2x")
    assert len(data.val_ds) == 6 and synth.dicts["e2x"]["runtime"]["eval_batch_size"] == 4  # batch 2개
    batch = next(iter(DataLoader(data.val_ds, batch_size=len(data.val_ds), shuffle=False)))
    x, nr, q, y = batch["x"], batch["n_real"], batch["soft"], batch["label"]
    vm = [json.loads(ln) for ln in (d / T.VAL_LOG).read_text(encoding="utf-8").splitlines()]
    tl = csv_rows(d / T.TRAIN_LOG)
    labels = list(range(6))
    checked = set()
    for name in (T.LAST, T.BEST):
        ck = ckpt(d, name)
        e = ck["epoch"]
        m = Tiny("B", SEED)
        m.load_state_dict(ck["model_state"])
        m.eval()
        with torch.no_grad():
            logits = m.classify(m.forward_features(x, nr))
        pred = logits.argmax(1).numpy()
        want = {"macro_f1": skm.f1_score(y, pred, labels=labels, average="macro", zero_division=0),
                "accuracy": skm.accuracy_score(y, pred), "uar": skm.balanced_accuracy_score(y, pred),
                "val_ce": float(F.cross_entropy(logits.double(), y)),
                "val_soft_ce": float(-(q.double() * F.log_softmax(logits.double(), dim=1)).sum(1).mean()),
                "cm": skm.confusion_matrix(y, pred, labels=labels).tolist()}
        assert want["macro_f1"] != pytest.approx(want["accuracy"])  # 같으면 accuracy를 넣는 변이를 구분하지 못한다
        line = vm[e - 1]
        assert line["epoch"] == e and line["checkpoint_metric"] == "val_macro_f1"
        for rec in (line, ck["val_metrics"]):
            assert rec["value"] == pytest.approx(want["macro_f1"], abs=1e-12)
            assert rec["macro_f1"] == pytest.approx(want["macro_f1"], abs=1e-12)
            assert rec["accuracy"] == pytest.approx(want["accuracy"], abs=1e-12)
            assert rec["uar"] == pytest.approx(want["uar"], abs=1e-12)
            assert rec["val_ce"] == pytest.approx(want["val_ce"], rel=1e-5)
            assert rec["val_soft_ce"] == pytest.approx(want["val_soft_ce"], rel=1e-5)
            assert rec["confusion_matrix"] == want["cm"] and rec["n"] == 6
        row = tl[e - 1]
        assert int(row["epoch"]) == e
        assert float(row["val_macro_f1"]) == pytest.approx(want["macro_f1"], abs=1e-12)
        assert float(row["val_accuracy"]) == pytest.approx(want["accuracy"], abs=1e-12)
        assert float(row["val_ce"]) == pytest.approx(want["val_ce"], rel=1e-5)
        assert float(row["val_soft_ce"]) == pytest.approx(want["val_soft_ce"], rel=1e-5)
        if name == T.BEST:
            assert ck["best_val_metric"] == pytest.approx(want["macro_f1"], abs=1e-12)
        checked.add(e)
    assert 2 in checked


# ---------- 끊긴 지점마다 resume (Tiny) ----------
SCRIPTS = {"up": {1: 0.3, 2: 0.5, 3: 0.5}, "tie": {1: 0.5, 2: 0.5, 3: 0.5}}


@pytest.fixture(scope="module")
def crash_ref(synth, tmp_path_factory):
    """끊지 않은 Tiny B 2 epoch 실행 (val Macro-F1 각본마다)."""
    out = {}
    for name, script in SCRIPTS.items():
        runs = tmp_path_factory.mktemp(f"ref_{name}")
        with pytest.MonkeyPatch.context() as mp:
            fix_commit(mp)
            use_tiny(mp)
            use_script(mp, script)
            assert train(synth, runs, "B", "e2") == 0
        out[name] = run_dir(runs, "B")
    return out


def inject_crash(mp, point, epoch=2, steps_per_epoch=2):
    """기록 하나를 쓴 바로 뒤(또는 쓰는 도중, 또는 학습 step 도중)에 프로세스가 죽은 것처럼 Crash를 낸다."""
    targets = {"step_log": T.STEP_LOG, "torn_step_log": T.STEP_LOG, "train_log": T.TRAIN_LOG,
               "val_metrics": T.VAL_LOG, "torn_val_metrics": T.VAL_LOG, "last": T.LAST, "best": T.BEST}
    target, torn = targets.get(point), point.startswith("torn_")
    real_csv, real_jsonl, real_save, real_losses = T.append_csv, T.append_jsonl, T.save_checkpoint, T.compute_losses

    def tear(path):  # 마지막 줄의 끝 몇 바이트(줄바꿈 포함)가 쓰이지 않았다
        path.write_bytes(path.read_bytes()[:-5])

    def csv_(path, columns, rows):
        real_csv(path, columns, rows)
        if path.name == target and rows[0]["epoch"] == epoch:
            if torn:
                tear(path)
            raise Crash(point)

    def jsonl_(path, objs):
        real_jsonl(path, objs)
        if path.name == target and objs[0]["epoch"] == epoch:
            if torn:
                tear(path)
            raise Crash(point)

    def save_(obj, path):
        real_save(obj, path)
        if path.name == target and obj["epoch"] == epoch:
            raise Crash(point)

    n = [0]

    def losses_(*a, **k):  # mid_epoch: epoch의 step 1을 마치고 step 2의 forward 전에 죽었다
        n[0] += 1
        if point == "mid_epoch" and n[0] == steps_per_epoch * (epoch - 1) + 2:
            raise Crash(point)
        return real_losses(*a, **k)

    mp.setattr(T, "append_csv", csv_)
    mp.setattr(T, "append_jsonl", jsonl_)
    mp.setattr(T, "save_checkpoint", save_)
    mp.setattr(T, "compute_losses", losses_)


@pytest.mark.parametrize("point,script", [
    ("mid_epoch", "up"), ("step_log", "up"), ("torn_step_log", "up"), ("train_log", "up"), ("val_metrics", "up"),
    ("torn_val_metrics", "up"), ("last", "up"), ("last", "tie"), ("best", "up")])
def test_resume_after_crash(synth, crash_ref, tmp_path, monkeypatch, point, script):
    """epoch 2의 각 기록 지점 바로 뒤에 죽은 실행을 --resume하면 기록, last.pt, best.pt가 끊지 않은 실행과 같다."""
    use_tiny(monkeypatch)
    use_script(monkeypatch, SCRIPTS[script])
    with monkeypatch.context() as m:
        inject_crash(m, point)
        with pytest.raises(Crash):
            train(synth, tmp_path, "B", "e2")
    d, ref = run_dir(tmp_path, "B"), crash_ref[script]
    assert train(synth, tmp_path, "B", "e2", "--resume") == T.EXIT_OK
    assert records(d) == records(ref)
    assert_same(ckpt(d, T.LAST), ckpt(ref, T.LAST))
    assert_same(ckpt(d, T.BEST), ckpt(ref, T.BEST))
    sessions = meta(d)["sessions"]
    assert len(sessions) == 2 and "end" not in sessions[0]
    done = point in ("last", "best")
    assert sessions[1]["end"]["status"] == ("nothing_to_do" if done else "completed")
    assert (sessions[1]["best_regenerated"] is not None) == (point == "last" and script == "up")
    if point.startswith("torn_"):
        name = T.STEP_LOG if point == "torn_step_log" else T.VAL_LOG
        assert sessions[1]["dropped_log_rows"][name] >= 1


def test_resume_keeps_best_when_val_drops(synth, tmp_path, monkeypatch):
    """resume 뒤 첫 epoch의 val이 이전 best보다 낮으면 best를 바꾸지 않는다. 끊지 않은 실행과 기록, last.pt, best.pt가
    같다 (Tiny B, 3 epoch, val Macro-F1 각본 0.5, 0.3, 0.4. resume에서 best 값과 epoch를 되살리지 않으면 드러난다)."""
    use_tiny(monkeypatch)
    use_script(monkeypatch, {1: 0.5, 2: 0.3, 3: 0.4})
    assert train(synth, tmp_path / "ref", "B", "e3") == T.EXIT_OK
    assert train(synth, tmp_path / "cut", "B", "e3", "--stop-after-epoch", "1") == T.EXIT_OK
    assert train(synth, tmp_path / "cut", "B", "e3", "--resume") == T.EXIT_OK
    d, ref = run_dir(tmp_path / "cut", "B"), run_dir(tmp_path / "ref", "B")
    assert [r["is_best"] for r in records(d)[T.TRAIN_LOG]] == ["1", "0", "0"]
    best, last = ckpt(d, T.BEST), ckpt(d, T.LAST)
    assert best["epoch"] == 1 and best["best_val_metric"] == 0.5
    assert (last["epoch"], last["best_epoch"], last["best_val_metric"]) == (3, 1, 0.5)
    assert records(d) == records(ref)
    assert_same(last, ckpt(ref, T.LAST))
    assert_same(best, ckpt(ref, T.BEST))


def test_crash_before_first_checkpoint_cannot_resume(synth, tmp_path, monkeypatch, capsys):
    use_tiny(monkeypatch)
    with monkeypatch.context() as m:
        inject_crash(m, "val_metrics", epoch=1)
        with pytest.raises(Crash):
            train(synth, tmp_path, "B", "e2")
    assert train(synth, tmp_path, "B", "e2", "--resume") == T.EXIT_RUN_ERROR
    assert "처음부터" in capsys.readouterr().err
    assert train(synth, tmp_path, "B", "e2") == T.EXIT_RUN_ERROR  # 덮어쓰지도 않는다


# ---------- best 규칙, 학습률, scheduler (Tiny, 3 epoch) ----------
@pytest.mark.parametrize("script,best", [((0.3, 0.5, 0.5), 2), ((0.5, 0.4, 0.5), 1), ((0.2, 0.2, 0.3), 3)])
def test_best_only_when_strictly_greater(synth, tmp_path, monkeypatch, script, best):
    """best는 val Macro-F1이 지금까지의 최고보다 엄격히 클 때만 바뀐다 (동률이면 앞 epoch, design.md 6절). step s의
    학습률은 기본값 x f(s)이고(W 2, S 6) scheduler는 생성자의 첫 step 뒤 optimizer step마다 한 번 step한다.
    train_log의 학습률 열은 그 epoch 첫 step의 값이다."""
    use_tiny(monkeypatch)
    use_script(monkeypatch, dict(enumerate(script, start=1)))
    saved, lrs, sched_calls = {}, [], []
    real_save, real_norms, real_sched_step = T.save_checkpoint, T.group_grad_norms, T.LambdaLR.step

    def save_(obj, path):
        if path.name == T.LAST:
            saved[obj["epoch"]] = copy.deepcopy(obj["model_state"])
        real_save(obj, path)

    def norms_(opt, required=()):  # backward 뒤, optimizer step 직전
        lrs.append(tuple(g["lr"] for g in opt.param_groups))
        return real_norms(opt, required)

    def sched_step(self, *a, **k):
        sched_calls.append(len(lrs))
        return real_sched_step(self, *a, **k)

    monkeypatch.setattr(T, "save_checkpoint", save_)
    monkeypatch.setattr(T, "group_grad_norms", norms_)
    monkeypatch.setattr(T.LambdaLR, "step", sched_step)
    assert train(synth, tmp_path, "B", "e3") == 0
    d = run_dir(tmp_path, "B")
    tl = records(d)[T.TRAIN_LOG]
    want, top = [], -math.inf
    for v in script:
        want.append("1" if v > top else "0")
        top = max(top, v)
    assert [r["is_best"] for r in tl] == want
    assert [v["is_best"] for v in records(d)[T.VAL_LOG]] == [x == "1" for x in want]
    b = ckpt(d, T.BEST)
    assert b["epoch"] == best and b["best_val_metric"] == script[best - 1]
    assert ckpt(d, T.LAST)["best_epoch"] == best
    assert_same(b["model_state"], saved[best])
    c = synth.dicts["e3"]
    o = c["optimizer"]
    W, S = T.schedule_steps(c, 2)
    assert (W, S) == (2, 6) and sched_calls == list(range(S + 1)) and len(lrs) == S
    for s_, got in enumerate(lrs):
        f = T.lr_factor(s_, W, S)
        assert got == pytest.approx((o["lr_backbone"] * f, o["lr_heads"] * f, o["lr_heads"] * f), rel=1e-12)
    for e, r in enumerate(tl):
        assert (float(r["lr_backbone"]), float(r["lr_classifier"]), float(r["lr_projector"])) == lrs[2 * e]
    assert [float(r["lr_scale"]) for r in records(d)[T.STEP_LOG]] == [T.lr_factor(s_, W, S) for s_ in range(S)]


# ---------- 유한하지 않은 값 (Tiny) ----------
def _nan_at(mp, which, at_call):
    real = T.compute_losses
    n = [0]

    def f(*a, **k):
        out = dict(real(*a, **k))
        n[0] += 1
        if n[0] == at_call:
            nan = torch.tensor(float("nan"))
            if which == "ce":
                out["ce"], out["total"] = out["ce"] + nan, out["total"] + nan
            elif which == "sac":
                out["sac"], out["total"] = out["sac"] + nan, out["total"] + nan
            elif which == "total":
                out["total"] = out["total"] + nan
            elif which == "grad":
                out["logits"].register_hook(lambda g: g * nan)
        return out

    mp.setattr(T, "compute_losses", f)


@pytest.mark.parametrize("model,which,where", [("B", "ce", "loss"), ("B", "sac", "loss"), ("B", "total", "loss"),
                                               ("A", "ce", "loss"), ("B", "grad", "gradient norm")])
def test_nonfinite_stops_with_records(synth, tmp_path, monkeypatch, capsys, model, which, where):
    """loss나 gradient norm이 유한하지 않으면 epoch 2 step 1에서 멈춘다 (값을 바꾸거나 step을 건너뛰지 않는다). step_log,
    failure.json, run_meta의 세션 종료 상태가 남고, failure.json이 있으면 resume을 거부한다."""
    use_tiny(monkeypatch)
    _nan_at(monkeypatch, which, at_call=3)
    assert train(synth, tmp_path, model, "e2") == T.EXIT_NONFINITE
    d = run_dir(tmp_path, model)
    fail = json.loads((d / T.FAILURE).read_text(encoding="utf-8"))
    assert (fail["epoch"], fail["step"], fail["global_step"], fail["where"]) == (2, 1, 3, where)
    assert any(v == "nan" for v in fail["values"].values())
    rec = records(d)
    assert [(r["epoch"], r["step"]) for r in rec[T.STEP_LOG]] == [("1", "1"), ("1", "2"), ("2", "1")]
    bad = rec[T.STEP_LOG][-1]
    assert (bad["grad_norm_total"] == "nan") if which == "grad" else (bad["total"] == "nan")
    assert [r["epoch"] for r in rec[T.TRAIN_LOG]] == ["1"] and [v["epoch"] for v in rec[T.VAL_LOG]] == [1]
    assert ckpt(d, T.LAST)["epoch"] == 1
    end = meta(d)["sessions"][-1]["end"]
    assert (end["status"], end["last_epoch"]) == ("failed", 1)
    capsys.readouterr()
    assert train(synth, tmp_path, model, "e2", "--resume") == T.EXIT_RUN_ERROR
    assert T.FAILURE in capsys.readouterr().err


@pytest.mark.parametrize("case", ["nan_logits", "inf_ce"])
def test_nonfinite_val_ce_stops_before_records(synth, tmp_path, monkeypatch, capsys, case):
    """epoch 2의 val CE(hard 또는 soft)가 유한하지 않으면 그 epoch의 train_log, val_metrics, 체크포인트를 쓰기 전에 멈춘다
    (종료 코드 3). 그 epoch의 step 행은 step_log에 남고 val_metrics.jsonl에는 NaN이나 Infinity가 들어가지 않는다."""
    use_tiny(monkeypatch)
    real = T.evaluate

    def ev(r, epoch, max_batches=None):
        if epoch != 2:
            return real(r, epoch, max_batches)
        if case == "inf_ce":
            return {**real(r, epoch, max_batches), "val_ce": float("inf")}
        h = r.model.classifier.register_forward_hook(lambda mod, inp, out: torch.full_like(out, float("nan")))
        try:
            return real(r, epoch, max_batches)
        finally:
            h.remove()

    monkeypatch.setattr(T, "evaluate", ev)
    assert train(synth, tmp_path, "B", "e2") == T.EXIT_NONFINITE
    d = run_dir(tmp_path, "B")
    fail = json.loads((d / T.FAILURE).read_text(encoding="utf-8"))
    assert (fail["epoch"], fail["step"], fail["global_step"], fail["where"]) == (2, None, None, "val CE")
    assert fail["values"] == ({"val_ce": "inf"} if case == "inf_ce" else {"val_ce": "nan", "val_soft_ce": "nan"})
    text = (d / T.VAL_LOG).read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    rec = records(d)
    assert [v["epoch"] for v in rec[T.VAL_LOG]] == [1] and [r["epoch"] for r in rec[T.TRAIN_LOG]] == ["1"]
    assert [(r["epoch"], r["step"]) for r in rec[T.STEP_LOG]] == [("1", "1"), ("1", "2"), ("2", "1"), ("2", "2")]
    assert ckpt(d, T.LAST)["epoch"] == 1
    end = meta(d)["sessions"][-1]["end"]
    assert (end["status"], end["last_epoch"]) == ("failed", 1)
    capsys.readouterr()
    assert train(synth, tmp_path, "B", "e2", "--resume") == T.EXIT_RUN_ERROR
    assert T.FAILURE in capsys.readouterr().err


def test_append_jsonl_refuses_nan(tmp_path):
    with pytest.raises(ValueError):
        T.append_jsonl(tmp_path / "x.jsonl", [{"v": float("nan")}])
    assert not (tmp_path / "x.jsonl").exists()


def test_check_pair_resumed_finished_run_matches(synth, tmp_path, monkeypatch):
    """B가 마지막 epoch의 last.pt를 쓴 직후 끊겨 resume이 nothing_to_do로 끝나고 A는 끊기지 않고 completed로 끝났으면
    check_pair는 어긋남이 없다 (Tiny)."""
    use_tiny(monkeypatch)
    assert train(synth, tmp_path, "A", "e2") == T.EXIT_OK
    with monkeypatch.context() as m:
        inject_crash(m, "last", epoch=2)
        with pytest.raises(Crash):
            train(synth, tmp_path, "B", "e2")
    assert train(synth, tmp_path, "B", "e2", "--resume") == T.EXIT_OK
    a, b = run_dir(tmp_path, "A"), run_dir(tmp_path, "B")
    assert meta(a)["sessions"][-1]["end"]["status"] == "completed"
    assert meta(b)["sessions"][-1]["end"]["status"] == "nothing_to_do"
    assert T.check_pair(a, b) == []


def test_check_pair_reports_failed_run(synth, tmp_path, monkeypatch):
    """B가 epoch 2 step 1에서 멈추고 A는 끝났으면 check_pair가 종료 상태, failure.json, 마지막 epoch, (epoch, step)
    집합의 어긋남을 보고한다 (Tiny)."""
    use_tiny(monkeypatch)
    assert train(synth, tmp_path, "A", "e2") == T.EXIT_OK
    with monkeypatch.context() as m:
        _nan_at(m, "ce", at_call=3)
        assert train(synth, tmp_path, "B", "e2") == T.EXIT_NONFINITE
    out = T.check_pair(run_dir(tmp_path, "A"), run_dir(tmp_path, "B"))
    assert sorted(x.split(":")[0] for x in out) == ["end_status", "failure", "last_epoch", "step_keys"], out
    assert any(x.startswith("end_status: A 'completed', B 'failed'") for x in out)
    assert any(x.startswith("last_epoch: A 2, B 1") for x in out)


def _params(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA가 없다 (vast.ai에서 돈다)")
def test_cuda_fp32_run_and_resume(synth, tmp_path):
    """CUDA에서 FP32로 2 epoch를 돌고, 1 epoch 뒤 resume한 실행과 기록 구조가 맞는다 (ResNet18 B)."""
    def go(runs, *extra):
        a = argv(synth, runs, "B", "e2", *extra)
        a[a.index("--device") + 1] = "cuda:0"
        return T.main(a, sources=synth.sources)

    assert go(tmp_path / "s") == 0
    d = run_dir(tmp_path / "s", "B")
    mt = meta(d)
    assert mt["training"]["precision"] == "float32" and mt["identity"]["device_type"] == "cuda"
    tl = csv_rows(d / T.TRAIN_LOG)  # records()는 시간과 VRAM 열을 빼므로 파일을 그대로 읽는다
    assert all(r["peak_vram_mb"] != "" and r["peak_vram_reserved_mb"] != "" for r in tl)
    assert float(tl[0]["peak_vram_reserved_mb"]) >= float(tl[0]["peak_vram_mb"])
    assert go(tmp_path / "r", "--stop-after-epoch", "1") == 0
    assert go(tmp_path / "r", "--resume") == 0
    r = run_dir(tmp_path / "r", "B")
    assert ckpt(r, T.LAST)["epoch"] == 2 and "scaler_state" not in ckpt(r, T.LAST)
    assert [x["epoch"] for x in records(r)[T.TRAIN_LOG]] == ["1", "2"]


# ---------- smoke와 여는 파일 ----------
class Tracker:
    """open, cache.get, Dataset 역할을 기록한다."""

    def __init__(self, mp):
        self.opened, self.gets, self.roles = [], [], []
        real_open, real_get, real_ds = builtins.open, LogMelCache.get, T.CremaLogMelDataset

        def track_open(file, *a, **k):
            if isinstance(file, (str, Path)):
                self.opened.append(Path(file).resolve())
            return real_open(file, *a, **k)

        def track_get(cache, clip_id):
            self.gets.append(clip_id)
            return real_get(cache, clip_id)

        def track_ds(cfg, fold, role, *a, **k):
            self.roles.append(role)
            return real_ds(cfg, fold, role, *a, **k)

        mp.setattr(builtins, "open", track_open)
        mp.setattr(io, "open", track_open)
        mp.setattr(af.LogMelCache, "get", track_get)
        mp.setattr(T, "CremaLogMelDataset", track_ds)

    def outside(self, allowed):
        """허용 목록 밖에서 연 파일 (저장소, 원본 데이터, 허용 목록 밖 임시 폴더). 시스템 파일은 따로 돌려준다."""
        allowed = [Path(a).resolve() for a in allowed]
        bad, system = [], []
        for p in self.opened:
            if any(p == a or p.is_relative_to(a) for a in allowed):
                continue
            prefixes = [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve(), Path("/System"), Path("/dev"),
                        Path("/proc"), Path("/sys"), Path("/etc").resolve(), Path("/usr")]
            if not p.is_relative_to(REPO) and any(p.is_relative_to(x) for x in prefixes):
                system.append(p)
            else:
                bad.append(p)
        return bad, system


def test_smoke_writes_no_checkpoint_and_reads_only_allowed(synth, tmp_path, monkeypatch):
    """--smoke-steps는 체크포인트를 쓰지 않고 smoke/에만 기록한다. test 역할 Dataset을 만들지 않고 test clip을 읽지
    않으며 여는 파일은 허용 목록(설정, manifest, fold, soft label, 캐시, 통계, plan, 실행 폴더) 안이다. 쓰지 않을 batch는
    읽지 않는다."""
    use_tiny(monkeypatch)
    runs = tmp_path / "runs"
    w = synth.world
    with monkeypatch.context() as m:
        tr = Tracker(m)
        rc = train(synth, runs, "B", "e2", "--smoke-steps", "1")
    assert rc == T.EXIT_OK
    bad, _ = tr.outside([synth.cfg["e2"], w.manifest_path, w.folds_dir, w.soft_labels_path, w.cache_dir,
                         synth.stats_path, synth.plans["e2"], runs])
    assert tr.opened and not bad, bad
    assert not any(p.is_relative_to(REPO) or p.is_relative_to(data_root(synth.dicts["e2"])) for p in tr.opened)
    assert tr.roles == ["train", "val"]
    assert not set(tr.gets) & set(w.clips(0, "test"))
    assert set(tr.gets) <= set(w.clips(0, "train")) | set(w.clips(0, "val"))
    assert len(tr.gets) == 9 + 6  # train batch 하나(9)와 val 전체(6). 다음 train batch는 읽지 않는다
    d = run_dir(runs, "B")
    assert [p.name for p in d.iterdir()] == [T.SMOKE_DIR]
    assert not list(d.rglob("*.pt")) and not (d / T.SMOKE_DIR / T.CKPT_DIR).exists()
    rec = records(d / T.SMOKE_DIR)
    assert [(r["epoch"], r["steps"], r["is_best"]) for r in rec[T.TRAIN_LOG]] == [("1", "1", "")]
    assert len(rec[T.STEP_LOG]) == 1 and len(rec[T.VAL_LOG]) == 1
    mt = meta(d / T.SMOKE_DIR)
    assert mt["mode"] == "smoke" and mt["smoke_steps"] == 1 and mt["sessions"][0]["end"]["status"] == "smoke_done"
    assert train(synth, runs, "B", "e2", "--smoke-steps", "1") == T.EXIT_RUN_ERROR  # 두 번째 smoke는 거부
    T.check_out_dir(d, False, False)  # smoke 기록만 있으면 본 실행은 시작할 수 있다
    assert train(synth, tmp_path / "r2", "B", "e2", "--smoke-steps", "3") == T.EXIT_RUN_ERROR  # epoch당 2 step


def _full_cache_ready(cfg):
    m = cache_dir(cfg) / "meta.json"
    if not m.is_file() or not (repo_path(cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE).is_file():
        return False
    sel = json.loads(m.read_text(encoding="utf-8")).get("selection", {})
    return sel.get("limit") is None and not sel.get("partial")


def test_real_smoke_reads_only_allowed(cfg, tmp_path, monkeypatch):
    """실제 fold 0, seed 2026 plan과 전체 캐시로 B smoke 1 step (ResNet18, 사전학습 없음, P1, val batch 하나 8개와 val
    진단 batch 하나). test 화자의 clip을 cache.get으로 읽지 않고 여는 파일이 허용 목록 안이다."""
    if not _full_cache_ready(cfg):
        pytest.skip("전체 캐시나 정규화 통계가 없다")
    c = copy.deepcopy(cfg)
    c["runtime"]["eval_batch_size"] = 8
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    runs = tmp_path / "runs"
    with monkeypatch.context() as m:
        tr = Tracker(m)
        rc = T.main(["--fold", "0", "--seed", "2026", "--model", "B", "--run-group", "g", "--device", "cpu",
                     "--no-pretrained", "--smoke-steps", "1", "--config", str(cfg_path), "--runs-dir", str(runs)])
    assert rc == T.EXIT_OK
    stats = repo_path(cfg["cache"]["stage1_dir"]) / T.NORM_STATS_FILE
    bad, system = tr.outside([cfg_path, repo_path("manifests"), cache_dir(cfg), stats, runs])
    assert not bad, bad
    assert all(p.suffix not in (".wav", ".csv", ".npy", ".pt", ".yaml") for p in system), system
    for forbidden in (REPO / "splits", REPO / "outputs" / "audit", data_root(cfg)):
        assert not any(p.is_relative_to(forbidden.resolve()) for p in tr.opened)
    assert tr.roles == ["train", "val"]
    man = load_manifest(cfg)
    fold = load_fold(cfg, 0, man)
    plan = load_batch_plan(repo_path(cfg["sampler"]["batch_plans_dir"]), cfg, man, fold, 2026)
    test_clips = set(man.clips_of(fold.test))
    assert tr.gets and not set(tr.gets) & test_clips
    assert set(tr.gets) <= set(man.clips_of(fold.train)) | set(man.clips_of(fold.val))
    vd, _ = T.build_eval_batches(c, man, fold, 2026, "val", c["diagnostics"]["val_batches_stream"])
    assert vd is not None
    # 첫 train batch, val batch 하나, val 진단 batch 하나
    assert len(tr.gets) == int((plan.batches[0, 0] >= 0).sum()) + 8 + len(vd.batches[0])
    d = runs / "g" / T.run_name(0, 2026, "B")
    assert [p.name for p in d.iterdir()] == [T.SMOKE_DIR] and not list(d.rglob("*.pt"))
    mt = meta(d / T.SMOKE_DIR)
    assert mt["data_sources"] is None and mt["identity"]["plan_data_sha256"] == json.loads(
        (repo_path("manifests/batch_plans") / "fold0_seed2026.json").read_text(encoding="utf-8"))["data"]["sha256"]
    assert mt["identity"]["soft_labels_sha256"] == hashlib.sha256(
        repo_path(cfg["data"]["soft_labels"]).read_bytes()).hexdigest()
    assert mt["val_diagnostic_batches"]["sha256"] == mt["identity"]["val_diag_batches_sha256"] == vd.sha256
    rows = records(d / T.SMOKE_DIR)
    assert rows[T.VAL_LOG][0]["val_diag"]["n_batches"] == 1 and rows[T.TRAIN_LOG][0]["val_diag_sac_mean"] != ""


# ---------- 기록 파일 손질 ----------
def test_truncate_and_check_records(tmp_path):
    cols = T.STEP_LOG_COLUMNS
    rows = [{"epoch": e, "step": s, "batch_size": 9} for e in (1, 2) for s in (1, 2)]
    T.append_csv(tmp_path / T.STEP_LOG, cols, rows)
    tl_cols = T.train_log_columns(["a"])
    T.append_csv(tmp_path / T.TRAIN_LOG, tl_cols, [{"epoch": 1, "steps": 2}, {"epoch": 2, "steps": 2}])
    T.append_jsonl(tmp_path / T.VAL_LOG, [{"epoch": 1}, {"epoch": 2}])
    with open(tmp_path / T.VAL_LOG, "a", encoding="utf-8") as fp:
        fp.write('{"epoch": 3, "macro')  # 쓰다 끊긴 줄
    assert T.truncate_records(tmp_path, 1) == {T.TRAIN_LOG: 1, T.STEP_LOG: 2, T.VAL_LOG: 2}
    T.check_records(tmp_path, 1)
    assert (tmp_path / T.VAL_LOG).read_text(encoding="utf-8") == '{"epoch": 1}\n'
    with pytest.raises(T.RunError):
        T.check_records(tmp_path, 2)
    with open(tmp_path / T.VAL_LOG, "a", encoding="utf-8") as fp:
        fp.write("not json\n")  # 줄바꿈까지 있는데 읽을 수 없는 줄은 지우지 않고 멈춘다
    with pytest.raises(T.RunError):
        T.truncate_records(tmp_path, 1)


# ---------- 사전학습 가중치 기록 ----------
def test_pretrained_weights_record(tmp_path, monkeypatch):
    from urllib.parse import urlparse
    assert Path(urlparse(T.PRETRAINED_WEIGHTS.url).path).name == "resnet18-f37072fd.pth"
    data = b"fake weights"
    digest = hashlib.sha256(data).hexdigest()
    name = f"resnet18-{digest[:8]}.pth"
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    monkeypatch.setattr(T, "PRETRAINED_WEIGHTS", SimpleNamespace(url=f"https://example.invalid/models/{name}"))
    with pytest.raises(T.RunError, match="없다"):
        T.pretrained_weights_record()
    f = tmp_path / "hub" / "checkpoints" / name
    f.parent.mkdir(parents=True)
    f.write_bytes(data)
    rec = T.pretrained_weights_record()
    assert rec["sha256"] == digest and rec["prefix"] == digest[:8] and rec["file"] == name
    f.write_bytes(b"other")
    with pytest.raises(T.RunError, match="접두어"):
        T.pretrained_weights_record()


def test_pretrained_weights_checked_before_build_model(synth, tmp_path, monkeypatch, capsys):
    """사전학습 가중치를 쓰는 설정에서 파일이 hub 캐시에 없으면 build_model(내려받기)을 부르기 전에 종료 코드 2로 끝나고
    실행 폴더를 만들지 않는다. 파일이 있으면 build_model을 pretrained=True로 부르고 가중치 sha256을 기록한다."""
    assert synth.dicts["e2"]["model"]["pretrained"] is True
    home = tmp_path / "torch_home"
    monkeypatch.setenv("TORCH_HOME", str(home))
    data = b"fake weights"
    digest = hashlib.sha256(data).hexdigest()
    name = f"resnet18-{digest[:8]}.pth"
    monkeypatch.setattr(T, "PRETRAINED_WEIGHTS", SimpleNamespace(url=f"https://example.invalid/models/{name}"))
    calls = []

    def fake_build(model_type, cfg, seed, pretrained=None):
        calls.append(pretrained)
        if not (home / "hub" / "checkpoints" / name).is_file():
            pytest.fail("가중치 파일이 없는데 build_model을 불렀다 (내려받기를 시도한다)")
        m = Tiny(model_type, seed)
        m.pretrained = pretrained
        return m

    monkeypatch.setattr(T, "build_model", fake_build)
    a = [x for x in argv(synth, tmp_path / "runs", "B", "e2", "--smoke-steps", "1") if x != "--no-pretrained"]
    assert T.main(a, sources=synth.sources) == T.EXIT_RUN_ERROR
    assert "사전학습 가중치 파일이 없다" in capsys.readouterr().err
    assert calls == [] and not (tmp_path / "runs").exists()
    f = home / "hub" / "checkpoints" / name
    f.parent.mkdir(parents=True)
    f.write_bytes(data)
    assert T.main(a, sources=synth.sources) == T.EXIT_OK
    assert calls == [True]
    ident = meta(run_dir(tmp_path / "runs", "B") / T.SMOKE_DIR)["identity"]
    assert ident["pretrained"] is True and ident["pretrained_weights_sha256"] == digest


# ---------- 코드 커밋 (git) ----------
def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t.invalid",
                           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *a],
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    if shutil.which("git") is None:
        pytest.skip("git이 없다")
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "init")
    monkeypatch.setattr(T, "REPO", repo)
    monkeypatch.setattr(T, "git_commit_info", REAL_GIT_INFO)
    monkeypatch.delenv(T.COMMIT_ENV, raising=False)
    return repo


@pytest.mark.parametrize("runs_rel", ["outputs/runs", "out[1]*/runs", "outputs/a b/runs"])
def test_git_ignores_runs_dir_inside_repo(git_repo, runs_rel):
    """실행 기록 폴더가 저장소 안에 있어도 그 폴더 때문에 dirty로 보지 않는다 (경로는 glob이 아니라 글자 그대로)."""
    head = _git(git_repo, "rev-parse", "HEAD").strip()
    runs = git_repo / runs_rel
    (runs / "g" / "fold0_seed2026_A" / "checkpoints").mkdir(parents=True)
    (runs / "g" / "fold0_seed2026_A" / "run_meta.json").write_text("{}", encoding="utf-8")
    info = T.resolve_commit(CPU, False, runs)
    assert info["commit"] == head and info["source"] == "git" and info["dirty"] is False
    assert REAL_GIT_INFO(())["dirty"] is True  # 빼지 않으면 보인다
    (git_repo / "outputs" / "other.txt").parent.mkdir(exist_ok=True)
    (git_repo / "outputs" / "other.txt").write_text("x", encoding="utf-8")  # 실행 폴더 밖의 새 파일
    assert T.resolve_commit(CPU, False, runs)["dirty"] is True


def test_git_exclude_is_literal(git_repo):
    """실행 기록 경로는 glob으로 풀지 않는다. 경로 글자에 glob 문자가 있어도 다른 파일을 dirty에서 빼지 않는다."""
    runs = git_repo / "runs*"
    (runs / "g").mkdir(parents=True)
    (runs / "g" / "run_meta.json").write_text("{}", encoding="utf-8")
    assert T.resolve_commit(CPU, False, runs)["dirty"] is False
    (git_repo / "runs_note.py").write_text("x", encoding="utf-8")  # glob runs*에는 맞지만 실행 기록이 아니다
    info = T.resolve_commit(CPU, False, runs)
    assert info["dirty"] is True and info["status_lines"] == ["?? runs_note.py"]


def test_git_dirty_cases(git_repo, tmp_path):
    assert T.resolve_commit(CPU, False, tmp_path / "elsewhere")["dirty"] is False
    (git_repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    info = T.resolve_commit(CPU, False, tmp_path / "elsewhere")
    assert info["dirty"] is True and any("a.py" in ln for ln in info["status_lines"])
    _git(git_repo, "checkout", "--", "a.py")
    (git_repo / "run_meta.json").write_text("{}", encoding="utf-8")  # 실행 기록 위치가 저장소 루트 자체
    assert T.resolve_commit(CPU, False, git_repo)["dirty"] is True


def test_commit_without_git(tmp_path, monkeypatch):
    """저장소가 git 작업 트리가 아니면(코드 파일만 옮긴 경우) 환경변수, 없으면 cpu와 smoke만 unknown을 허용."""
    plain = tmp_path / "code"
    plain.mkdir()
    monkeypatch.setattr(T, "REPO", plain)
    monkeypatch.setattr(T, "git_commit_info", REAL_GIT_INFO)
    assert REAL_GIT_INFO(()) is None
    monkeypatch.setenv(T.COMMIT_ENV, "abc123")
    assert T.resolve_commit(torch.device("cuda", 0), False, tmp_path / "runs") == {
        "commit": "abc123", "source": "env", "dirty": None, "status_lines": None, "n_status_lines": None}
    monkeypatch.delenv(T.COMMIT_ENV)
    with pytest.raises(T.RunError):
        T.resolve_commit(torch.device("cuda", 0), False, tmp_path / "runs")
    assert T.resolve_commit(torch.device("cuda", 0), True, tmp_path / "runs")["commit"] == "unknown"
    assert T.resolve_commit(CPU, False, tmp_path / "runs")["commit"] == "unknown"


def test_commit_repo_inside_other_git_repo(git_repo, monkeypatch):
    """코드 폴더가 다른 git 저장소의 하위 폴더면 그 저장소의 커밋을 쓰지 않는다."""
    sub = git_repo / "sub"
    sub.mkdir()
    monkeypatch.setattr(T, "REPO", sub)
    assert REAL_GIT_INFO(()) is None


# ---------- Python 3.11 문법 ----------
def _quote(tok):
    body = tok.lstrip("rRbBfFuU")
    return body[:3] if body[:3] in ('"""', "'''") else body[:1]


def fstring_311_problems(source):
    """3.12 tokenize로 f-string의 식 부분을 찾아 3.11(PEP 701 이전)에서 안 되는 것을 돌려준다.

    바깥 f-string과 같은 따옴표의 문자열, 식 부분의 백슬래시, 식 부분의 주석.
    """
    out, stack = [], []

    def clash(q):
        return any((len(o) == 1 and q[0] == o) or (len(o) == 3 and q == o) for o in stack)

    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.FSTRING_START:
            if stack and clash(_quote(tok.string)):
                out.append((tok.start, "같은 따옴표"))
            stack.append(_quote(tok.string))
        elif tok.type == tokenize.FSTRING_END:
            stack.pop()
        elif stack and tok.type != tokenize.FSTRING_MIDDLE:
            if tok.type == tokenize.STRING and clash(_quote(tok.string)):
                out.append((tok.start, "같은 따옴표"))
            if "\\" in tok.string:
                out.append((tok.start, "식 부분의 백슬래시"))
            if tok.type == tokenize.COMMENT:
                out.append((tok.start, "식 부분의 주석"))
    return out


def test_fstring_checker_itself():
    if not hasattr(tokenize, "FSTRING_START"):
        pytest.skip("f-string 토큰(FSTRING_START)은 Python 3.12부터 있다. 3.11에서는 ast.parse가 같은 규칙을 본다")
    assert fstring_311_problems('x = f"{"a"}"\n')
    assert fstring_311_problems("x = f'{chr(10).join([\"\\n\"])}'\n")
    assert fstring_311_problems('x = f"{f"{1}"}"\n')
    assert not fstring_311_problems("x = f\"{'a'}\" + f'''{\"b\"}''' + f\"{x!r:>{w}}\\n\"\n")


@pytest.mark.parametrize("rel", sorted(p.relative_to(REPO).as_posix() for p in list((REPO / "src").glob("*.py"))
                                       + [REPO / "tests" / n for n in ("test_train.py", "test_metrics.py",
                                                                        "conftest.py")]))
def test_python311_syntax(rel):
    """Python 3.11 문법: ast feature_version=(3, 11)과 f-string 규칙(PEP 701 이전), 3.12에서 생긴 API 몇 개.
    한계: 로컬에 3.11 해석기가 없어 실제로 import하거나 실행하지는 않는다. 표준 라이브러리와 torch API의 버전 차이는
    아래 몇 개 이름만 본다."""
    src = (REPO / rel).read_text(encoding="utf-8")
    ast.parse(src, filename=rel, feature_version=(3, 11))
    if hasattr(tokenize, "FSTRING_START"):  # 3.12 이상에서만 PEP 701 f-string을 따로 본다 (3.11에서는 ast.parse가 본다)
        assert fstring_311_problems(src) == []
    for parts in (("itertools", ".batched"), ("import ", "batched"), ("typing", ".override"), ("import ", "override"),
                  ("Path", ".walk(")):
        assert "".join(parts) not in src, parts
