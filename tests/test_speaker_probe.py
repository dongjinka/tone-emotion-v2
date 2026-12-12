"""M. 화자 ID probe 진단 (scripts/speaker_probe.py, docs/design.md 7절).

합성 world: 화자 9명 x clip 6개(문장 코드 4개 ZZA, AAB, MMC, BBD를 clip 순서대로 돌려 쓴다), fold 3개(fold마다 train,
val, test 화자 3명씩, 각 화자는 test에 한 번), seed 2개, 모델 A와 B. 작은 모델(Tiny)을 src/train.py로 2 epoch씩 학습해
실행 기록 12개를 만들고 scripts/verify_checkpoint.py로 확인한다 (test_evaluate.py와 같은 방식). test 평가가 끝났다는
표시로 predictions_meta.json(실행 이름과 best.pt sha256)을 쓴다.
보는 것: 문장 코드 나누기 규칙(실제 manifest의 12개 포함), probe와 요약의 계산, 손으로 다시 계산한 값(fold train 통계로
정규화한 val 특징), 재현성(바이트 단위), 덮어쓰지 않기, --out이 없으면 쓰지 않기, 실행이 없거나 덜 끝났거나 설정이 다르거나
test 평가 전이거나 체크포인트를 읽지 못하거나 학습 뒤 src가 바뀌었으면 멈추기, val clip만 읽기(test 역할 Dataset과 MELD는
열지 않는다).
"""
import ast
import copy
import csv
import importlib.util
import json
import shutil
import tokenize
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml
from conftest import write_array_cache, write_soft_labels
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import src.evaluate as E
import src.meld
import src.train as T
from src.audio_features import LogMelCache, compute_norm_stats
from src.batch_sampler import build_batch_plan
from src.config import REPO, sha256_bytes, sha256_file
from src.dataset import CremaLogMelDataset, load_folds, load_manifest, make_input
from src.models import derive_seed
from test_train import fstring_311_problems

SPEC = importlib.util.spec_from_file_location("speaker_probe", REPO / "scripts" / "speaker_probe.py")
PR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PR)

SEEDS = (2026, 2027)
GROUP = "cv"
SPEAKERS = tuple(str(9001 + i) for i in range(9))
FOLDS = {0: (("9007", "9008", "9009"), ("9004", "9005", "9006"), ("9001", "9002", "9003")),
         1: (("9001", "9002", "9003"), ("9007", "9008", "9009"), ("9004", "9005", "9006")),
         2: (("9004", "9005", "9006"), ("9001", "9002", "9003"), ("9007", "9008", "9009"))}
N_REAL = (1, 37, 200, 449, 450, 451)
SENTENCES = ("ZZA", "AAB", "MMC", "BBD")  # clip j의 문장 코드는 SENTENCES[j % 4]. 정렬하면 AAB, BBD, MMC, ZZA
HALF1, HALF2 = ("AAB", "MMC"), ("BBD", "ZZA")
COMMIT = "test-commit"
OUT_NAME = "probe.json"


class Tiny(nn.Module):
    """forward_features(x, n_real) -> [B, 4]인 작은 모델. 받은 입력을 기록한다."""
    calls = []

    def __init__(self, model_type, seed):
        super().__init__()
        self.pretrained = False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(derive_seed(seed, "tiny_probe_test_model"))
            self.backbone = nn.Sequential(nn.Conv2d(1, 4, 5, stride=(8, 16)), nn.BatchNorm2d(4), nn.ReLU(),
                                          nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.classifier = nn.Linear(4, 6)
            if model_type == "B":
                self.projector = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 4))

    def forward_features(self, *args, **kwargs):
        Tiny.calls.append((len(args), sorted(kwargs), args[0].dtype if args else None, torch.is_autocast_enabled(),
                           self.training))
        return self.backbone(args[0])

    def classify(self, h):
        return self.classifier(h)

    def project(self, h):
        return nn.functional.normalize(self.projector(h), dim=1)

    def forward(self, x, n_real):
        return self.classify(self.forward_features(x, n_real))


def tiny_factory(model_type, cfg, seed, pretrained=None):
    return Tiny(model_type, seed)


class World:
    """합성 manifest(문장 코드 4개), fold 3개, soft label, 캐시, fold별 train 통계, batch plan, 설정."""

    def __init__(self, root, cfg):
        self.root = root
        rng = np.random.default_rng(0)
        n_mels = cfg["features"]["n_mels"]
        rows, arrays = [], {}
        for si, s in enumerate(SPEAKERS):
            for j, n in enumerate(N_REAL):
                cid = f"{s}_SYN_{j:02d}"
                arrays[cid] = rng.normal(-30.0 + 5 * si, 10.0 + si, size=(n_mels, n)).astype(np.float32)
                rows.append([cid, f"SYN/{cid}.wav", s, "X", "0.8", (si + j) % 6, "1.0", SENTENCES[j % 4], "XXX"])
        self.manifest_path = root / "manifest.csv"
        with open(self.manifest_path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(["clip_id", "wav_path", "speaker_id", "voice_vote", "agreement", "label_id", "duration_sec",
                        "sentence_code", "intended_emotion_code"])
            w.writerows(rows)
        self.folds_dir = root / "folds"
        self.folds_dir.mkdir()
        for f, (tr, va, te) in FOLDS.items():
            (self.folds_dir / f"fold_{f}.json").write_text(
                json.dumps({"fold_id": f, "train": list(tr), "val": list(va), "test": list(te)}), encoding="utf-8")
        c = copy.deepcopy(cfg)
        c["data"]["n_folds"] = 3
        c["sampler"].update(n_speakers=3, n_emotions=3, fallback=[], stop_min_batch_size=9)
        c["training"].update(epochs=2, seeds=list(SEEDS))
        c["sampler"]["plan_epochs"] = 2
        c["scheduler"]["warmup_epochs"] = 1
        c["runtime"]["eval_batch_size"] = 5  # val 18개를 batch 4개로 읽는다
        self.cfg_path = root / "config.yaml"
        self.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.cfg, self.cfg_bytes = T.read_config(self.cfg_path)
        self.manifest = load_manifest(self.cfg, path=self.manifest_path, verify_meta=False)
        self.folds = {f.fold_id: f for f in load_folds(self.cfg, self.manifest, self.folds_dir, verify_meta=False)}
        self.soft_labels_path = write_soft_labels(root / "soft_labels.csv", self.cfg, [(r[0], r[5]) for r in rows])
        self.cache_dir = root / "cache"
        write_array_cache(self.cache_dir, self.cfg, self.manifest.sha256, [(x, arrays[x]) for x in self.manifest.clip_ids])
        cache = LogMelCache(self.cache_dir, self.cfg, self.manifest.sha256)
        self.stats_path = root / "norm_stats.json"
        self.stats_dicts = [compute_norm_stats(cache, self.folds[f], self.manifest).to_dict() for f in FOLDS]
        self.stats_path.write_text(json.dumps({"folds": self.stats_dicts}), encoding="utf-8")
        self.plans = root / "plans"
        self.plans.mkdir()
        for f in FOLDS:
            for s in SEEDS:
                plan = build_batch_plan(self.cfg, self.manifest, self.folds[f], s)
                assert plan.meta["stop_criterion"]["passed"]
                for p, b in plan.files(self.plans).items():
                    p.write_bytes(b)
        self.sentence = {r[0]: r[7] for r in rows}

    def sources(self):
        return PR.ProbeSources(manifest_path=self.manifest_path, folds_dir=self.folds_dir, cache_dir=self.cache_dir,
                               stats_path=self.stats_path, verify_meta=False)

    def train_sources(self):
        return T.DataSources(manifest_path=self.manifest_path, folds_dir=self.folds_dir, cache_dir=self.cache_dir,
                             stats_path=self.stats_path, soft_labels_path=self.soft_labels_path, verify_meta=False)

    def val_clips(self, f):
        return self.manifest.clips_of(self.folds[f].val)


FC = E.final_cv_tools()
VC = FC.VC


def fake_commit(mp, commit=COMMIT):
    """지금 코드의 커밋을 환경변수 출처로 흉내 낸다 (실제 저장소의 git 상태에 좌우되지 않는다)."""
    mp.setattr(T, "git_commit_info", lambda exclude=(): None)
    mp.setenv(T.COMMIT_ENV, commit)


@pytest.fixture(autouse=True)
def _current_commit(monkeypatch):
    fake_commit(monkeypatch)


def write_predictions_meta(world, runs, **change):
    """test 평가가 끝났다는 표시. src.evaluate predict가 쓰는 predictions_meta.json의 항목 가운데 probe가 읽는 것만."""
    g = Path(runs) / GROUP
    meta = {"format": E.EVAL_FORMAT, "run_group": GROUP, "config": {"sha256": sha256_bytes(world.cfg_bytes)},
            "eval_environment": {"commit": COMMIT},
            "runs": [{"name": T.run_name(f, s, m),
                      "best_sha256": sha256_file(g / T.run_name(f, s, m) / T.CKPT_DIR / T.BEST)}
                     for f, s, m in E.expected_runs(world.cfg)]}
    meta.update(change)
    d = g / world.cfg["evaluation"]["dir"]
    d.mkdir(exist_ok=True)
    (d / E.PRED_META).write_text(json.dumps(meta), encoding="utf-8")


@pytest.fixture(scope="module")
def world(tmp_path_factory, cfg):
    """실행 기록 12개(3 fold x seed 2개 x A, B)를 src/train.py로 만들고(Tiny, CPU, 2 epoch) verify로 확인한 뒤
    predictions_meta.json을 쓴다."""
    root = tmp_path_factory.mktemp("probe_world")
    w = World(root, cfg)
    w.runs = root / "runs"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(T, "build_model", tiny_factory)
        mp.setattr(VC, "build_model", tiny_factory)
        fake_commit(mp)
        for f, s, m in E.expected_runs(w.cfg):
            code = T.main(["--fold", str(f), "--seed", str(s), "--model", m, "--run-group", GROUP, "--device", "cpu",
                           "--no-pretrained", "--config", str(w.cfg_path), "--plans-dir", str(w.plans),
                           "--runs-dir", str(w.runs)], sources=w.train_sources())
            assert code == 0
            code = VC.main([str(w.runs / GROUP / T.run_name(f, s, m)), "--device", "cpu", "--config", str(w.cfg_path),
                            "--plans-dir", str(w.plans)], sources=w.train_sources())
            assert code == VC.EXIT_PASS
    gate = E.check_runs_complete(w.cfg, w.cfg_bytes, w.runs / GROUP)
    assert gate["problems"] == [] and set(gate["states"].values()) == {FC.COMPLETE}
    write_predictions_meta(w, w.runs)
    return w


@pytest.fixture
def use_tiny(monkeypatch):
    monkeypatch.setattr(E, "build_model", tiny_factory)
    Tiny.calls = []


def run_probe(world, runs, out=None, config=None):
    args = ["--runs-dir", str(runs), "--run-group", GROUP, "--config", str(config or world.cfg_path), "--device", "cpu"]
    if out is not None:
        args += ["--out", str(out)]
    return PR.main(args, sources=world.sources())


def fresh_runs(world, tmp_path):
    dst = tmp_path / "runs"
    shutil.copytree(world.runs, dst)
    return dst


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def listing(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*"))


@pytest.fixture(scope="module")
def probed(world, tmp_path_factory):
    """probe를 한 번 돌린 결과 (JSON 경로, Tiny 호출 기록)."""
    out = tmp_path_factory.mktemp("probed") / OUT_NAME
    with pytest.MonkeyPatch.context() as mp:
        fake_commit(mp)  # module 범위라 autouse fixture보다 먼저 돈다
        mp.setattr(E, "build_model", tiny_factory)
        Tiny.calls = []
        assert run_probe(world, world.runs, out=out) == PR.EXIT_OK
        calls = list(Tiny.calls)
    return out, calls


# ---------- 정의 ----------
def test_split_rule_on_real_manifest_codes(real_manifest):
    codes = PR.read_sentence_codes(real_manifest)
    assert len(codes) == len(real_manifest)
    h1, h2 = PR.split_codes(codes.values())
    assert h1 == ("DFA", "IOM", "ITS", "IWW", "TAI", "TSI")
    assert h2 == ("IEO", "ITH", "IWL", "MTI", "TIE", "WSI")
    allc = sorted(set(codes.values()))
    assert len(allc) == 12 and set(h1) | set(h2) == set(allc) and not set(h1) & set(h2)
    assert list(h1) == allc[0::2] and list(h2) == allc[1::2]


def test_split_rule_sorts_before_alternating():
    assert PR.split_codes(["ZZA", "AAB", "MMC", "BBD", "AAB"]) == (HALF1, HALF2)
    assert PR.split_codes(["b", "e", "a", "d", "c"]) == (("a", "c", "e"), ("b", "d"))


def test_probe_run_separable_speakers_and_counts():
    rng = np.random.default_rng(0)
    spk = np.array([f"s{i % 3}" for i in range(24)])
    codes = np.array(["A", "B", "C", "D"])[np.arange(24) // 6]  # half1 A, C / half2 B, D
    h = rng.normal(size=(24, 5)) * 0.01
    h[np.arange(24), np.arange(24) % 3] += 5.0  # 화자마다 다른 축
    r = PR.probe_run(h, spk, codes, ("A", "C"), ("B", "D"))
    assert (r["n_half1"], r["n_half2"], r["n_speakers_half1"], r["n_speakers_half2"]) == (12, 12, 3, 3)
    assert r["acc_train_half1_eval_half2"] == r["acc_train_half2_eval_half1"] == r["probe_accuracy"] == 1.0
    assert r["converged"] is True and 0 < r["n_iter_half1"] < PR.PROBE_MAX_ITER


def test_probe_run_matches_sklearn_and_averages_both_directions():
    rng = np.random.default_rng(1)
    spk = np.array([f"s{i % 4}" for i in range(40)])
    codes = np.array(["A", "B"])[np.arange(40) % 2]
    h = rng.normal(size=(40, 6)).astype(np.float32)
    r = PR.probe_run(h, spk, codes, ("A",), ("B",))
    m1 = codes == "A"
    want = []
    for tr, ev in ((m1, ~m1), (~m1, m1)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=0))
        clf.fit(h[tr].astype(np.float64), spk[tr])
        want.append(float(np.mean(clf.predict(h[ev].astype(np.float64)) == spk[ev])))
    assert [r["acc_train_half1_eval_half2"], r["acc_train_half2_eval_half1"]] == want
    assert r["probe_accuracy"] == (want[0] + want[1]) / 2


def test_probe_run_refuses_half_with_one_speaker():
    spk = np.array(["s0", "s0", "s1", "s0"])
    codes = np.array(["A", "A", "B", "B"])
    with pytest.raises(E.EvalError, match="half1의 화자가 1명"):
        PR.probe_run(np.zeros((4, 2)), spk, codes, ("A",), ("B",))
    with pytest.raises(E.EvalError, match="정확히 하나에"):
        PR.probe_run(np.zeros((4, 2)), spk, np.array(["A", "A", "B", "C"]), ("A",), ("B",))


def test_summarize_means_and_paired_differences():
    acc = {(0, 1, "A"): 0.5, (1, 1, "A"): 0.7, (0, 1, "B"): 0.4, (1, 1, "B"): 0.5,
           (0, 2, "A"): 0.6, (1, 2, "A"): 0.6, (0, 2, "B"): 0.7, (1, 2, "B"): 0.3}
    rows = [{"fold": f, "seed": s, "model": m, "probe_accuracy": v, "chance": (0.1, 0.125)[f],
             "converged": (f, s, m) != (1, 2, "B")} for (f, s, m), v in acc.items()]
    sm = PR.summarize(rows, [1, 2], 2)
    assert sm["by_seed"]["1"] == pytest.approx({"A": 0.6, "B": 0.45, "B_minus_A": -0.15})
    assert sm["by_seed"]["2"] == pytest.approx({"A": 0.6, "B": 0.5, "B_minus_A": -0.1})
    assert sm["seed_mean"] == pytest.approx({"A": 0.6, "B": 0.475, "B_minus_A": -0.125})
    p = sm["paired_fold_seed"]
    assert p["B_minus_A"] == pytest.approx({"fold0_seed1": -0.1, "fold1_seed1": -0.2, "fold0_seed2": 0.1,
                                            "fold1_seed2": -0.3})
    assert (p["n"], p["mean"], p["min"], p["max"]) == pytest.approx((4, -0.125, -0.3, 0.1))
    assert sm["chance_by_fold"] == {"fold0": 0.1, "fold1": 0.125} and sm["chance_mean"] == pytest.approx(0.1125)
    assert sm["n_not_converged"] == 1
    with pytest.raises(E.EvalError):
        PR.summarize(rows[:-1], [1, 2], 2)


# ---------- 실행 ----------
def test_writes_json_and_csv(world, probed):
    out, _ = probed
    res = json.loads(out.read_text(encoding="utf-8"))
    rows = res["runs"]
    assert res["format"] == PR.PROBE_FORMAT and res["run_group"] == GROUP
    assert [r["run"] for r in rows] == [T.run_name(f, s, m) for f, s, m in E.expected_runs(world.cfg)]
    sp = res["definition"]["split"]
    assert (sp["sentence_codes_sorted"], sp["half1"], sp["half2"]) == (sorted(SENTENCES), list(HALF1), list(HALF2))
    for r in rows:
        assert (r["n_val_clips"], r["n_val_speakers"], r["chance"]) == (18, 3, 1 / 3)
        assert (r["n_half1"], r["n_half2"], r["n_speakers_half1"], r["n_speakers_half2"]) == (9, 9, 3, 3)
        assert 0.0 <= r["acc_train_half1_eval_half2"] <= 1.0 and 0.0 <= r["acc_train_half2_eval_half1"] <= 1.0
        assert r["probe_accuracy"] == (r["acc_train_half1_eval_half2"] + r["acc_train_half2_eval_half1"]) / 2
    assert res["summary"] == PR.summarize(rows, list(SEEDS), 3)
    g = world.runs / GROUP
    assert res["inputs"]["best_pt_sha256"] == {r["run"]: sha256_file(g / r["run"] / T.CKPT_DIR / T.BEST) for r in rows}
    assert res["inputs"]["config"] == {"name": "config.yaml", "sha256": sha256_bytes(world.cfg_bytes)}
    assert res["gate"]["evaluation"]["prediction_code_commit"] == COMMIT
    assert res["code"]["commit"] == COMMIT and res["code"]["training_code_commit"] == [COMMIT]
    assert res["code"]["changed_since_training"] is None  # 가짜 커밋이라 git으로 확인하지 못한다
    csv_path = out.with_name("probe_runs.csv")
    assert res["runs_csv"] == {"name": csv_path.name, "sha256": sha256_file(csv_path), "columns": list(PR.RUN_COLUMNS)}
    crow = read_csv(csv_path)
    assert [c["run"] for c in crow] == [r["run"] for r in rows]
    for c, r in zip(crow, rows):
        assert float(c["probe_accuracy"]) == r["probe_accuracy"] and c["features_sha256"] == r["features_sha256"]
    text = out.read_text(encoding="utf-8") + csv_path.read_text(encoding="utf-8")
    assert str(world.root) not in text and str(out.parent) not in text and str(REPO) not in text  # 절대 경로 없음


def test_matches_manual_probe_on_fold_train_normalized_val(world, probed):
    """fold 1, seed 2027, B를 직접 다시 만들어 fold 1 train 통계로 정규화한 val 특징으로 probe한 값과 같다."""
    out, calls = probed
    assert calls and all(c[:4] == (2, [], torch.float32, False) and c[4] is False for c in calls)  # x, n_real, eval
    f, s, m = 1, 2027, "B"
    best = T.load_checkpoint(world.runs / GROUP / T.run_name(f, s, m) / T.CKPT_DIR / T.BEST)
    net = Tiny(m, s)
    net.load_state_dict(best["model_state"])
    net.eval()
    st = world.stats_dicts[f]
    cache = LogMelCache(world.cache_dir, world.cfg, world.manifest.sha256)
    ids = world.val_clips(f)
    x = torch.stack([make_input(cache.get(c), st["mean"], st["std"], 451, 0.0) for c in ids])
    bs = world.cfg["runtime"]["eval_batch_size"]
    with torch.no_grad():  # probe와 같은 batch 크기로 나눠 계산한다
        h = torch.cat([net.backbone(x[i:i + bs]) for i in range(0, len(ids), bs)]).numpy().astype(np.float64)
    spk = np.array([world.manifest.speaker_of(c) for c in ids])
    m1 = np.isin([world.sentence[c] for c in ids], HALF1)
    want = []
    for tr, ev in ((m1, ~m1), (~m1, m1)):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=0))
        clf.fit(h[tr], spk[tr])
        want.append(float(np.mean(clf.predict(h[ev]) == spk[ev])))
    row = next(r for r in json.loads(out.read_text(encoding="utf-8"))["runs"] if r["run"] == T.run_name(f, s, m))
    assert [row["acc_train_half1_eval_half2"], row["acc_train_half2_eval_half1"]] == want
    assert row["features_sha256"] == sha256_bytes(np.ascontiguousarray(h, dtype=np.float32).tobytes())
    other = world.stats_dicts[0]  # 다른 fold 통계로 정규화하면 입력이 달라진다 (위 대조가 의미 있음)
    assert (other["mean"], other["std"]) != (st["mean"], st["std"])


def test_deterministic_bytes(world, probed, tmp_path, use_tiny):
    out, _ = probed
    again = tmp_path / "again" / OUT_NAME
    assert run_probe(world, world.runs, out=again) == PR.EXIT_OK
    assert again.read_bytes() == out.read_bytes()
    assert again.with_name("probe_runs.csv").read_bytes() == out.with_name("probe_runs.csv").read_bytes()


def test_refuses_to_overwrite(world, probed, use_tiny, capsys):
    out, _ = probed
    csv_path = out.with_name("probe_runs.csv")
    before = (out.read_bytes(), csv_path.read_bytes())
    assert run_probe(world, world.runs, out=out) == PR.EXIT_REFUSED
    assert (out.read_bytes(), csv_path.read_bytes()) == before
    assert "덮어쓰지 않는다" in capsys.readouterr().err


def test_refuses_when_only_csv_exists(world, tmp_path, use_tiny):
    out = tmp_path / OUT_NAME
    out.with_name("probe_runs.csv").write_text("x\n", encoding="utf-8")
    assert run_probe(world, world.runs, out=out) == PR.EXIT_REFUSED
    assert not out.exists() and out.with_name("probe_runs.csv").read_text(encoding="utf-8") == "x\n"


def test_without_out_writes_nothing(world, tmp_path, use_tiny, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    before_runs, before_tmp = listing(world.runs), listing(tmp_path)
    assert run_probe(world, world.runs) == PR.EXIT_OK
    assert listing(world.runs) == before_runs and listing(tmp_path) == before_tmp
    assert "화자 ID probe" in capsys.readouterr().out


def _drop_run(g):
    shutil.rmtree(g / T.run_name(2, 2027, "B"))


def _drop_best(g):
    (g / T.run_name(0, 2026, "A") / T.CKPT_DIR / T.BEST).unlink()


def _stopped(g):
    p = g / T.run_name(1, 2026, "B") / T.RUN_META
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["sessions"][-1]["end"] = {"status": "stopped_after_epoch", "last_epoch": 1}
    p.write_text(json.dumps(meta), encoding="utf-8")


def _no_evaluation(g):
    (g / "evaluation" / E.PRED_META).unlink()


@pytest.mark.parametrize("edit,msg", [(_drop_run, "fold 2 seed 2027"), (_drop_best, "best.pt"),
                                      (_stopped, "fold 1 seed 2026"),
                                      (_no_evaluation, "predictions_meta.json가 없다")])
def test_refuses_missing_incomplete_or_unevaluated(world, tmp_path, use_tiny, capsys, edit, msg):
    runs = fresh_runs(world, tmp_path)
    edit(runs / GROUP)
    out = tmp_path / OUT_NAME
    assert run_probe(world, runs, out=out) == PR.EXIT_NOT_READY
    assert not out.exists() and not out.with_name("probe_runs.csv").exists()
    assert msg in capsys.readouterr().err
    assert Tiny.calls == []  # 모델을 열기 전에 멈췄다


def test_refuses_best_changed_after_test_prediction(world, tmp_path, use_tiny, capsys):
    runs = fresh_runs(world, tmp_path)
    write_predictions_meta(world, runs)
    p = runs / GROUP / "evaluation" / E.PRED_META
    meta = json.loads(p.read_text(encoding="utf-8"))
    meta["runs"][3]["best_sha256"] = "0" * 64
    p.write_text(json.dumps(meta), encoding="utf-8")
    assert run_probe(world, runs, out=tmp_path / OUT_NAME) == PR.EXIT_NOT_READY
    assert "test 예측 때와 다르다" in capsys.readouterr().err


def test_refuses_config_different_from_run_copies(world, tmp_path, use_tiny, capsys):
    other = tmp_path / "other.yaml"
    other.write_bytes(world.cfg_bytes + b"# other\n")
    out = tmp_path / OUT_NAME
    assert run_probe(world, world.runs, out=out, config=other) == PR.EXIT_NOT_READY
    assert not out.exists()
    assert "설정 sha256" in capsys.readouterr().err


def test_refuses_when_checkpoint_cannot_be_loaded(world, tmp_path, use_tiny, monkeypatch, capsys):
    real = T.load_checkpoint
    bad = T.run_name(1, 2027, "A")

    def load(path):
        if Path(path).parent.parent.name == bad:
            raise RuntimeError("깨진 체크포인트")
        return real(path)

    monkeypatch.setattr(T, "load_checkpoint", load)
    out = tmp_path / OUT_NAME
    assert run_probe(world, world.runs, out=out) == PR.EXIT_REFUSED
    assert not out.exists()
    err = capsys.readouterr().err
    assert bad in err and "깨진 체크포인트" in err


def test_refuses_when_model_state_does_not_load(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(E, "build_model", lambda m, cfg, s, pretrained=None: nn.Linear(2, 2))  # strict에서 실패
    out = tmp_path / OUT_NAME
    assert run_probe(world, world.runs, out=out) == PR.EXIT_REFUSED
    assert not out.exists() and "모델에 싣지 못했다" in capsys.readouterr().err


def test_refuses_when_src_changed_since_training(world, tmp_path, use_tiny, monkeypatch, capsys):
    seen = []

    def git(*args):
        seen.append(args)
        return "src/models.py\n" if args[0] == "diff" else None

    monkeypatch.setattr(T, "_git", git)
    out = tmp_path / OUT_NAME
    assert run_probe(world, world.runs, out=out) == PR.EXIT_REFUSED
    assert not out.exists() and "src/models.py" in capsys.readouterr().err
    assert ("diff", "--name-only", COMMIT, "--", "src", "configs") in seen
    assert Tiny.calls == []


def test_reads_only_val_clips_and_never_test_or_meld(world, monkeypatch, use_tiny):
    seen = []

    class RecordingDataset(CremaLogMelDataset):
        def __init__(self, cfg, fold, role, *a, **k):
            seen.append(("init", fold.fold_id, role, None))
            super().__init__(cfg, fold, role, *a, **k)

        def __getitem__(self, i):
            seen.append(("get", self.fold_id, self.role, self.clip_ids[i]))
            return super().__getitem__(i)

    cache_reads = []
    real_get = LogMelCache.get

    def get(self, clip_id):
        cache_reads.append(clip_id)
        return real_get(self, clip_id)

    def boom(*a, **k):
        raise AssertionError("MELD나 평가 입력을 열었다")

    monkeypatch.setattr(PR, "CremaLogMelDataset", RecordingDataset)
    monkeypatch.setattr(LogMelCache, "get", get)
    for mod, name in ((E, "EvalData"), (E, "MeldLogMelDataset"), (E, "load_meld_list"), (E, "meld_cache_dir"),
                      (src.meld, "load_meld_list"), (src.meld, "MeldLogMelDataset"), (src.meld, "meld_cache_dir")):
        monkeypatch.setattr(mod, name, boom)
    assert run_probe(world, world.runs) == PR.EXIT_OK
    assert {r for _, _, r, _ in seen} == {"val"}
    assert sum(1 for x in seen if x[0] == "init") == 12
    gets = [x for x in seen if x[0] == "get"]
    for _, f, _, c in gets:
        spk = world.manifest.speaker_of(c)
        assert spk in world.folds[f].val and spk not in world.folds[f].test | world.folds[f].train
    for f in FOLDS:
        assert sorted(c for _, ff, _, c in gets if ff == f) == sorted(world.val_clips(f) * 4)  # seed 2개 x A, B
    assert sorted(cache_reads) == sorted(c for _, _, _, c in gets)  # Dataset 밖에서 캐시를 읽지 않았다


def test_check_val_rows_rejects_test_speaker(world):
    fold = world.folds[0]
    with pytest.raises(PR.LeakageError):
        PR.check_val_rows([world.manifest.clips_of(fold.test)[0]], fold, world.manifest)
    PR.check_val_rows(world.val_clips(0), fold, world.manifest)


def test_script_parses_as_python_311():
    text = (REPO / "scripts" / "speaker_probe.py").read_text(encoding="utf-8")
    ast.parse(text, feature_version=(3, 11))
    if hasattr(tokenize, "FSTRING_START"):
        assert fstring_311_problems(text) == []
