"""L. CREMA-D 보조 지표 사후 계산 (scripts/aux_metrics.py, docs/design.md 8절의 보조 행 두 개).

합성 world: 화자 20명(9001~9020, 하위 k = 2명) x clip 6개, fold 5개(fold마다 test 화자 4명), seed 3개, 모델 A와 B.
화자 9019와 9020은 정답에 sadness가 없다 (화자별 Macro-F1은 그 화자의 정답에 있는 감정만 평균하는 규칙을 본다). 예측은 seed와 모델마다 다른 난수 logits의
float64 softmax이고 argmax가 예측이다 (src.evaluate predict와 같은 열과 같은 표기로 쓴다).
보는 것: 손으로 계산한 값(화자별 Macro-F1, 하위 평균, clip CE, bootstrap 가중 평균), scikit-learn과 직접 계산으로 대조한
seed별 값과 B - A, 주 지표와 같은 bootstrap 추출로 다시 계산한 신뢰구간, 재현성(바이트 단위), 덮어쓰지 않기, --out이 없으면
쓰지 않기, A와 B의 clip 집합이나 seed, fold, 확률 합이 어긋나면 멈추기, predictions_meta.json 대조.
"""
import ast
import copy
import csv
import importlib.util
import json
import math
import tokenize

import numpy as np
import pytest
import yaml
from conftest import write_soft_labels
from sklearn.metrics import f1_score

import src.evaluate as E
import src.train as T
from src.config import REPO, sha256_bytes, sha256_file
from src.dataset import load_folds, load_manifest
from src.eval_stats import bootstrap_indices, resample_counts
from test_train import fstring_311_problems

SPEC = importlib.util.spec_from_file_location("aux_metrics", REPO / "scripts" / "aux_metrics.py")
AM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AM)

SEEDS = (2026, 2027, 2028)
N_SPK = 20
SPEAKERS = tuple(str(9001 + i) for i in range(N_SPK))
CLIPS_PER_SPK = 6
NO_SAD = ("9019", "9020")
R_TEST = 400


class AuxWorld:
    """합성 manifest, fold 5개, soft label, 설정, oof_predictions.csv."""

    def __init__(self, root, cfg):
        self.root = root
        rows = []
        for si, s in enumerate(SPEAKERS):
            labels = [0, 0, 1, 2, 3, 4] if s in NO_SAD else [(si + j) % 6 for j in range(CLIPS_PER_SPK)]
            for j, lab in enumerate(labels):
                cid = f"{s}_SYN_{j:02d}"
                rows.append([cid, f"SYN/{cid}.wav", s, "X", "0.8", lab, "1.0", "SYN", "XXX"])
        self.manifest_path = root / "manifest.csv"
        with open(self.manifest_path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(["clip_id", "wav_path", "speaker_id", "voice_vote", "agreement", "label_id", "duration_sec",
                        "sentence_code", "intended_emotion_code"])
            w.writerows(rows)
        self.folds_dir = root / "folds"
        self.folds_dir.mkdir()
        for f in range(5):
            test = SPEAKERS[4 * f:4 * f + 4]
            val = SPEAKERS[(4 * f + 4) % N_SPK:(4 * f + 4) % N_SPK + 4]
            train = [s for s in SPEAKERS if s not in test and s not in val]
            (self.folds_dir / f"fold_{f}.json").write_text(
                json.dumps({"fold_id": f, "train": train, "val": list(val), "test": list(test)}), encoding="utf-8")
        c = copy.deepcopy(cfg)
        c["training"]["seeds"] = list(SEEDS)
        c["data"]["n_folds"] = 5
        c["evaluation"]["bootstrap_resamples"] = R_TEST
        self.cfg_path = root / "config.yaml"
        self.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.cfg, raw = T.read_config(self.cfg_path)
        self.cfg_sha = sha256_bytes(raw)
        self.manifest = load_manifest(self.cfg, path=self.manifest_path, verify_meta=False)
        self.folds = {f.fold_id: f for f in load_folds(self.cfg, self.manifest, self.folds_dir, verify_meta=False)}
        self.soft_labels_path = write_soft_labels(root / "soft_labels.csv", self.cfg, [(r[0], r[5]) for r in rows])
        self.sources = AM.AuxSources(manifest_path=self.manifest_path, folds_dir=self.folds_dir,
                                     soft_labels_path=self.soft_labels_path, verify_meta=False)
        self.names = list(self.cfg["labels"]["class_names"])
        self.columns = [*AM.OOF_ID_COLUMNS, *(f"prob_{n}" for n in self.names)]
        self.oof_rows = self._predictions()
        self.oof_path = root / "eval" / E.OOF_FILE
        self.write_oof(self.oof_rows)

    def _predictions(self):
        rng = np.random.default_rng(7)
        test_fold = {s: f for f, fo in self.folds.items() for s in fo.test}
        out = []
        for s in SEEDS:
            for m in E.MODELS:
                for f in range(5):
                    ids = [c for c in self.manifest.clip_ids if test_fold[self.manifest.speaker_of(c)] == f]
                    logits = rng.normal(0.0, 2.0, size=(len(ids), 6))
                    for i, c in enumerate(ids):  # 정답 쪽으로 조금 기울여 화자마다 Macro-F1이 다르게 한다
                        logits[i, self.manifest.label_of(c)] += rng.uniform(0.0, 3.0)
                    pr, pred = E.softmax64(logits), logits.argmax(1)
                    for i, c in enumerate(ids):
                        out.append([c, self.manifest.speaker_of(c), self.manifest.label_of(c), f, s, m, int(pred[i]),
                                    *pr[i].tolist()])
        return out

    def write_oof(self, rows, path=None):
        path = path or self.oof_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(E._csv_bytes(self.columns, rows))
        return path

    def run(self, *extra, oof=None, out=None):
        argv = ["--oof", str(oof or self.oof_path), "--config", str(self.cfg_path)]
        if out is not None:
            argv += ["--out", str(out)]
        return AM.main([*argv, *extra], sources=self.sources)

    # 독립 계산 (scikit-learn과 직접 계산)
    def arrays(self, seed, model):
        rows = {r[0]: r for r in self.oof_rows if r[4] == seed and r[5] == model}
        clips = list(self.manifest.clip_ids)
        pred = np.array([rows[c][6] for c in clips])
        prob = np.array([rows[c][7:] for c in clips], dtype=np.float64)
        return clips, pred, prob

    def soft(self):
        with open(self.soft_labels_path, newline="", encoding="utf-8") as fp:
            return {r["clip_id"]: [float(r[f"p_{c}"]) for c in self.cfg["labels"]["codes"]] for r in csv.DictReader(fp)}

    def speaker_f1(self, seed, model, all_classes=False):
        """화자 (길이, 문자열) 순의 scikit-learn Macro-F1 (zero_division 0). labels는 그 화자의 정답에 있는 감정이다.
        all_classes이면 주 지표처럼 0..5 전체 (규칙 비교용)."""
        clips, pred, _ = self.arrays(seed, model)
        out = []
        for s in sorted(SPEAKERS, key=lambda x: (len(x), x)):
            sel = [i for i, c in enumerate(clips) if self.manifest.speaker_of(c) == s]
            yt = [self.manifest.label_of(clips[i]) for i in sel]
            labels = list(range(6)) if all_classes else sorted(set(yt))
            out.append(f1_score(yt, pred[sel], labels=labels, average="macro", zero_division=0))
        return np.array(out)

    def clip_ce(self, seed, model):
        clips, _, prob = self.arrays(seed, model)
        q = self.soft()
        return np.array([-sum(q[c][j] * math.log(max(prob[i, j], 1e-12)) for j in range(6))
                         for i, c in enumerate(clips)])


@pytest.fixture
def world(tmp_path, cfg):
    return AuxWorld(tmp_path, cfg)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- 손으로 계산한 값 ----------
def test_n_bottom_rule():
    assert AM.n_bottom(91) == 9
    assert [AM.n_bottom(n) for n in (1, 5, 9, 10, 19, 20, 100)] == [1, 1, 1, 1, 1, 2, 10]


def test_per_speaker_macro_f1_known_values():
    # 화자별 Macro-F1은 그 화자의 정답에 있는 감정(support > 0)의 F1_c = 2 tp / (support + n_pred)만 평균한다.
    # 화자 0: 6개 감정 모두 맞음 -> 1.
    # 화자 1: 정답에 감정 5가 없고 나머지는 모두 맞음 -> 정답 감정 5개 모두 1 -> 1 (6개 전체 평균이면 5/6).
    # 화자 2: 6개 감정, 감정 0 하나를 1로 틀림 -> F1_0 = 0, F1_1 = 2 x 1 / (1 + 2) = 2/3, 나머지 1 -> (2/3 + 4) / 6 = 7/9.
    # 화자 3: 정답 0 0 1 2 3 4 (감정 5 없음), 두 번째 0을 정답에 없는 5로 예측 -> F1_0 = 2 x 1 / (2 + 1) = 2/3, 감정 1~4는 1.
    #         감정 5는 평균에 넣지 않는다 -> (2/3 + 4) / 5 = 14/15 (6개 전체 평균이면 7/9).
    # 화자 4: 정답 0 0 0 1 1 1 (감정 2~5 없음), 예측 0 0 4 1 1 5 -> F1_0 = F1_1 = 2 x 2 / (3 + 2) = 4/5 -> 4/5 (전체면 4/15).
    y = [0, 1, 2, 3, 4, 5] + [0, 0, 1, 2, 3, 4] + [0, 1, 2, 3, 4, 5] + [0, 0, 1, 2, 3, 4] + [0, 0, 0, 1, 1, 1]
    p = [0, 1, 2, 3, 4, 5] + [0, 0, 1, 2, 3, 4] + [1, 1, 2, 3, 4, 5] + [0, 5, 1, 2, 3, 4] + [0, 0, 4, 1, 1, 5]
    g = [0] * 6 + [1] * 6 + [2] * 6 + [3] * 6 + [4] * 6
    f1 = AM.per_speaker_macro_f1(y, p, g, 5, 6)
    assert f1 == pytest.approx([1.0, 1.0, 7 / 9, 14 / 15, 4 / 5], abs=1e-15)
    for i in range(5):  # scikit-learn에 그 화자의 정답 감정만 labels로 준 값과 같다
        sel = [j for j in range(len(g)) if g[j] == i]
        yt, yp = [y[j] for j in sel], [p[j] for j in sel]
        assert f1[i] == pytest.approx(f1_score(yt, yp, labels=sorted(set(yt)), average="macro", zero_division=0),
                                      abs=1e-15)
    assert AM.bottom_mean(f1, 1) == pytest.approx(7 / 9, abs=1e-15)
    assert AM.bottom_mean(f1, 2) == pytest.approx((7 / 9 + 4 / 5) / 2, abs=1e-15)
    # 같은 화자가 두 번 뽑힌 bootstrap 표본도 정렬한 앞 k개 평균이다
    assert AM.bottom_mean(f1[np.array([[0, 2, 2], [0, 4, 4]])], 2) == pytest.approx([7 / 9, 4 / 5], abs=1e-15)
    with pytest.raises(E.EvalError, match="표본이 없는 화자"):
        AM.per_speaker_macro_f1(y, p, g, 6, 6)


def test_clip_cross_entropy_known_values():
    z = [0.0] * 4
    q = np.array([[1.0, 0.0, *z], [0.5, 0.5, *z], [0.0, 1.0, *z]])
    p = np.array([[0.5, 0.5, *z], [0.25, 0.75, *z], [1.0, 0.0, *z]])
    ce = AM.clip_cross_entropy(q, p)
    assert ce == pytest.approx([math.log(2), -(0.5 * math.log(0.25) + 0.5 * math.log(0.75)), -math.log(1e-12)],
                               abs=1e-12)
    assert ce[2] == pytest.approx(27.631021115928547, abs=1e-12)  # p 0은 1e-12로 자른다


def test_mean_with_boot_weights_by_draw_counts():
    # 화자 0: clip 2개(값 1, 2), 화자 1: clip 1개(값 4)
    pt, bt = AM.mean_with_boot([1.0, 2.0, 4.0], [0, 0, 1], 2, np.array([[2, 0], [0, 2], [1, 1]]))
    assert pt == pytest.approx(7 / 3, abs=1e-15)
    assert bt == pytest.approx([1.5, 4.0, 7 / 3], abs=1e-15)


# ---------- 합성 world 전체 ----------
def test_point_values_match_independent_computation(world, tmp_path):
    out = tmp_path / "res" / "aux.json"
    assert world.run(out=out) == AM.EXIT_OK
    res = _read(out)
    k = AM.n_bottom(N_SPK)
    assert k == 2
    bf, ce = res["metrics"][AM.BOTTOM_F1], res["metrics"][AM.VOTE_CE]
    assert bf["k"] == k and bf["n_speakers"] == N_SPK
    assert bf["speakers_by_n_label_classes"] == {"5": 2, "6": N_SPK - 2}
    want = {AM.BOTTOM_F1: {}, AM.VOTE_CE: {}}
    for s in SEEDS:
        for m in E.MODELS:
            want[AM.BOTTOM_F1][(s, m)] = float(np.sort(world.speaker_f1(s, m))[:k].mean())
            want[AM.VOTE_CE][(s, m)] = float(world.clip_ce(s, m).mean())
    for name, got in ((AM.BOTTOM_F1, bf), (AM.VOTE_CE, ce)):
        for s in SEEDS:
            a, b = want[name][(s, "A")], want[name][(s, "B")]
            assert got["A"]["by_seed"][str(s)] == pytest.approx(a, abs=1e-12)
            assert got["B"]["by_seed"][str(s)] == pytest.approx(b, abs=1e-12)
            assert got["B_minus_A"]["by_seed"][str(s)] == pytest.approx(b - a, abs=1e-12)
        d = np.mean([want[name][(s, "B")] - want[name][(s, "A")] for s in SEEDS])
        assert got["B_minus_A"]["point_estimate"] == pytest.approx(d, abs=1e-12)
        for side in ("A", "B", "B_minus_A"):
            assert got[side]["n_resamples"] == R_TEST
            assert got[side]["ci_low"] <= got[side]["ci_high"]
    # 정답에 sadness가 없는 화자 9019, 9020은 정답 감정 5개만 평균한다: 6개 전체 평균의 6/5배 (없는 감정의 F1은 항상 0).
    # 6개 감정이 다 있는 화자는 두 규칙의 값이 같다.
    order = sorted(SPEAKERS, key=lambda x: (len(x), x))
    for s in SEEDS:
        for m in E.MODELS:
            f1, f1_all = world.speaker_f1(s, m), world.speaker_f1(s, m, all_classes=True)
            for i, spk in enumerate(order):
                assert f1[i] == pytest.approx(f1_all[i] * (6 / 5 if spk in NO_SAD else 1.0), abs=1e-12)
    assert "정답에 있는 감정만 평균" in bf["macro_f1_rule"] and "정답에 있는 감정만 평균" in bf["definition"]
    assert bf["better"] == "higher" and ce["better"] == "lower"
    assert res["inputs"]["oof_predictions_sha256"] == sha256_file(world.oof_path)
    assert res["inputs"]["predictions_meta"]["checked"] is False
    assert res["counts"] == {"clips": N_SPK * CLIPS_PER_SPK, "speakers": N_SPK, "seeds": 3, "n_folds": 5,
                             "oof_rows": N_SPK * CLIPS_PER_SPK * 6}


def test_bootstrap_uses_primary_scheme_and_is_deterministic(world, tmp_path):
    o1, o2 = tmp_path / "a.json", tmp_path / "b.json"
    assert world.run(out=o1) == AM.EXIT_OK
    assert world.run(out=o2) == AM.EXIT_OK
    assert o1.read_bytes() == o2.read_bytes()
    res = _read(o1)
    assert res["bootstrap"]["n_resamples"] == R_TEST and res["bootstrap"]["seed"] == 2026
    # 주 지표와 같은 추출: 화자 (길이, 문자열) 순, bootstrap_indices(K, R, evaluation.bootstrap_seed) 한 번
    order = sorted(SPEAKERS, key=lambda x: (len(x), x))
    idx = bootstrap_indices(N_SPK, R_TEST, 2026)
    counts = resample_counts(idx, N_SPK)
    clips = list(world.manifest.clip_ids)
    g = np.array([order.index(world.manifest.speaker_of(c)) for c in clips])
    sums_n = np.bincount(g, minlength=N_SPK).astype(float)
    k = AM.n_bottom(N_SPK)
    boot = {AM.BOTTOM_F1: {}, AM.VOTE_CE: {}}
    for s in SEEDS:
        for m in E.MODELS:
            boot[AM.BOTTOM_F1][(s, m)] = np.sort(world.speaker_f1(s, m)[idx], axis=1)[:, :k].mean(1)
            sums = np.bincount(g, weights=world.clip_ce(s, m), minlength=N_SPK)
            boot[AM.VOTE_CE][(s, m)] = (counts @ sums) / (counts @ sums_n)
    for name in (AM.BOTTOM_F1, AM.VOTE_CE):
        got = res["metrics"][name]
        diff = np.mean([boot[name][(s, "B")] - boot[name][(s, "A")] for s in SEEDS], axis=0)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        assert got["B_minus_A"]["ci_low"] == pytest.approx(lo, abs=1e-9)
        assert got["B_minus_A"]["ci_high"] == pytest.approx(hi, abs=1e-9)
        for m in E.MODELS:
            lo, hi = np.percentile(np.mean([boot[name][(s, m)] for s in SEEDS], axis=0), [2.5, 97.5])
            assert (got[m]["ci_low"], got[m]["ci_high"]) == (pytest.approx(lo, abs=1e-9), pytest.approx(hi, abs=1e-9))


def test_refuses_to_overwrite(world, tmp_path, capsys):
    out = tmp_path / "aux.json"
    out.write_bytes(b"keep")
    assert world.run(out=out) == AM.EXIT_REFUSED
    assert out.read_bytes() == b"keep"
    assert "덮어쓰지 않는다" in capsys.readouterr().err


def test_writes_nothing_without_out(world, tmp_path, capsys):
    before = sorted(p for p in tmp_path.rglob("*"))
    assert world.run() == AM.EXIT_OK
    assert sorted(p for p in tmp_path.rglob("*")) == before
    text = capsys.readouterr().out
    assert AM.BOTTOM_F1 in text and AM.VOTE_CE in text and "CI [" in text


def _drop_b_row(rows):
    i = next(i for i, r in enumerate(rows) if r[4] == 2027 and r[5] == "B")
    return rows[:i] + rows[i + 1:]


def _swap_b_clip(rows):  # B의 한 행이 다른 clip을 가리킨다 (A와 B의 clip 집합이 다르다)
    rows = [list(r) for r in rows]
    b = [r for r in rows if r[4] == 2026 and r[5] == "B"]
    b[0][0] = "9999_SYN_00"
    return rows


def _missing_seed(rows):
    return [r for r in rows if r[4] != 2028]


def _missing_fold(rows):
    return [r for r in rows if not (r[4] == 2026 and r[3] == 3)]


def _prob_sum(rows):
    rows = [list(r) for r in rows]
    rows[5][7] += 2e-4
    return rows


def _negative_prob(rows):
    rows = [list(r) for r in rows]
    rows[5][7], rows[5][8] = -0.01, rows[5][8] + rows[5][7] + 0.01
    return rows


def _extra_seed(rows):
    r = list(rows[0])
    r[4] = 2030
    return [*rows, r]


@pytest.mark.parametrize("edit,msg", [
    (_drop_b_row, "A와 B의 clip 집합이 다르다"),
    (_swap_b_clip, "A와 B의 clip 집합이 다르다"),
    (_missing_seed, "행이 없는 (seed, 모델)"),
    (_missing_fold, "fold [0, 1, 2, 4]"),
    (_prob_sum, "행 합이 1에서"),
    (_negative_prob, "음수"),
    (_extra_seed, "설정에 없는 seed나 모델"),
])
def test_refuses_mismatched_predictions(world, tmp_path, capsys, edit, msg):
    bad = world.write_oof(edit(world.oof_rows), tmp_path / "bad" / E.OOF_FILE)
    out = tmp_path / "aux.json"
    assert world.run(oof=bad, out=out) == AM.EXIT_REFUSED
    assert not out.exists()
    assert msg in capsys.readouterr().err


def test_refuses_wrong_columns(world, tmp_path, capsys):
    bad = tmp_path / "bad" / E.OOF_FILE
    bad.parent.mkdir()
    cols = world.columns[:7] + world.columns[8:] + world.columns[7:8]  # prob_ 열 순서가 다르다
    bad.write_bytes(E._csv_bytes(cols, [r[:7] + r[8:] + r[7:8] for r in world.oof_rows]))
    assert world.run(oof=bad) == AM.EXIT_REFUSED
    assert "predict의 열" in capsys.readouterr().err


def test_primary_check_rejects_row_from_wrong_fold(world, tmp_path, capsys):
    rows = [list(r) for r in world.oof_rows]
    for r in rows:  # A와 B 모두 같은 clip을 다른 fold로 옮긴다 (짝 검사는 통과, 주 지표의 test 화자 검사에서 멈춘다)
        if r[0] == "9001_SYN_00" and r[4] == 2026:
            r[3] = 1
    bad = world.write_oof(rows, tmp_path / "bad" / E.OOF_FILE)
    assert world.run(oof=bad) == AM.EXIT_REFUSED
    assert "test 화자가 아닌" in capsys.readouterr().err


def _write_meta(world, **change):
    meta = {"run_group": "final_p1", "eval_environment": {"commit": "c" * 40},
            "config": {"sha256": world.cfg_sha},
            "outputs_sha256": {E.OOF_FILE: sha256_file(world.oof_path)},
            "data": {"manifest_sha256": world.manifest.sha256,
                     "fold_file_sha256": {str(k): v.sha256 for k, v in sorted(world.folds.items())}}}
    for k, v in change.items():
        meta[k] = v
    (world.oof_path.parent / E.PRED_META).write_text(json.dumps(meta), encoding="utf-8")


def test_predictions_meta_checked_when_present(world, tmp_path):
    _write_meta(world)
    out = tmp_path / "aux.json"
    assert world.run(out=out) == AM.EXIT_OK
    pm = _read(out)["inputs"]["predictions_meta"]
    assert pm["checked"] is True and pm["run_group"] == "final_p1" and pm["prediction_code_commit"] == "c" * 40


@pytest.mark.parametrize("change,msg", [
    ({"outputs_sha256": {E.OOF_FILE: "0" * 64}}, "oof sha256"),
    ({"config": {"sha256": "0" * 64}}, "--config"),
])
def test_predictions_meta_mismatch_refused(world, tmp_path, capsys, change, msg):
    _write_meta(world, **change)
    out = tmp_path / "aux.json"
    assert world.run(out=out) == AM.EXIT_REFUSED
    assert not out.exists()
    assert msg in capsys.readouterr().err


def test_script_parses_as_python_311():
    src = (REPO / "scripts" / "aux_metrics.py").read_text(encoding="utf-8")
    ast.parse(src, feature_version=(3, 11))
    if hasattr(tokenize, "FSTRING_START"):
        assert fstring_311_problems(src) == []
