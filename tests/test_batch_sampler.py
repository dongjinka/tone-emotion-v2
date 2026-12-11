"""F. speaker-aware batch sampler와 batch plan (Stage 2).

합성 데이터(메모리 안의 Manifest와 Fold)로 구성 순서, 직사각형, 중복, 유효 anchor, cell queue, 결정성을 본다.
실제 manifest와 fold(manifests/만 읽는다)로 누수, 6 x 4 비율, 중단 기준, 저장과 읽기, 변조 탐지, DataLoader를 본다.
화자 선택 규칙은 설정의 채택 규칙(reuse_aware, 폭 4)이 기본이고, 옛 규칙(least_exposed)의 성질을 보는 테스트는 그 규칙으로
돌린다. 두 규칙 모두 plan 배열을 처음부터 따라가며 규칙을 따로 다시 계산하는 재생 검사를 한다.
pytest에서는 epoch 수를 줄인다 (45 epoch 전체는 고정값 회귀 검사 몇 개와 scripts/build_batch_plans.py 시험으로 한다).
캐시와 원본 WAV는 쓰지 않고 Dataset이 필요한 테스트는 실제 clip_id로 만든 작은 합성 캐시를 tmp에 쓴다.
"""
import builtins
import copy
import dataclasses
import hashlib
import importlib.util
import io
import json
import math
import random
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader

import src.batch_sampler as bsm
import src.losses as losses
from src.audio_features import LeakageError, LogMelCache, compute_norm_stats
from src.batch_sampler import (PAD, BatchPlanError, PlanBatchSampler, SamplerStopError, build_batch_plan, check_batch,
                               choose_config, load_batch_plan, make_cells, plan_file_names, sampler_settings)
from src.config import json_bytes, repo_path, sha256_bytes, write_or_check
from src.dataset import CremaLogMelDataset, Fold, Manifest, ManifestError, load_folds, load_manifest
from src.losses import sac_pair_counts, speaker_aware_contrastive_loss

SEED = 11
REAL_EPOCHS = 3
STEPS = {0: 196, 1: 196, 2: 197, 3: 196, 4: 197}  # ceil(train clip / 24), docs/plan.md 3.2절 표의 train clip 수


# ---------- 합성 데이터 ----------
def synth(train, others=None, fold_id=0):
    """train: {화자: {label: clip 수}}. others: {화자: (역할, {label: clip 수})}. 메모리 안의 Manifest와 Fold."""
    others = others or {"8901": ("val", {0: 2, 1: 2, 2: 1}), "8902": ("test", {0: 2, 3: 2})}
    rows = []
    for spk, cells in [*train.items(), *((s, c) for s, (_, c) in others.items())]:
        for lab, n in cells.items():
            rows += [(f"{spk}_L{lab}_{k:03d}", spk, lab) for k in range(n)]
    rows.sort()
    ids = tuple(r[0] for r in rows)
    m = Manifest(path=Path("synthetic.csv"), sha256=hashlib.sha256(repr(rows).encode()).hexdigest(), clip_ids=ids,
                 wav_path={c: f"SYN/{c}.wav" for c in ids}, speaker={c: s for c, s, _ in rows},
                 label={c: lab for c, _, lab in rows}, speakers=frozenset(s for _, s, _ in rows))
    role = {r: frozenset(s for s, (rr, _) in others.items() if rr == r) for r in ("val", "test")}
    f = Fold(fold_id=fold_id, train=frozenset(train), val=role["val"], test=role["test"],
             sha256=hashlib.sha256(f"fold{fold_id}/{sorted(train)}".encode()).hexdigest())
    return m, f


def spk(i):
    return str(8001 + i)


def world_6x4(fold_id=0):
    """화자 8명은 6감정 모두, cell 크기 1~5. 화자 8009는 감정 3이 없다."""
    train = {spk(i): {lab: 1 + (i + lab) % 5 for lab in range(6)} for i in range(8)}
    train[spk(8)] = {lab: 2 for lab in (0, 1, 2, 4, 5)}
    return synth(train, fold_id=fold_id)


def world_6x3():
    """화자 7명이 감정 0, 1, 2를 공유하고 나머지 감정은 하나씩이다. 감정 4개를 공유하는 화자는 3명 이하."""
    extra = [3, 3, 3, 4, 4, 5, 5]
    return synth({spk(i): {0: 2, 1: 1, 2: 3, extra[i]: 2} for i in range(7)})


def world_6x2():
    extra = [2, 2, 3, 3, 4, 5]
    return synth({spk(i): {0: 2, 1: 3, extra[i]: 1} for i in range(6)})


def world_4x3():
    return synth({spk(i): {lab: 2 for lab in range(6)} for i in range(5)})


def world_4x2():
    return synth({spk(i): {0: 3, 1: 2} for i in range(5)})


def world_all():
    """화자 7명이 모두 6감정을 다 가진다 (cell 크기 1~4, train 105 clip, epoch당 5 step). 어느 감정 조합에서나 모든
    화자가 후보이므로 화자 선택 규칙만으로 노출이 정해진다."""
    return synth({spk(i): {lab: 1 + (i + lab) % 4 for lab in range(6)} for i in range(7)})


def relaxed(cfg, **sampler):
    """중단 기준 크기를 1로 낮춘 설정 사본 (fallback 구성 자체를 보려고)."""
    c = copy.deepcopy(cfg)
    c["sampler"]["stop_min_batch_size"] = 1
    c["sampler"].update(sampler)
    return c


def with_rule(cfg, order, band=None):
    """화자 선택 규칙을 바꾼 설정 사본. band가 None이면 설정의 speaker_band_width를 그대로 둔다."""
    c = copy.deepcopy(cfg)
    c["sampler"]["speaker_order"] = order
    if band is not None:
        c["sampler"]["speaker_band_width"] = band
    return c


def replay_violations(m, f, plan, order, band=None, drawn_scope="plan", app_scope="epoch"):
    """plan 배열을 처음부터 따라가며 화자 선택 규칙을 다시 계산한다. 규칙을 어긴 batch의 (epoch, step) 목록.

    batch마다 고른 화자의 정렬 기준 최댓값이 고르지 않은 후보 화자(그 감정 조합의 cell이 모두 있는 train 화자)의 최솟값
    이하여야 한다. 기준은 지시문 4.2절의 정의대로 manifest, fold, plan 배열에서만 따로 센다 (_generate의 내부 상태를 쓰지
    않는다).
      least_exposed: 이번 epoch 화자 노출 수(clip 수)
      reuse_aware:   (이번 epoch 출현 수(batch 수) // band, max over e of Fraction(drawn[(s, e)] + 1, cell 크기))
    drawn_scope와 app_scope는 정의를 일부러 바꿔 보는 데만 쓴다 ("plan": plan 내내 이어 센다, "epoch": epoch마다 되돌린다).
    """
    size = Counter((m.speaker[c], m.label[c]) for c in m.clips_of(f.train))
    speakers = sorted(f.train)
    drawn, app, bad = Counter(), Counter(), []
    for e in range(plan.epochs):
        exp = Counter()
        if app_scope == "epoch":
            app = Counter()
        if drawn_scope == "epoch":
            drawn = Counter()
        for st, rows in enumerate(plan.rows(e)):
            clips = [m.clip_ids[r] for r in rows]
            es = sorted({m.label[c] for c in clips})
            chosen = {m.speaker[c] for c in clips}
            cands = [s for s in speakers if all((s, x) in size for x in es)]
            assert chosen <= set(cands), (e, st)

            def key(s):
                if order == "least_exposed":
                    return exp[s]
                return app[s] // band, max(Fraction(drawn[(s, x)] + 1, size[(s, x)]) for x in es)

            others = [s for s in cands if s not in chosen]
            if others and max(map(key, chosen)) > min(map(key, others)):
                bad.append((e, st))
            for c in clips:
                drawn[(m.speaker[c], m.label[c])] += 1
                exp[m.speaker[c]] += 1
            app.update(chosen)
    return bad


def batch_shape(m, rows):
    clips = [m.clip_ids[r] for r in rows]
    return len({m.speaker[c] for c in clips}), len({m.label[c] for c in clips})


def all_batches(plan):
    return [rows for e in range(plan.epochs) for rows in plan.rows(e)]


# ---------- 구성 순서 ----------
@pytest.mark.parametrize("world,expected", [(world_6x4, (6, 4)), (world_6x3, (6, 3)), (world_6x2, (6, 2)),
                                            (world_4x3, (4, 3)), (world_4x2, (4, 2))])
def test_fallback_order(cfg, world, expected):
    m, f = world()
    rcfg = relaxed(cfg)
    n_spk, n_emo, _ = choose_config(make_cells(m, f, m.clips_of(f.train)), sampler_settings(rcfg))
    assert (n_spk, n_emo) == expected
    plan = build_batch_plan(rcfg, m, f, SEED, epochs=3)
    counts = plan.meta["stats"]["config_counts"]
    assert counts == {k: (plan.meta["n_batches"] if k == f"{n_spk}x{n_emo}" else 0) for k in counts}
    assert list(counts) == ["6x4", "6x3", "6x2", "4x3", "4x2"]
    for rows in all_batches(plan):
        a, b = batch_shape(m, rows)
        assert (a, b) == expected and len(rows) == a * b and a >= 2 and b >= 2


@pytest.mark.parametrize("world", [world_6x2, world_4x3, world_4x2])
def test_small_batches_fail_stop_criterion(cfg, world):
    """기본 중단 기준(크기 18 이상이 90% 이상)을 못 채우면 plan을 만들지 않는다."""
    m, f = world()
    with pytest.raises(SamplerStopError, match="중단 기준"):
        build_batch_plan(cfg, m, f, SEED, epochs=2)


def test_6x3_passes_default_stop_criterion(cfg):
    m, f = world_6x3()
    plan = build_batch_plan(cfg, m, f, SEED, epochs=2)
    assert plan.meta["stop_criterion"]["passed"]
    assert plan.meta["stats"]["batch_size_counts"] == {"18": plan.meta["n_batches"]}


@pytest.mark.parametrize("train", [
    {spk(i): {lab: 2 for lab in range(6)} for i in range(3)},   # 화자 3명
    {spk(i): {i % 6: 3} for i in range(8)},                      # 화자마다 감정 하나
    {spk(i): {0: 2, 1: 2} if i < 3 else {2: 2, 3: 2} for i in range(6)},  # 두 감정을 공유하는 화자가 3명씩
])
def test_impossible_raises(cfg, train):
    m, f = synth(train)
    with pytest.raises(RuntimeError, match="만들 수 없다") as e:
        build_batch_plan(relaxed(cfg), m, f, SEED, epochs=1)
    assert not isinstance(e.value, SamplerStopError)


@pytest.mark.parametrize("change", [
    {"fallback": [[6, 3], [1, 2]]}, {"fallback": [[6, 3], [4, 1]]}, {"min_speakers": 1}, {"min_emotions": 1},
    {"n_emotions": 7}, {"fallback": [[6, 4]]}, {"stop_min_fraction": 0.0}, {"stop_min_fraction": 1.5},
    {"rng_stream": ""}, {"n_speakers": 6.0},
])
def test_bad_sampler_config(cfg, change):
    c = copy.deepcopy(cfg)
    c["sampler"].update(change)
    with pytest.raises(ValueError):
        sampler_settings(c)


def test_config_order_is_target_then_fallback(cfg):
    s = sampler_settings(cfg)
    assert s["configs"] == [[6, 4], [6, 3], [6, 2], [4, 3], [4, 2]]
    assert s["target_batch_size"] == s["width"] == 24 and s["stop_min_batch_size"] == 18
    assert s["stop_min_fraction"] == 0.9 and s["min_speakers"] == s["min_emotions"] == 2
    # 채택 규칙과 확정 seed (2026-12-09)
    assert s["speaker_order"] == "reuse_aware" and s["speaker_band_width"] == 4
    assert cfg["training"]["seeds"] == [2026, 2027, 2028]


@pytest.mark.parametrize("change", [
    {"speaker_order": "random"}, {"speaker_order": "REUSE_AWARE"}, {"speaker_order": None},
    {"speaker_order": ["reuse_aware"]}, {"speaker_band_width": 0}, {"speaker_band_width": -1},
    {"speaker_band_width": True}, {"speaker_band_width": 4.0}, {"speaker_band_width": "4"},
    {"speaker_band_width": None},
])
def test_bad_speaker_order_config(cfg, change):
    c = copy.deepcopy(cfg)
    c["sampler"].update(change)
    with pytest.raises(ValueError, match="speaker_"):
        sampler_settings(c)


@pytest.mark.parametrize("key", ["speaker_order", "speaker_band_width"])
def test_missing_speaker_order_key_rejected(cfg, key):
    """규칙과 폭에는 기본값이 없다 (값은 configs/에 둔다)."""
    c = copy.deepcopy(cfg)
    del c["sampler"][key]
    with pytest.raises(ValueError, match=key):
        sampler_settings(c)


@pytest.mark.parametrize("band", [4, 1, 2, None, 0, "x", "missing"])
def test_least_exposed_band_width_is_none(cfg, band):
    """least_exposed는 폭을 쓰지 않으므로 설정에 어떤 값이 있어도 None이다 (옛 규칙의 plan이 폭 값에 따라 달라 보이지 않게)."""
    c = with_rule(cfg, "least_exposed")
    if band == "missing":
        del c["sampler"]["speaker_band_width"]
    else:
        c["sampler"]["speaker_band_width"] = band
    s = sampler_settings(c)
    assert s["speaker_order"] == "least_exposed" and s["speaker_band_width"] is None
    assert sampler_settings(with_rule(cfg, "reuse_aware", 1))["speaker_band_width"] == 1


# ---------- batch 내용 ----------
def test_batches_unique_rectangular_and_valid(cfg):
    m, f = world_6x4()
    plan = build_batch_plan(cfg, m, f, SEED, epochs=4)
    lab = torch.tensor([m.label[c] for c in m.clip_ids])
    spk_code = {s: i for i, s in enumerate(sorted(m.speakers))}
    spk_t = torch.tensor([spk_code[m.speaker[c]] for c in m.clip_ids])
    used_missing = 0
    for rows in all_batches(plan):
        assert len(rows) == 24 and len(set(rows)) == 24
        clips = [m.clip_ids[r] for r in rows]
        assert all(m.speaker[c] in f.train for c in clips)
        cells = {(m.speaker[c], m.label[c]) for c in clips}
        speakers, emos = {s for s, _ in cells}, {e for _, e in cells}
        assert len(cells) == 24 and len(speakers) == 6 and len(emos) == 4  # 직사각형
        p, n = sac_pair_counts(lab[rows], spk_t[rows])
        assert (p == 5).all() and (n == 3).all()
        if spk(8) in speakers:
            used_missing += 1
            assert 3 not in emos
    assert used_missing > 0  # 감정 하나가 없는 화자도 그 감정이 없는 조합으로 쓰인다
    st = plan.meta["stats"]
    assert st["all_anchors_valid"] and st["valid_anchor_fraction_min"] == 1.0
    assert st["mean_positive_count"] == 5.0 and st["mean_negative_count"] == 3.0


@pytest.mark.parametrize("order", ["reuse_aware", "least_exposed"])
def test_cell_pool_not_reused_before_exhausted(cfg, order):
    """cell마다 뽑힌 순서를 cell 크기로 끊으면 각 묶음에 같은 clip이 없고, 꽉 찬 묶음은 cell 전체다."""
    m, f = world_6x4()
    plan = build_batch_plan(with_rule(cfg, order), m, f, SEED, epochs=6)
    cells = make_cells(m, f, m.clips_of(f.train))
    seq = defaultdict(list)
    for rows in all_batches(plan):  # 한 batch에는 cell마다 clip이 많아야 하나이므로 batch 순서가 곧 뽑힌 순서다
        for r in rows:
            c = m.clip_ids[r]
            seq[(m.speaker[c], m.label[c])].append(r)
    assert set(seq) <= set(cells)
    reused = 0
    for cell, drawn in seq.items():
        size = len(cells[cell])
        for k in range(0, len(drawn), size):
            chunk = drawn[k:k + size]
            assert len(set(chunk)) == len(chunk), cell
            if len(chunk) == size:
                assert sorted(chunk) == cells[cell]
        reused += len(drawn) > size
    assert reused > 0  # 여러 번 순환한 cell이 있어야 의미 있는 검사다


def test_class_exposure_reset_each_epoch_and_balanced(cfg):
    """클래스 노출은 epoch마다 다시 세고, 한 epoch 안에서 감정별 노출 차이가 작다."""
    m, f = world_6x4()
    plan = build_batch_plan(cfg, m, f, SEED, epochs=3)
    for e in range(3):
        counts = np.bincount([m.label[m.clip_ids[r]] for rows in plan.rows(e) for r in rows], minlength=6)
        assert counts.max() - counts.min() <= 6  # batch 하나(감정마다 화자 6명) 차이 이하


def speaker_counts_by_step(m, f, plan, e):
    """epoch e에서 step마다 누적한 train 화자별 clip 수 [step, 화자]."""
    col = {s: k for k, s in enumerate(sorted(f.train))}
    out = np.zeros((plan.steps_per_epoch, len(col)), dtype=np.int64)
    cur = np.zeros(len(col), dtype=np.int64)
    for st, rows in enumerate(plan.rows(e)):
        for r in rows:
            cur[col[m.speaker[m.clip_ids[r]]]] += 1
        out[st] = cur
    return out


def test_speakers_least_exposed_first(cfg):
    """least_exposed: 화자는 이번 epoch 노출이 적은 순으로 고른다 (프로토콜 6.4 마지막 문단, 옛 규칙).

    모든 화자가 모든 감정 조합의 후보이면 epoch 안 어느 step에서나 화자별 clip 수 차이가 한 번 뽑힘(감정 4개) 이하다.
    많은 순으로 고르거나 정렬을 빼면 깨진다.
    """
    m, f = world_all()
    plan = build_batch_plan(with_rule(cfg, "least_exposed"), m, f, SEED, epochs=20)
    n_emo = cfg["sampler"]["n_emotions"]
    for e in range(plan.epochs):
        c = speaker_counts_by_step(m, f, plan, e)
        assert (c % n_emo == 0).all()  # 화자 하나를 고르면 감정마다 clip 하나씩
        gap = c.max(1) - c.min(1)
        assert gap.max() <= n_emo, (e, gap.tolist())


def test_speaker_exposure_reset_each_epoch(cfg):
    """least_exposed: 화자 노출은 epoch마다 0에서 다시 센다 (옛 규칙).

    epoch당 뽑힘 수(step 수 x 6)가 화자 수 7의 배수가 아니어서 epoch 끝마다 한 번 더 뽑힌 화자가 생긴다. 노출을 이어 세면
    그 화자가 다음 epoch에 덜 뽑혀 epoch 안 화자별 뽑힘 수가 두 번까지 벌어진다. 다시 세면 모든 epoch에서 화자별 뽑힘
    수는 floor(뽑힘 수 / 7)이거나 그보다 하나 많다.
    """
    m, f = world_all()
    plan = build_batch_plan(with_rule(cfg, "least_exposed"), m, f, SEED, epochs=20)
    n_spk, n_emo = len(f.train), cfg["sampler"]["n_emotions"]
    picks = plan.steps_per_epoch * cfg["sampler"]["n_speakers"]
    assert picks % n_spk != 0  # 이 조건이어야 검사가 의미 있다
    q, r = divmod(picks, n_spk)
    for e in range(plan.epochs):
        got = sorted((speaker_counts_by_step(m, f, plan, e)[-1] // n_emo).tolist())
        assert got == [q] * (n_spk - r) + [q + 1] * r, (e, got)


# ---------- 화자 선택 규칙의 재생 검사 ----------
@pytest.mark.parametrize("order,band", [("reuse_aware", 4), ("least_exposed", None)])
@pytest.mark.parametrize("world", [world_6x4, world_all, world_6x3])
def test_speaker_rule_replay_synthetic(cfg, world, order, band):
    """plan을 처음부터 따라가며 다시 계산한 기준으로 보면 batch마다 고른 화자가 고르지 않은 후보보다 앞선다.

    다른 규칙의 기준으로 다시 계산하면 어긋나는 batch가 있다 (검사가 규칙을 구별한다).
    """
    m, f = world()
    plan = build_batch_plan(with_rule(cfg, order, band), m, f, SEED, epochs=20)
    assert plan.meta["sampler"]["speaker_order"] == order and plan.meta["sampler"]["speaker_band_width"] == band
    assert replay_violations(m, f, plan, order, band) == []
    other, other_band = ("least_exposed", None) if order == "reuse_aware" else ("reuse_aware", 4)
    assert replay_violations(m, f, plan, other, other_band)


@pytest.mark.parametrize("order", ["reuse_aware", "least_exposed"])
def test_speaker_rule_replay_real(cfg, real_manifest, real_folds, real_plans, order):
    """실제 manifest의 5개 fold 모두 (seed 11, 3 epoch)."""
    band = cfg["sampler"]["speaker_band_width"] if order == "reuse_aware" else None
    for f in real_folds:
        plan = (real_plans[f.fold_id] if order == "reuse_aware" else
                build_batch_plan(with_rule(cfg, order), real_manifest, f, SEED, epochs=REAL_EPOCHS))
        assert plan.meta["sampler"]["speaker_order"] == order
        assert replay_violations(real_manifest, f, plan, order, band) == [], f.fold_id


@pytest.fixture(scope="module")
def reuse_sources(cfg, real_manifest, real_folds, real_plans):
    """reuse_aware(폭 4) plan: 합성(world_6x4, 20 epoch)과 실제 fold 0(seed 11, 3 epoch)."""
    m, f = world_6x4()
    return {"synthetic": (m, f, build_batch_plan(cfg, m, f, SEED, epochs=20)),
            "real": (real_manifest, real_folds[0], real_plans[0])}


@pytest.mark.parametrize("source", ["synthetic", "real"])
def test_reuse_aware_drawn_spans_epochs(reuse_sources, source):
    """drawn은 plan 시작부터 센다. epoch마다 0으로 되돌린 정의로 다시 계산하면 어긋나는 batch가 있다."""
    m, f, plan = reuse_sources[source]
    assert plan.epochs >= 3
    assert replay_violations(m, f, plan, "reuse_aware", 4) == []
    assert replay_violations(m, f, plan, "reuse_aware", 4, drawn_scope="epoch")


@pytest.mark.parametrize("source", ["synthetic", "real"])
def test_reuse_aware_appearance_reset_each_epoch(reuse_sources, source):
    """화자 출현 수는 epoch마다 0에서 다시 센다. plan 내내 이어 센 정의로 다시 계산하면 어긋나는 batch가 있다."""
    m, f, plan = reuse_sources[source]
    assert replay_violations(m, f, plan, "reuse_aware", 4) == []
    assert replay_violations(m, f, plan, "reuse_aware", 4, app_scope="plan")


@pytest.mark.parametrize("source", ["synthetic", "real"])
def test_reuse_aware_band_width_used(cfg, real_manifest, real_folds, source):
    """폭 1과 4의 plan은 다르고 각 plan은 자기 폭의 재생 검사만 통과한다 (폭이 실제로 쓰인다)."""
    if source == "synthetic":
        m, f = world_6x4()
        epochs = 6
    else:
        m, f, epochs = real_manifest, real_folds[0], REAL_EPOCHS
    plans = {w: build_batch_plan(with_rule(cfg, "reuse_aware", w), m, f, SEED, epochs=epochs) for w in (1, 4)}
    assert not np.array_equal(plans[1].batches, plans[4].batches)
    for w, plan in plans.items():
        assert plan.meta["sampler"]["speaker_band_width"] == w
        assert replay_violations(m, f, plan, "reuse_aware", w) == []
        assert replay_violations(m, f, plan, "reuse_aware", 5 - w)  # 다른 폭(4 또는 1)


def test_reuse_ratio_exact_where_float_fails():
    """r(s)는 유리수로 정확히 계산하고 비교한다.

    실제 데이터에서는 cell 크기와 추출 수가 작아 float 나눗셈으로도 순서가 같다. 그래서 추출 수를 2^55 근처로 직접 넣어
    float로는 같거나(Python 나눗셈) 뒤집히는(numpy float64) 두 경우를 만든다.
      tie: A는 2^55 / 1, B는 (2^56 + 1) / 2 = 2^55 + 1/2. float로는 같다.
      뒤집힘: A는 (2^55 + 12) / 1, B는 (3 * 2^55 + 37) / 3 = 2^55 + 12 + 1/3. numpy float64로는 A가 더 크다.
    두 경우 모두 A < B이므로 B를 먼저 넣고 정렬해도 A가 앞에 와야 한다.
    """
    k = 2 ** 55
    cells = {("A", 0): [0], ("A", 1): [1, 2], ("B", 0): [3, 4], ("B", 1): [5, 6, 7]}
    for drawn, (na, da), (nb, db) in [
        ({("A", 0): k - 1, ("A", 1): 0, ("B", 0): 2 * k, ("B", 1): 0}, (k, 1), (2 * k + 1, 2)),
        ({("A", 0): k + 11, ("A", 1): 0, ("B", 0): 0, ("B", 1): 3 * k + 36}, (k + 12, 1), (3 * k + 37, 3)),
    ]:
        ra, rb = (bsm._reuse_ratio(drawn, cells, s, (0, 1)) for s in ("A", "B"))
        assert ra == Fraction(na, da) and rb == Fraction(nb, db) and ra < rb
        assert isinstance(ra, Fraction) and isinstance(rb, Fraction)
        fa, fb = float(np.float64(na) / np.float64(da)), float(np.float64(nb) / np.float64(db))
        assert fa >= fb and not (na / da < nb / db)  # float로는 A < B를 알 수 없다
        assert sorted(["B", "A"], key=lambda s: (0, bsm._reuse_ratio(drawn, cells, s, (0, 1)))) == ["A", "B"]


def test_generate_compares_reuse_ratio_exactly(cfg, monkeypatch):
    """생성 중 화자 정렬이 r을 정확히 비교한다.

    _reuse_ratio에 같은 상수 2^60을 더해도 정확히 비교하면 순서가 그대로라 plan이 같다. float로 바꿔 비교하면 2^60 근처의
    간격(256)보다 작은 차이가 사라져 plan이 달라진다 (이 검사가 float 비교를 구별한다는 확인).
    """
    m, f = world_6x4()
    base = build_batch_plan(cfg, m, f, SEED, epochs=6)
    real = bsm._reuse_ratio
    monkeypatch.setattr(bsm, "_reuse_ratio", lambda *a: real(*a) + 2 ** 60)
    assert np.array_equal(build_batch_plan(cfg, m, f, SEED, epochs=6).batches, base.batches)
    monkeypatch.setattr(bsm, "_reuse_ratio", lambda *a: float(real(*a) + 2 ** 60))
    assert not np.array_equal(build_batch_plan(cfg, m, f, SEED, epochs=6).batches, base.batches)


def test_steps_per_epoch(cfg):
    for world, rcfg in ((world_6x4, cfg), (world_4x2, relaxed(cfg))):
        m, f = world()
        n_train = len(m.clips_of(f.train))
        plan = build_batch_plan(rcfg, m, f, SEED, epochs=2)
        assert plan.steps_per_epoch == math.ceil(n_train / 24) == plan.batches.shape[1]
        assert plan.batches.shape == (2, plan.steps_per_epoch, 24) and len(plan.rows(1)) == plan.steps_per_epoch


@pytest.mark.parametrize("order", ["reuse_aware", "least_exposed"])
def test_deterministic_and_seed_dependent(cfg, order):
    cfg = with_rule(cfg, order)
    m, f = world_6x4()
    before = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    a = build_batch_plan(cfg, m, f, SEED, epochs=3)
    b = build_batch_plan(cfg, m, f, SEED, epochs=3)
    c = build_batch_plan(cfg, m, f, SEED + 1, epochs=3)
    assert random.getstate() == before[0]  # 전역 난수 상태를 바꾸지 않는다
    np_state = np.random.get_state()
    assert np_state[0] == before[1][0] and np.array_equal(np_state[1], before[1][1]) and np_state[2:] == before[1][2:]
    assert torch.equal(torch.get_rng_state(), before[2])
    assert a.data_bytes == b.data_bytes and a.meta_bytes == b.meta_bytes
    assert a.data_bytes != c.data_bytes and not np.array_equal(a.batches, c.batches)
    # 앞 epoch는 epoch 수와 관계없이 같다 (뒤 epoch가 앞을 바꾸지 않는다)
    d = build_batch_plan(cfg, m, f, SEED, epochs=2)
    assert np.array_equal(d.batches, a.batches[:2])
    # fold 번호도 난수 stream에 들어간다 (같은 manifest와 train 화자, fold 번호만 다르다)
    m2, f2 = world_6x4(fold_id=1)
    assert m2.sha256 == m.sha256 and f2.train == f.train
    assert not np.array_equal(build_batch_plan(cfg, m2, f2, SEED, epochs=3).batches, a.batches)


def test_make_cells_only_train(cfg):
    m, f = world_6x4()
    train = m.clips_of(f.train)
    cells = make_cells(m, f, train)
    assert sum(len(v) for v in cells.values()) == len(train)
    for role in ("val", "test"):
        other = m.clips_of(f.speakers(role))
        with pytest.raises(LeakageError):
            make_cells(m, f, train + other[:1])
    with pytest.raises(ManifestError):
        make_cells(m, f, train + ["9999_XXX_000"])
    with pytest.raises(ValueError):
        make_cells(m, f, train + train[:1])


def test_check_batch_direct():
    """check_batch: 같은 clip 중복, negative 없는 anchor, positive 없는 anchor를 각각 거부한다."""
    # 행 번호: 0~3은 화자 0, 1 x 감정 0, 1 직사각형, 4~7은 화자가 모두 다르다, 8~10은 화자 하나, 11은 화자 7의 감정 2
    lab = np.array([0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 2, 2], dtype=np.int64)
    spk_ = np.array([0, 0, 1, 1, 2, 3, 4, 5, 6, 6, 6, 7], dtype=np.int64)
    check_batch([0, 1, 2, 3], lab, spk_)  # 모든 anchor가 |P| 1, |N| 1
    check_batch([3, 0, 2, 1], lab, spk_)  # 순서와 무관
    with pytest.raises(RuntimeError, match="batch 안에 같은 clip이 두 번 있다"):
        check_batch([0, 1, 2, 3, 0], lab, spk_)
    for rows in ([4, 5, 6, 7],      # negative 없음: |P| 1, |N| 0
                 [8, 9, 10],        # positive 없음: |P| 0, |N| 2
                 [0, 1, 2, 3, 11]):  # anchor 하나(행 11)만 |P| 0, |N| 0
        with pytest.raises(RuntimeError, match="positive나 negative가 없는 anchor가 있다"):
            check_batch(rows, lab, spk_)


def test_generation_checks_every_batch(cfg, monkeypatch):
    """생성 중 batch마다 check_batch를 부르고, 검사한 batch가 그대로 plan에 들어간다."""
    calls = []
    real = bsm.check_batch

    def counting(rows, row_label, row_speaker):
        calls.append(list(rows))
        return real(rows, row_label, row_speaker)

    monkeypatch.setattr(bsm, "check_batch", counting)
    m, f = world_6x4()
    plan = build_batch_plan(cfg, m, f, SEED, epochs=3)
    assert len(calls) == plan.epochs * plan.steps_per_epoch
    assert calls == [rows for e in range(plan.epochs) for rows in plan.rows(e)]


def test_check_uses_sac_mask_function(cfg, monkeypatch):
    """sampler의 anchor 검사는 SAC와 같은 mask 함수를 쓴다. 그 함수를 망가뜨리면 생성 중 check_batch에서 멈춘다
    (생성 뒤 통계의 중단 기준(SamplerStopError)까지 가지 않는다)."""
    real = losses.sac_masks

    def broken(labels, speaker_ids):
        pos, neg = real(labels, speaker_ids)
        return pos, torch.zeros_like(neg)

    monkeypatch.setattr(losses, "sac_masks", broken)
    m, f = world_6x4()
    with pytest.raises(RuntimeError, match="positive나 negative가 없는 anchor가 있다") as e:
        build_batch_plan(cfg, m, f, SEED, epochs=1)
    assert not isinstance(e.value, SamplerStopError)


# ---------- 실제 manifest와 fold ----------
@pytest.fixture(scope="module")
def real_folds(cfg, real_manifest):
    return load_folds(cfg, real_manifest)


@pytest.fixture(scope="module")
def real_plans(cfg, real_manifest, real_folds):
    return {f.fold_id: build_batch_plan(cfg, real_manifest, f, SEED, epochs=REAL_EPOCHS) for f in real_folds}


def test_real_plans_train_only_and_6x4(cfg, real_manifest, real_folds, real_plans):
    for f in real_folds:
        plan = real_plans[f.fold_id]
        train = set(real_manifest.clips_of(f.train))
        drawn = {c for e in range(plan.epochs) for b in plan.clip_batches(e) for c in b}
        assert drawn <= train
        assert not {real_manifest.speaker[c] for c in drawn} & (f.val | f.test)
        st, stop = plan.meta["stats"], plan.meta["stop_criterion"]
        assert plan.steps_per_epoch == STEPS[f.fold_id]
        assert st["config_share"]["6x4"] == 1.0 and st["batch_size_counts"] == {"24": REAL_EPOCHS * STEPS[f.fold_id]}
        assert st["all_anchors_valid"] and st["valid_anchor_fraction_min"] == 1.0
        assert st["mean_positive_count"] == 5.0 and st["mean_negative_count"] == 3.0
        assert stop["passed"] and stop["share_batch_size_ge_min"] == 1.0
        assert all(abs(v - 1 / 6) < 0.005 for v in st["class_exposure_share"].values())
        # 화자 노출: 모든 train 화자가 뽑히고, 화자 몫이 균등(1/화자 수)의 0.3배 이상 1.2배 이하다. seed 11, 3 epoch에서
        # 측정값은 reuse_aware(폭 4) 0.48~1.07배, least_exposed 0.41~1.05배다. least_exposed에서 노출이 적은 순 정렬을 빼면
        # 최대가 1.38배 이상, 많은 순이면 안 뽑히는 화자가 44명 이상이었다. 화자 선택 규칙 자체는 재생 검사가 본다.
        n_spk = st["n_train_speakers"]
        assert n_spk == len(f.train) and st["n_train_speakers_never_drawn"] == 0
        assert 0.3 / n_spk <= st["speaker_draw_share_min"] and st["speaker_draw_share_max"] <= 1.2 / n_spk
        assert plan.meta["n_train_clips"] == len(train) and plan.meta["train_clip_list_sha256"]
        assert plan.meta["manifest_sha256"] == real_manifest.sha256 and plan.meta["fold_file_sha256"] == f.sha256


def test_real_full_epochs_size_and_stop(cfg, real_manifest, real_folds):
    """고정 plan의 45 epoch 전체(sampler.plan_epochs. 학습은 앞 training.epochs 20개만 쓴다, design.md 2절): 중단 기준 통과,
    데이터 파일 0.5 MB 이하. step이 가장 많은 fold 4로 본다."""
    plan = build_batch_plan(cfg, real_manifest, real_folds[4], SEED)
    assert plan.epochs == cfg["sampler"]["plan_epochs"] == 45 and cfg["training"]["epochs"] == 20
    assert plan.batches.shape == (45, 197, 24)
    assert len(plan.data_bytes) <= 512 * 1024 and len(plan.meta_bytes) <= 32 * 1024
    assert plan.meta["stop_criterion"]["passed"] and plan.meta["stats"]["config_share"]["6x4"] == 1.0
    assert len(plan.meta["stats"]["coverage_by_epoch"]) == 45


# 고정값 회귀 검사 (45 epoch 전체). 기대값은 sampler 코드와 따로 구현한 시뮬레이션의 결과이고(작업 기록 CP-07),
# Decision Log 7절 "Stage 2 결정 결과"의 sha256 표에 15개 전체가 있다. least_exposed 값은 작업 기록 D-08 표와도 같다.
# 15개 전체 대조는 scripts/build_batch_plans.py로 만든 파일로 한다.
@pytest.mark.parametrize("order,band,fold,seed,sha", [
    ("reuse_aware", 4, 0, 2026, "ccba29b0a9c24d77ee40942476f771068848d4b14ba43110bece500c87c720ab"),
    ("reuse_aware", 4, 3, 2027, "f9016a6bde6afa88048c10828e5d7d8df1288e6b6c3e55e9b9fab147f50a019b"),
    ("reuse_aware", 4, 4, 2028, "b4bf65422ff712f37db9886ebe00ce04883c2fec705c168428a884404966b5ab"),
    ("least_exposed", None, 0, 2026, "bb8c827382ff187e23c50413b6811a9fa737c4975e03ba22d6a7abdaf98b711d"),
    ("least_exposed", None, 0, 2028, "749c074351de79c3e213bcc0e31503c0b472365adf578b71806b151915926366"),
])
def test_real_plan_regression(cfg, real_manifest, real_folds, order, band, fold, seed, sha):
    plan = build_batch_plan(with_rule(cfg, order, band), real_manifest, real_folds[fold], seed)
    assert plan.epochs == 45 and plan.meta["sampler"]["speaker_band_width"] == band
    assert sha256_bytes(plan.data_bytes) == sha


# ---------- 저장과 읽기 ----------
@pytest.fixture
def saved(tmp_path, real_plans):
    plan = real_plans[0]
    write_or_check(plan.files(tmp_path))
    return tmp_path, plan


def load0(d, cfg, real_manifest, real_folds, **kw):
    return load_batch_plan(d, cfg, real_manifest, real_folds[0], SEED, epochs=kw.pop("epochs", REAL_EPOCHS), **kw)


def test_roundtrip_and_shared_by_a_and_b(cfg, real_manifest, real_folds, saved):
    d, plan = saved
    names = sorted(p.name for p in d.iterdir())
    assert names == sorted(plan_file_names(0, SEED)) == ["fold0_seed11.json", "fold0_seed11.npy"]
    meta = json.loads((d / "fold0_seed11.json").read_text(encoding="utf-8"))
    assert not {"model", "model_type"} & set(meta)  # 모델 종류는 이름과 내용에 없다
    a = load0(d, cfg, real_manifest, real_folds)
    b = load0(d, cfg, real_manifest, real_folds)
    for x in (a, b):
        assert np.array_equal(x.batches, plan.batches) and x.meta == plan.meta
        assert x.data_bytes == plan.data_bytes and x.meta_bytes == plan.meta_bytes
        assert not x.batches.flags.writeable
    assert all(a.clip_batches(e) == b.clip_batches(e) for e in range(REAL_EPOCHS))
    # 같은 입력이면 다시 만든 plan이 파일과 바이트 단위로 같다
    again = build_batch_plan(cfg, real_manifest, real_folds[0], SEED, epochs=REAL_EPOCHS)
    assert all(p.read_bytes() == b for p, b in again.files(d).items())
    # 다시 쓰기는 같은 내용이면 넘어가고 다른 내용이면 실패한다
    assert not any(write_or_check(plan.files(d)).values())
    other = build_batch_plan(cfg, real_manifest, real_folds[0], SEED + 1, epochs=REAL_EPOCHS)
    with pytest.raises(FileExistsError):
        write_or_check({d / "fold0_seed11.npy": other.data_bytes})
    # 시각과 경로를 넣지 않는다
    text = (d / "fold0_seed11.json").read_text(encoding="utf-8")
    assert str(Path.home()) not in text and str(repo_path("")) not in text


def rewrite(d, data=None, meta_fn=None, sync_sha=True):
    """plan 파일을 고쳐 쓴다. data: 새 npy 바이트, meta_fn: 곁파일 dict를 고치는 함수, sync_sha: data.sha256을 맞출지."""
    data_p, meta_p = d / "fold0_seed11.npy", d / "fold0_seed11.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if data is not None:
        data_p.write_bytes(data)
        if sync_sha:
            meta["data"]["sha256"] = sha256_bytes(data)
    if meta_fn:
        meta_fn(meta)
    meta_p.write_bytes(json_bytes(meta))


def npy(arr, version=(1, 0)):
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.asarray(arr, dtype="<i2"), version=version, allow_pickle=False)
    return buf.getvalue()


def test_tampered_data_rejected(cfg, real_manifest, real_folds, saved):
    d, plan = saved
    b = bytearray(plan.data_bytes)
    b[-1] ^= 1
    rewrite(d, bytes(b), sync_sha=False)
    with pytest.raises(BatchPlanError, match="sha256"):
        load0(d, cfg, real_manifest, real_folds)


def test_tampered_entries_detected(cfg, real_manifest, real_folds, saved):
    """sha256을 맞춰도 배열 값 검사가 잡는다: 중복, 범위 밖, 빈칸 위치, 직사각형이 아님."""
    d, plan = saved
    base = np.array(plan.batches)
    cases = []
    x = base.copy()
    x[0, 0, 1] = x[0, 0, 0]                                   # 같은 clip 두 번
    cases.append(x)
    x = base.copy()
    x[0, 0, 0] = 30000                                        # manifest 행 범위 밖
    cases.append(x)
    x = base.copy()
    x[0, 0, 3] = PAD                                          # 빈칸이 중간에 있다
    cases.append(x)
    x = base.copy()
    x[0, 0, 23] = PAD                                         # 23개 (직사각형이 아니다)
    cases.append(x)
    x = base.copy()
    x[0, 0] = x[0, 1]                                         # 다른 batch와 같아도 규칙은 맞지만 통계가 바뀐다
    cases.append(x)
    for arr in cases:
        rewrite(d, npy(arr))
        with pytest.raises(BatchPlanError):
            load0(d, cfg, real_manifest, real_folds)


@pytest.mark.parametrize("role", ["val", "test"])
def test_val_or_test_clip_in_plan_is_leakage(cfg, real_manifest, real_folds, saved, role):
    d, plan = saved
    f0 = real_folds[0]
    other = real_manifest.clips_of(f0.speakers(role))[0]
    x = np.array(plan.batches)
    x[1, 5, 7] = real_manifest.clip_ids.index(other)
    rewrite(d, npy(x))
    with pytest.raises(LeakageError):
        load0(d, cfg, real_manifest, real_folds)


def test_other_fold_or_manifest_rejected(cfg, real_manifest, real_folds, saved):
    d, plan = saved
    # fold 0 plan을 fold 1 이름으로 옮겨도 곁파일의 fold가 다르다
    for name in plan_file_names(0, SEED):
        (d / name.replace("fold0", "fold1")).write_bytes((d / name).read_bytes())
    with pytest.raises(BatchPlanError, match="fold"):
        load_batch_plan(d, cfg, real_manifest, real_folds[1], SEED, epochs=REAL_EPOCHS)
    with pytest.raises(BatchPlanError, match="manifest"):
        load_batch_plan(d, cfg, dataclasses.replace(real_manifest, sha256="0" * 64), real_folds[0], SEED,
                        epochs=REAL_EPOCHS)
    with pytest.raises(BatchPlanError, match="fold 파일"):
        load_batch_plan(d, cfg, real_manifest, dataclasses.replace(real_folds[0], sha256="1" * 64), SEED,
                        epochs=REAL_EPOCHS)
    # fold 1의 train 화자 집합을 fold 0 이름으로 주면 train clip 목록이 다르다
    with pytest.raises(BatchPlanError, match="train clip"):
        load_batch_plan(d, cfg, real_manifest, dataclasses.replace(real_folds[1], fold_id=0, sha256=real_folds[0].sha256),
                        SEED, epochs=REAL_EPOCHS)
    with pytest.raises(BatchPlanError, match="epoch"):
        load0(d, cfg, real_manifest, real_folds, epochs=45)
    c = copy.deepcopy(cfg)
    c["sampler"]["rng_stream"] = "other_stream"
    with pytest.raises(BatchPlanError, match="rng"):
        load0(d, c, real_manifest, real_folds)


# 곁파일 대조: float만 허용 오차, 나머지는 정확히 (다른 플랫폼에서 읽기)
def set_path(meta, path, fn):
    obj = meta
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = fn(obj[path[-1]])


@pytest.mark.parametrize("path", [("stats", "coverage_mean"), ("stats", "class_exposure_share", "neutral"),
                                  ("stats", "mean_batch_size"), ("stats", "coverage_by_epoch", 1),
                                  ("stats", "natural_class_share", "anger"), ("stop_criterion", "min_fraction")])
def test_float_last_bit_change_accepted(cfg, real_manifest, real_folds, saved, path):
    """(i) float 통계의 마지막 자리만 다르면 (다른 플랫폼의 numpy) 읽기 검사를 통과한다."""
    d, plan = saved
    rewrite(d, meta_fn=lambda m: set_path(m, path, lambda v: float(np.nextafter(v, np.inf))))
    assert json.loads((d / "fold0_seed11.json").read_text()) != plan.meta
    got = load0(d, cfg, real_manifest, real_folds)
    assert np.array_equal(got.batches, plan.batches)
    assert got.meta_bytes == (d / "fold0_seed11.json").read_bytes()  # 읽은 파일 그대로 돌려준다


@pytest.mark.parametrize("path", [("stats", "coverage_mean"), ("stats", "class_exposure_share", "neutral"),
                                  ("stats", "valid_anchor_fraction_mean"), ("stop_criterion", "min_fraction")])
def test_float_real_change_rejected(cfg, real_manifest, real_folds, saved, path):
    """(ii) float를 의미 있게 바꾸면 실패하고 어긋난 키가 메시지에 들어간다."""
    d, _ = saved
    rewrite(d, meta_fn=lambda m: set_path(m, path, lambda v: v + 1e-3))
    with pytest.raises(BatchPlanError, match=path[-1]):
        load0(d, cfg, real_manifest, real_folds)


@pytest.mark.parametrize("path,fn", [
    (("stats", "n_never_drawn"), lambda v: v + 1),
    (("stats", "config_counts", "6x4"), lambda v: v - 1),
    (("stats", "batch_size_counts", "24"), lambda v: v + 1),
    (("stats", "draws_per_clip", "max"), lambda v: v + 1),
    (("stats", "mean_positive_count"), lambda v: int(v)),         # float 5.0 -> int 5 (타입이 다르다)
    (("stats", "all_anchors_valid"), lambda v: 1),                # bool -> int
    (("rng", "derived_seed"), lambda v: v + 1),
    (("seed",), lambda v: v + 1),
    (("data", "sha256"), lambda v: "0" * 64),
    (("manifest_sha256",), lambda v: "0" * 64),
    (("fold_file_sha256",), lambda v: "0" * 64),
    (("train_clip_list_sha256",), lambda v: "0" * 64),
    (("rules",), lambda v: v[:-1]),
    (("rules", 3), lambda v: bsm.SPEAKER_RULES["least_exposed"]),
    (("sampler", "speaker_order"), lambda v: "least_exposed"),
    (("sampler", "speaker_band_width"), lambda v: v + 1),
    (("sampler", "speaker_band_width"), lambda v: None),
    (("format",), lambda v: "speaker_aware_batch_plan_v1"),
    (("note",), lambda v: v + " "),
    (("stats", "coverage_by_epoch"), lambda v: v + [0.5]),
])
def test_exact_fields_change_rejected(cfg, real_manifest, real_folds, saved, path, fn):
    """(iii) 정수, bool, 문자열, sha256, seed, 목록 길이를 바꾸면 실패한다."""
    d, _ = saved
    rewrite(d, meta_fn=lambda m: set_path(m, path, fn))
    with pytest.raises(BatchPlanError):
        load0(d, cfg, real_manifest, real_folds)


def test_old_format_rejected(cfg, real_manifest, real_folds, saved):
    """옛 형식(v1) 곁파일은 형식 이름에서 거부한다. v1에는 sampler의 speaker_order와 speaker_band_width가 없었다."""
    assert bsm.PLAN_FORMAT == "speaker_aware_batch_plan_v2"
    d, _ = saved

    def to_v1(meta):
        meta["format"] = "speaker_aware_batch_plan_v1"
        del meta["sampler"]["speaker_order"], meta["sampler"]["speaker_band_width"]

    rewrite(d, meta_fn=to_v1)
    with pytest.raises(BatchPlanError, match="형식"):
        load0(d, cfg, real_manifest, real_folds)


def test_plan_of_other_rule_rejected(cfg, real_manifest, real_folds, saved, tmp_path):
    """규칙이나 폭이 다른 설정으로 읽으면 곁파일 값 대조에서 거부한다 (반대 방향도).

    곁파일의 rules는 규칙에 따라 화자 문구만 다르다.
    """
    d, plan = saved  # reuse_aware 폭 4
    le_cfg = with_rule(cfg, "least_exposed")
    with pytest.raises(BatchPlanError, match="speaker_order"):
        load0(d, le_cfg, real_manifest, real_folds)
    with pytest.raises(BatchPlanError, match="speaker_band_width"):
        load0(d, with_rule(cfg, "reuse_aware", 2), real_manifest, real_folds)
    le = build_batch_plan(le_cfg, real_manifest, real_folds[0], SEED, epochs=REAL_EPOCHS)
    ra_rules, le_rules = plan.meta["rules"], le.meta["rules"]
    assert len(ra_rules) == len(le_rules) and [i for i, (a, b) in enumerate(zip(ra_rules, le_rules)) if a != b] == [3]
    assert ra_rules[3] == bsm.SPEAKER_RULES["reuse_aware"] and le_rules[3] == bsm.SPEAKER_RULES["least_exposed"]
    d2 = tmp_path / "least_exposed"
    write_or_check(le.files(d2))
    assert load0(d2, le_cfg, real_manifest, real_folds).data_bytes == le.data_bytes
    load0(d2, with_rule(cfg, "least_exposed", 2), real_manifest, real_folds)  # least_exposed는 폭 값과 무관하다
    with pytest.raises(BatchPlanError, match="speaker_order"):
        load0(d2, cfg, real_manifest, real_folds)


def test_extra_or_missing_key_rejected(cfg, real_manifest, real_folds, saved):
    d, plan = saved
    meta_p = d / "fold0_seed11.json"
    for change in (lambda s: s.update(extra=1), lambda s: s.pop("coverage_min")):
        meta = copy.deepcopy(plan.meta)
        change(meta["stats"])
        meta_p.write_bytes(json_bytes(meta))
        with pytest.raises(BatchPlanError, match="키"):
            load0(d, cfg, real_manifest, real_folds)


def test_different_npy_header_same_values(cfg, real_manifest, real_folds, saved):
    """(iv) 값은 같고 npy 머리글만 다른 파일 (다른 numpy가 쓴 경우): sha256을 맞추면 통과, 맞추지 않으면 실패."""
    d, plan = saved
    v2 = npy(plan.batches, version=(2, 0))
    assert v2 != plan.data_bytes and np.array_equal(np.load(io.BytesIO(v2)), plan.batches)
    rewrite(d, v2, sync_sha=False)
    with pytest.raises(BatchPlanError, match="sha256"):
        load0(d, cfg, real_manifest, real_folds)
    rewrite(d, v2, sync_sha=True)
    got = load0(d, cfg, real_manifest, real_folds)
    assert np.array_equal(got.batches, plan.batches) and got.data_bytes == v2
    assert got.meta["data"]["sha256"] == sha256_bytes(v2)
    # 머리글 사전의 공백과 키 순서가 다른 version 1.0 파일도 같다
    header = "{'shape': %r, 'fortran_order': False, 'descr': '<i2',   }" % (tuple(plan.batches.shape),)
    pad = 64 - (10 + len(header) + 1) % 64
    hb = (header + " " * pad + "\n").encode("latin1")
    custom = b"\x93NUMPY\x01\x00" + len(hb).to_bytes(2, "little") + hb + np.ascontiguousarray(plan.batches).tobytes()
    assert np.array_equal(np.load(io.BytesIO(custom)), plan.batches) and custom != plan.data_bytes
    rewrite(d, custom, sync_sha=True)
    assert np.array_equal(load0(d, cfg, real_manifest, real_folds).batches, plan.batches)


def test_wrong_dtype_or_shape_rejected(cfg, real_manifest, real_folds, saved):
    d, plan = saved
    for arr in (np.array(plan.batches, dtype="<i4"), np.array(plan.batches)[:2], np.array(plan.batches)[:, :, :20]):
        buf = io.BytesIO()
        np.lib.format.write_array(buf, arr, allow_pickle=False)
        rewrite(d, buf.getvalue())
        with pytest.raises(BatchPlanError, match="형식"):
            load0(d, cfg, real_manifest, real_folds)


# ---------- DataLoader ----------
@pytest.fixture(scope="module")
def tiny_cache(cfg, real_manifest, array_cache, tmp_path_factory):
    """실제 clip_id로 만든 작은 합성 캐시 (clip마다 1~3 프레임)."""
    rng = np.random.default_rng(5)
    d = tmp_path_factory.mktemp("plan_cache") / "cache"
    items = [(c, rng.normal(-30, 10, size=(128, int(rng.integers(1, 4)))).astype(np.float32))
             for c in real_manifest.clip_ids]
    array_cache(d, cfg, real_manifest.sha256, items)
    return LogMelCache(d, cfg, real_manifest.sha256)


def make_ds(cfg, fold, role, manifest, cache, clip_ids=None):
    return CremaLogMelDataset(cfg, fold, role, manifest, cache, compute_norm_stats(cache, fold, manifest), clip_ids)


def test_ab_samplers_same_order(cfg, real_manifest, real_folds, saved, tiny_cache):
    d, plan = saved
    plan_a = load0(d, cfg, real_manifest, real_folds)  # A와 B가 같은 파일을 따로 읽는다
    plan_b = load0(d, cfg, real_manifest, real_folds)
    ds_a = make_ds(cfg, real_folds[0], "train", real_manifest, tiny_cache)
    ds_b = make_ds(cfg, real_folds[0], "train", real_manifest, tiny_cache)
    sa, sb = PlanBatchSampler(plan_a, ds_a, 0), PlanBatchSampler(plan_b, ds_b, 0)
    for e in range(REAL_EPOCHS):
        sa.set_epoch(e)
        sb.set_epoch(e)
        la, lb = list(sa), list(sb)
        assert la == lb and len(la) == len(sa) == plan.steps_per_epoch
        assert [[ds_a.clip_ids[i] for i in b] for b in la] == plan.clip_batches(e)
    with pytest.raises(ValueError):
        sa.set_epoch(REAL_EPOCHS)
    loader = DataLoader(ds_a, batch_sampler=PlanBatchSampler(plan_a, ds_a, 1), num_workers=0)
    it = iter(loader)
    for k in range(2):
        batch = next(it)
        assert batch["x"].shape == (24, 1, 128, 451) and list(batch["clip_id"]) == plan.clip_batches(1)[k]
        p, n = sac_pair_counts(batch["label"], batch["speaker_id"])
        assert (p == 5).all() and (n == 3).all()
        z = torch.randn(24, 128, generator=torch.Generator().manual_seed(k))
        _, st = speaker_aware_contrastive_loss(z, batch["label"], batch["speaker_id"], cfg["loss"]["temperature"])
        assert float(st["valid_anchor_fraction"]) == 1.0


def test_sampler_rejects_mismatched_dataset(cfg, real_manifest, real_folds, saved, tiny_cache):
    d, plan = saved
    plan = load0(d, cfg, real_manifest, real_folds)
    for ds in (make_ds(cfg, real_folds[0], "val", real_manifest, tiny_cache),
               make_ds(cfg, real_folds[1], "train", real_manifest, tiny_cache),
               make_ds(cfg, real_folds[0], "train", real_manifest, tiny_cache,
                       clip_ids=real_manifest.clips_of(real_folds[0].train)[:500])):
        with pytest.raises(BatchPlanError):
            PlanBatchSampler(plan, ds, 0)


@pytest.mark.parametrize("field", ["labels", "speaker_ids"])
def test_sampler_rejects_changed_label_or_speaker(cfg, real_manifest, real_folds, saved, tiny_cache, field):
    """clip 집합이 같아도 clip 하나의 label이나 화자가 plan의 manifest와 다르면 거부한다."""
    d, _ = saved
    plan = load0(d, cfg, real_manifest, real_folds)
    ds = make_ds(cfg, real_folds[0], "train", real_manifest, tiny_cache)
    PlanBatchSampler(plan, ds, 0)  # 바꾸기 전에는 받는다
    vals = getattr(ds, field)
    i = len(vals) // 2
    vals[i] = next(v for v in vals if v != vals[i])  # 다른 train clip의 label이나 화자
    with pytest.raises(BatchPlanError, match="label이나 화자"):
        PlanBatchSampler(plan, ds, 0)


# ---------- 읽는 파일 ----------
def test_reads_only_manifests_and_plan_dir(cfg, tmp_path, monkeypatch):
    """plan을 만들고 쓰고 읽는 동안 여는 파일은 manifests/와 plan 위치뿐이다 (splits/, outputs/audit/, 캐시를 읽지 않는다)."""
    opened = []
    real_open = builtins.open

    def track(file, *a, **k):
        if isinstance(file, (str, Path)):
            opened.append(Path(file).resolve())
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", track)
    monkeypatch.setattr(io, "open", track)
    manifest = load_manifest(cfg)
    folds = load_folds(cfg, manifest)
    plan = build_batch_plan(cfg, manifest, folds[3], SEED, epochs=1)
    write_or_check(plan.files(tmp_path))
    load_batch_plan(tmp_path, cfg, manifest, folds[3], SEED, epochs=1)
    allowed = (repo_path("manifests").resolve(), tmp_path.resolve())
    assert opened, "열린 파일을 기록하지 못했다"
    bad = [p for p in opened if not any(p.is_relative_to(a) for a in allowed)]
    assert not bad, bad


# ---------- scripts/build_batch_plans.py ----------
@pytest.fixture(scope="module")
def plan_script():
    spec = importlib.util.spec_from_file_location("build_batch_plans_script", repo_path("scripts/build_batch_plans.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def script_env(cfg, tmp_path, monkeypatch, plan_script):
    """스크립트를 같은 프로세스에서 돌린다. 설정 사본은 epoch 1이고 sampler.batch_plans_dir가 tmp 안이다
    (실제 manifests/batch_plans를 건드리지 않는다). run(설정 변경, 인자...)는 종료 코드(문자열이면 실패 메시지)를 돌려준다."""
    plans_dir = tmp_path / "plans"

    def run(*argv, **training):
        c = copy.deepcopy(cfg)
        c["sampler"]["batch_plans_dir"] = str(plans_dir)
        c["training"]["epochs"] = 1
        c["training"].update(training)
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["build_batch_plans.py", "--config", str(cfg_path), *map(str, argv)])
        with pytest.raises(SystemExit) as e:
            plan_script.main()
        return e.value.code

    return run, plans_dir, tmp_path


@pytest.mark.parametrize("mode", [[], ["--write", "--seeds", 5, "--folds", 0]])
def test_script_other_rule_needs_separate_out(script_env, mode):
    """설정과 다른 --speaker-order는 --out이 있어야 하고 학습이 읽는 폴더(sampler.batch_plans_dir)를 쓸 수 없다."""
    run, plans_dir, tmp = script_env
    code = run(*mode, "--speaker-order", "least_exposed")
    assert isinstance(code, str) and "--out이 필요하다" in code
    for same in (plans_dir, tmp / "x" / ".." / "plans"):
        code = run(*mode, "--speaker-order", "least_exposed", "--out", same)
        assert isinstance(code, str) and "학습이 읽는 폴더" in code
    assert not plans_dir.exists()  # 아무것도 쓰지 않았다


def test_script_other_rule_write_and_verify(script_env, capsys):
    """보존용 규칙의 plan은 따로 쓰고 같은 규칙으로 검증하면 통과, 설정의 규칙으로 검증하면 실패한다."""
    run, plans_dir, tmp = script_env
    out = tmp / "least_exposed"
    assert run("--write", "--speaker-order", "least_exposed", "--out", out, "--folds", 0, "--seeds", 5) == 0
    assert sorted(p.name for p in out.iterdir()) == ["fold0_seed5.json", "fold0_seed5.npy"]
    meta = json.loads((out / "fold0_seed5.json").read_text(encoding="utf-8"))
    assert meta["sampler"]["speaker_order"] == "least_exposed" and meta["sampler"]["speaker_band_width"] is None
    assert "화자 선택 규칙: speaker_order least_exposed, speaker_band_width None" in capsys.readouterr().out
    assert run("--speaker-order", "least_exposed", "--out", out) == 0
    assert run("--out", out) == 1  # 설정의 규칙(reuse_aware)으로는 바이트도 다르고 읽기 검사도 실패한다
    text = capsys.readouterr().out
    assert "FAIL [재계산 대조]" in text and "FAIL [읽기 검사]" in text and "speaker_order" in text
    assert not plans_dir.exists()


def test_script_same_rule_needs_no_out(script_env):
    """설정과 같은 규칙을 주면 안전장치가 걸리지 않는다 (빈 plan 폴더라서 검증할 것이 없다는 실패로 끝난다)."""
    run, plans_dir, _ = script_env
    code = run("--speaker-order", "reuse_aware")
    assert isinstance(code, str) and "검증할 plan이 없다" in code and "--out" not in code


def test_script_write_uses_config_seeds(script_env, capsys):
    """--write에서 --seeds가 없으면 설정의 training.seeds를 쓴다."""
    run, plans_dir, _ = script_env
    assert run("--write", "--folds", 0, seeds=[7, 3]) == 0
    assert sorted(p.name for p in plans_dir.iterdir()) == ["fold0_seed3.json", "fold0_seed3.npy",
                                                           "fold0_seed7.json", "fold0_seed7.npy"]
    assert "화자 선택 규칙: speaker_order reuse_aware, speaker_band_width 4" in capsys.readouterr().out


@pytest.mark.parametrize("seeds", [[2026, 2026], [-1], [True], [2026.0], "2026", [], None])
def test_script_rejects_bad_config_seeds(script_env, seeds):
    run, plans_dir, _ = script_env
    code = run("--write", "--folds", 0, seeds=seeds)
    assert isinstance(code, str) and "training.seeds" in code
    assert not plans_dir.exists()


# ---------- 저장된 plan ----------
def test_saved_plans_complete_and_valid(cfg, real_manifest, real_folds):
    """고정한 plan 폴더(sampler.batch_plans_dir)에 training.seeds x 모든 fold의 plan이 다 있고 읽기 검사를 통과한다.
    v1의 옛 규칙 보존용 plan은 v2에 가져오지 않았다."""
    d = repo_path(cfg["sampler"]["batch_plans_dir"])
    assert d.is_dir(), d
    c = cfg
    for f in real_folds:
        for s in cfg["training"]["seeds"]:
            assert all((d / name).is_file() for name in plan_file_names(f.fold_id, s)), (f.fold_id, s)
            plan = load_batch_plan(d, c, real_manifest, f, s)
            assert plan.meta["sampler"]["speaker_order"] == sampler_settings(c)["speaker_order"]
