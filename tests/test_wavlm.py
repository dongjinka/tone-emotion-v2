"""O. E3-W WavLM base plus (docs/design.md 14.3절): src/models_wavlm.py, src/input_waveform.py, scripts/build_wave_cache.py와
src/train.py, src/evaluate.py, scripts/eval_ravdess.py의 파형 입력 분기.

네트워크를 쓰지 않는다. 대부분은 작은 WavLM 설정(층 2개, d 32, CNN 채널 8, 실제 모델과 같은 CNN kernel과 stride)을
src.models_wavlm.hf_config 자리에 넣어 본다. 보는 것:
  설정(configs/e3_w.yaml)이 design.md 14.2절, 14.3절 값이고 v2_p1과 그 값만 다르다, 학습 루프가 받는다, 잘못된 조합은 받지 않는다.
  A와 B의 초기 backbone과 분류 헤드가 같다, B의 projection head는 전용 Generator로 초기화한다, 전역 난수를 건드리지 않는다.
  CNN 특징 추출기는 optimizer에 들어가지 않고 학습 step 뒤에도 그대로다.
  eval 모드의 h가 batch 구성(다른 clip, 패딩 길이, 패딩 자리의 값)과 무관하다 (작은 설정과 실제 구조).
  시간 마스크가 HF _compute_mask_indices와 같고 (seed, fold, epoch, step)에서 정해지며 numpy 전역 상태를 바꾸지 않는다.
  같은 seed와 마스크면 A와 B의 학습 forward(dropout, layerdrop)가 같고 난수 소비도 같다.
  파형 캐시: int16 정확한 되돌림, 덮어쓰지 않기, sha256과 설정 대조, Dataset 누수 검사, 시험용 캐시는 smoke에서만.
  합성 world에서 src/train.py로 A, B를 학습(2 fold, seed 하나)하고 check_pair, 끊었다 이어 가기, verify_checkpoint,
  src/evaluate.py predict와 metrics, scripts/eval_ravdess.py까지 돈다.
원본 데이터, log-mel 캐시, 가중치 파일이 있으면 실제 파형 캐시(시험용 몇 clip)를 만들어 log-mel 캐시와 바이트 단위로 대조하고,
실제 config.json 구조와 실제 가중치로 같은 성질을 본다 (없으면 skip). 저장소 밖의 임시 폴더에만 쓴다.
"""
import copy
import csv
import importlib.util
import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from conftest import SynthWorld

import src.evaluate as E
import src.models_wavlm as MW
import src.train as T
from src.audio_features import CacheMismatchError, LeakageError
from src.batch_sampler import build_batch_plan
from src.dataset import load_folds
from src.config import REPO, data_root, load_config, sha256_file
from src.input_waveform import (CremaWaveDataset, MeldWaveDataset, WaveCache, WaveCacheWriter, audio_config_hash,
                                pad_wave, to_int16)
from src.meld import MELD_LIST_COLUMNS
from src.models import build_model, derive_seed
from src.pretrained_hf import model_dir

E3W = REPO / "configs" / "e3_w.yaml"
V2 = REPO / "configs" / "v2_p1.yaml"
SEED, GROUP, COMMIT = 2026, "e3w", "test-commit"
CPU = torch.device("cpu")
SCALE = 32768.0


def _load_script(name):
    spec = importlib.util.spec_from_file_location(f"wavlm_test_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VC = E.final_cv_tools().VC
ER = _load_script("eval_ravdess")
BW = _load_script("build_wave_cache")
PF = _load_script("preflight")


def tiny_hf_config(**kw):
    from transformers import WavLMConfig
    base = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64, conv_dim=(8,) * 7,
                conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_stride=(5, 2, 2, 2, 2, 2, 2), num_conv_pos_embeddings=16,
                num_conv_pos_embedding_groups=2, num_buckets=16, max_bucket_distance=32, mask_time_prob=0.05,
                mask_time_length=10, mask_time_min_masks=2, mask_feature_prob=0.0, apply_spec_augment=True,
                layerdrop=0.05, hidden_dropout=0.1, attention_dropout=0.1, activation_dropout=0.0, feat_proj_dropout=0.1,
                do_stable_layer_norm=False, feat_extract_norm="group")
    base.update(kw)
    return WavLMConfig(**base)


def tiny_cfg(cfg=None):
    """e3_w.yaml에서 모델 크기만 작은 설정에 맞춘 사본."""
    c = copy.deepcopy(cfg or load_config(E3W))
    c["model"]["feature_dim"] = 32
    c["model"]["hf_config_expect"]["num_hidden_layers"] = 2
    return c


@pytest.fixture
def tiny(monkeypatch):
    """--no-pretrained 모델이 고정 config.json 대신 작은 설정을 쓴다."""
    monkeypatch.setattr(MW, "hf_config", lambda: tiny_hf_config())


@pytest.fixture(autouse=True)
def keep_global_rng():
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    yield
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])


def real_config_or_skip():
    if not (model_dir(MW.HF_KEY) / MW.CONFIG_FILE).is_file():
        pytest.skip("WavLM config.json이 없다 (HF_WEIGHTS_DIR)")
    return MW.hf_config()


def waves(rng, lengths):
    """합성 파형 (int16 / 32768 float32) 목록."""
    return [(rng.integers(-3000, 3000, size=n).astype(np.int16).astype(np.float32) / np.float32(SCALE)) for n in lengths]


def batch_of(ys, max_samples=72000, pad=0.0):
    x = torch.stack([pad_wave(y, max_samples, pad) for y in ys])
    return x, torch.tensor([len(y) for y in ys])


# ---------- 설정 ----------
def test_config_values_follow_design_and_differ_from_v2_only_where_required():
    c, v2 = load_config(E3W), load_config(V2)
    T.check_train_config(c)
    m, o, tr = c["model"], c["optimizer"], c["training"]
    assert (m["backbone"], m["feature_dim"], m["pooling"], m["freeze_feature_encoder"]) == \
        ("wavlm_base_plus", 768, "masked_mean", True)
    assert m["hf_config_expect"] | {} == {
        "mask_time_prob": 0.05, "mask_time_length": 10, "mask_time_min_masks": 2, "mask_feature_prob": 0.0,
        "apply_spec_augment": True, "layerdrop": 0.05, "hidden_dropout": 0.1, "attention_dropout": 0.1,
        "activation_dropout": 0.0, "feat_proj_dropout": 0.1, "num_hidden_layers": 12, "do_stable_layer_norm": False,
        "feat_extract_norm": "group"}
    assert (o["name"], o["lr_backbone"], o["lr_heads"], o["weight_decay"]) == ("AdamW", 5e-5, 1e-3, 1e-4)
    assert (c["scheduler"]["warmup_epochs"], tr["epochs"], tr["seeds"], tr["precision"]) == (2, 20, [2026], "float32")
    assert c["augment"] == {"name": "none"} and c["input"]["kind"] == "waveform" and c["input"]["pad_value"] == 0.0
    assert (c["audio"]["sample_rate"], c["audio"]["max_samples"]) == (16000, 72000)
    assert (m["projection_hidden"], m["projection_dim"]) == (256, 128)
    assert len(E.expected_runs(c)) == 10  # fold 5개 x A, B (seed 하나)
    changed = {"input", "cache", "model", "augment", "optimizer", "training", "evaluation", "stage4"}
    assert {k for k in v2 if v2[k] != c[k]} == changed and set(v2) == set(c)
    # stage4는 운영 값만 (결과에 영향 없음): 한 쌍의 시간 상한 3600초, 쌍 시작 전 여유 공간 하한 4 GiB
    assert c["stage4"] == {**v2["stage4"], "pair_timeout_seconds": 3600, "min_free_bytes": 4 * 2 ** 30}
    assert {k for k in v2["optimizer"] if v2["optimizer"][k] != o[k]} == {"lr_backbone"}
    assert {k for k in v2["training"] if v2["training"][k] != tr[k]} == {"seeds"}
    assert {k for k in v2["evaluation"] if v2["evaluation"][k] != c["evaluation"][k]} == \
        {"meld_cache_dir", "meld_cache_dir_env"}
    for sec in ("data", "labels", "audio", "features", "normalization", "loss", "sampler", "scheduler", "diagnostics",
                "runtime", "runs"):
        assert c[sec] == v2[sec], sec


@pytest.mark.parametrize("edit", [
    lambda c: c["augment"].update(name="specaugment"),
    lambda c: c["model"].update(backbone="resnet18"),
    lambda c: c["input"].update(kind="logmel"),
    lambda c: c["input"].update(kind="audio"),
    lambda c: c["input"].update(pad_value=1.0),
    lambda c: c["input"].pop("ravdess_cache_dir"),
    lambda c: c["model"].update(freeze_feature_encoder=False),
    lambda c: c["model"].pop("hf_config_expect"),
    lambda c: c["model"].pop("time_mask_stream"),
    lambda c: c["model"].update(time_mask_stream="train_loop"),
    lambda c: c["model"].update(pooling="cls"),
])
def test_config_rejects_unsupported_waveform_settings(edit):
    c = load_config(E3W)
    edit(c)
    with pytest.raises(T.RunError):
        T.check_train_config(c)


def test_v2_config_rejects_wavlm_backbone(cfg):
    c = copy.deepcopy(cfg)
    c["model"]["backbone"] = "wavlm_base_plus"
    with pytest.raises(T.RunError):
        T.check_train_config(c)


def test_pinned_hf_config_matches_expected_values():
    hfc = real_config_or_skip()
    c = load_config(E3W)
    MW.check_hf_config(hfc, c["model"])
    assert (hfc.hidden_size, hfc.num_hidden_layers, list(hfc.conv_stride)) == (768, 12, [5, 2, 2, 2, 2, 2, 2])
    for k, v in (("layerdrop", 0.1), ("mask_time_prob", 0.065), ("hidden_size", 1024)):
        bad = copy.deepcopy(c["model"])
        if k == "hidden_size":
            bad["feature_dim"] = v
        else:
            bad["hf_config_expect"][k] = v
        with pytest.raises(ValueError, match="WavLM 설정"):
            MW.check_hf_config(hfc, bad)


# ---------- 초기화와 optimizer ----------
def test_ab_same_backbone_and_head_init_projector_own_generator(tiny):
    c = tiny_cfg()
    before = torch.get_rng_state()
    a, b = build_model("A", c, SEED, pretrained=False), build_model("B", c, SEED, pretrained=False)
    assert torch.equal(torch.get_rng_state(), before)  # 모델 생성이 전역 난수를 쓰지 않는다
    assert isinstance(a, MW.WavLMModelA) and isinstance(b, MW.WavLMModelB) and not hasattr(a, "projector")
    ha, hb = T.init_hashes(a, "A"), T.init_hashes(b, "B")
    assert ha["backbone_classifier"] == hb["backbone_classifier"] and "projector" in hb
    other = build_model("A", c, SEED + 1, pretrained=False)
    assert T.init_hashes(other, "A")["backbone_classifier"] != ha["backbone_classifier"]
    gen = torch.Generator().manual_seed(derive_seed(SEED, c["model"]["projection_init_stream"]))
    ref = torch.nn.Linear(32, 256)
    from src.models import _init_linear_
    _init_linear_(ref, gen)
    assert torch.equal(b.projector[0].weight, ref.weight) and torch.equal(b.projector[0].bias, ref.bias)
    assert b.project(torch.randn(3, 32)).norm(dim=1).sub(1).abs().max() < 1e-6


def test_frozen_cnn_not_in_optimizer_and_unchanged_after_step(tiny):
    c = tiny_cfg()
    m = build_model("B", c, SEED, pretrained=False)
    opt = T.build_optimizer(m, "B", c)
    cnn = {id(p) for p in m.backbone.feature_extractor.parameters()}
    grouped = {id(p) for g in opt.param_groups for p in g["params"]}
    assert cnn and not cnn & grouped and all(not p.requires_grad for p in m.backbone.feature_extractor.parameters())
    assert grouped == {id(p) for p in m.parameters() if p.requires_grad}
    assert [g["name"] for g in opt.param_groups] == ["backbone", "classifier", "projector"]
    assert opt.param_groups[0]["lr"] == 5e-5 and opt.param_groups[1]["lr"] == 1e-3
    cnn_before = {k: v.clone() for k, v in m.backbone.feature_extractor.state_dict().items()}
    enc_before = m.backbone.encoder.layers[0].feed_forward.output_dense.weight.clone()
    x, n = batch_of(waves(np.random.default_rng(0), [9000, 16000, 7000]))
    m.train()
    m.prepare_train_step(n, SEED, 0, 1, 1)
    h = m.forward_features(x, n)
    (m.classify(h).sum() + m.project(h).sum()).backward()
    opt.step()
    assert all(torch.equal(v, m.backbone.feature_extractor.state_dict()[k]) for k, v in cnn_before.items())
    assert not torch.equal(enc_before, m.backbone.encoder.layers[0].feed_forward.output_dense.weight)


# ---------- batch 구성과 무관 ----------
def _invariance(model, lengths, rng):
    model.eval()
    ys = waves(rng, lengths)
    with torch.inference_mode():
        alone = [model.forward_features(*batch_of([y], max_samples=len(y))) for y in ys]
        x, n = batch_of(ys)
        together = model.forward_features(x, n)
        noisy = x.clone()  # 패딩 자리에 다른 값을 넣어도 같다 (x[:n_real]만 쓴다)
        for i, k in enumerate(n.tolist()):
            noisy[i, k:] = torch.randn(noisy.shape[1] - k)
        with_noise = model.forward_features(noisy, n)
        rev = model.forward_features(*batch_of(ys[::-1]))
    for i in range(len(ys)):
        torch.testing.assert_close(together[i], alone[i][0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(rev[len(ys) - 1 - i], alone[i][0], rtol=1e-5, atol=1e-5)
    assert torch.equal(with_noise, together)
    return together


def test_eval_features_do_not_depend_on_batch_composition(tiny):
    m = build_model("A", tiny_cfg(), SEED, pretrained=False)
    _invariance(m, [72000, 6400, 31999, 20287, 400 * 3], np.random.default_rng(1))


def test_eval_features_do_not_depend_on_batch_real_architecture(monkeypatch):
    hfc = real_config_or_skip()
    monkeypatch.setattr(MW, "hf_config", lambda: hfc)
    m = build_model("A", load_config(E3W), SEED, pretrained=False)
    h = _invariance(m, [72000, 20287, 41000], np.random.default_rng(2))
    assert h.shape == (3, 768)


def test_frame_lengths_follow_cnn(tiny):
    m = build_model("A", tiny_cfg(), SEED, pretrained=False)
    n = torch.tensor([400, 401, 719, 720, 20287, 72000])
    assert m.frame_lengths(n).tolist() == [1, 1, 1, 2, 63, 224]
    feats, lens = m.extract(*batch_of(waves(np.random.default_rng(3), n.tolist())))
    assert lens == [1, 1, 1, 2, 63, 224] and feats.shape[:2] == (6, 224)
    with pytest.raises(ValueError):
        m.extract(torch.zeros(1, 72000), torch.tensor([399]))


# ---------- 시간 마스크 ----------
def test_time_mask_is_hf_function_seeded_and_restores_numpy_state():
    from transformers.models.wavlm.modeling_wavlm import _compute_mask_indices
    hfc = tiny_hf_config()
    lens = [63, 224, 150, 100]
    np.random.seed(123)
    st = np.random.get_state()
    m1 = MW.time_mask(lens, hfc, 2 ** 40 + 7)
    after = np.random.get_state()
    assert all(np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b for a, b in zip(st, after))
    np.random.seed((2 ** 40 + 7) % 2 ** 32)
    attn = (torch.arange(224)[None, :] < torch.tensor(lens)[:, None]).long()
    ref = _compute_mask_indices((4, 224), 0.05, 10, attention_mask=attn, min_masks=2)
    assert np.array_equal(m1.numpy(), ref)
    assert torch.equal(MW.time_mask(lens, hfc, 2 ** 40 + 7), m1)
    assert not torch.equal(MW.time_mask(lens, hfc, 2 ** 40 + 8), m1)
    for i, k in enumerate(lens):
        assert not m1[i, k:].any() and m1[i, :k].sum() >= 10  # 실제 프레임 안, 최소 한 구간 (min_masks 2, 겹칠 수 있다)


def test_prepare_train_step_same_for_a_and_b_and_used_once(tiny):
    c = tiny_cfg()
    a, b = build_model("A", c, SEED, pretrained=False), build_model("B", c, SEED, pretrained=False)
    x, n = batch_of(waves(np.random.default_rng(4), [9000, 16000, 7000]))
    sa, sb = a.prepare_train_step(n, SEED, 0, 3, 5), b.prepare_train_step(n, SEED, 0, 3, 5)
    assert sa == sb and len(sa) == 64
    assert a.prepare_train_step(n, SEED, 0, 3, 6) != sa and a.prepare_train_step(n, SEED, 1, 3, 5) != sa
    a.train()
    a.prepare_train_step(n, SEED, 0, 3, 5)
    a.forward_features(x, n)
    with pytest.raises(RuntimeError, match="prepare_train_step"):
        a.forward_features(x, n)  # 한 번만 쓴다
    a.prepare_train_step(n[:2], SEED, 0, 3, 5)
    with pytest.raises(RuntimeError):
        a.forward_features(x, n)  # 다른 batch의 마스크
    a.eval()
    with torch.inference_mode():
        a.forward_features(x, n)  # eval은 마스크 없이 돈다


def test_training_forward_same_for_a_and_b_with_same_rng(tiny):
    """같은 seed와 마스크면 A와 B의 학습 forward(dropout, layerdrop, 시간 마스크)가 같고 난수를 같은 만큼 쓴다."""
    c = tiny_cfg()
    a, b = build_model("A", c, SEED, pretrained=False), build_model("B", c, SEED, pretrained=False)
    a.train()
    b.train()
    x, n = batch_of(waves(np.random.default_rng(5), [9000, 16000, 7000, 12000]))
    outs, states = [], []
    for m in (a, b):
        torch.manual_seed(99)
        m.prepare_train_step(n, SEED, 0, 1, 1)
        h = m.forward_features(x, n)
        if m is b:
            m.project(h)
        outs.append(h)
        states.append(torch.get_rng_state())
    assert torch.equal(outs[0], outs[1]) and torch.equal(states[0], states[1])
    torch.manual_seed(100)
    a.prepare_train_step(n, SEED, 0, 1, 1)
    assert not torch.equal(a.forward_features(x, n), outs[0])  # dropout이 실제로 난수를 쓴다


# ---------- 파형 캐시 ----------
def write_wave_cache(out_dir, cfg, list_sha256, items, partial=False):
    """items: [(clip_id, float32 파형)]."""
    total = sum(min(len(y), cfg["audio"]["max_samples"]) for _, y in items)
    w = WaveCacheWriter(out_dir, total, cfg["audio"]["int16_scale"])
    for cid, y in items:
        used = y[:cfg["audio"]["max_samples"]]
        w.add(cid, used, len(y), len(y) > len(used), "0" * 64)
    return w.finish({"audio_config": dict(cfg["audio"]), "audio_config_sha256": audio_config_hash(cfg),
                     "manifest_sha256": list_sha256,
                     "selection": {"limit": None, "partial": partial, "rule": "테스트용 합성 캐시"}})


def test_to_int16_exact_and_rejects_inexact():
    y = np.array([-32768, -1, 0, 1, 32767], dtype=np.int16).astype(np.float32) / np.float32(SCALE)
    assert to_int16(y, SCALE).tolist() == [-32768, -1, 0, 1, 32767]
    for bad in (np.array([0.5 / SCALE], dtype=np.float32), np.array([1.0], dtype=np.float32), y.astype(np.float64)):
        with pytest.raises(ValueError):
            to_int16(bad, SCALE)
    assert pad_wave(y, 8, 0.0).tolist()[5:] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        pad_wave(y, 4, 0.0)


def test_wave_cache_roundtrip_no_overwrite_and_checks(tmp_path):
    c = load_config(E3W)
    rng = np.random.default_rng(6)
    ys = waves(rng, [100, 72000, 80000, 5])
    items = [(f"c{i}", y) for i, y in enumerate(ys)]
    meta = write_wave_cache(tmp_path / "w", c, "abc", items)
    assert (meta["n_clips"], meta["n_truncated"], meta["n_samples_total"]) == (4, 1, 100 + 72000 + 72000 + 5)
    cache = WaveCache(tmp_path / "w", c, "abc")
    for cid, y in items:
        assert np.array_equal(cache.get(cid), y[:72000]) and cache.get(cid).dtype == np.float32
    assert cache.row("c2").truncated and cache.row("c2").n_samples == 80000 and not cache.partial
    with pytest.raises(FileExistsError):
        write_wave_cache(tmp_path / "w", c, "abc", items)
    with pytest.raises(CacheMismatchError, match="manifest"):
        WaveCache(tmp_path / "w", c, "other")
    c2 = copy.deepcopy(c)
    c2["audio"]["max_seconds"], c2["audio"]["max_samples"] = 4.0, 64000
    with pytest.raises(CacheMismatchError, match="audio"):
        WaveCache(tmp_path / "w", c2, "abc")
    meta2 = write_wave_cache(tmp_path / "w2", c, "abc", items)  # 같은 입력이면 같은 바이트
    assert meta2 == meta and all((tmp_path / "w" / n).read_bytes() == (tmp_path / "w2" / n).read_bytes()
                                 for n in ("wave.npy", "index.csv", "meta.json"))
    data = tmp_path / "w2" / "wave.npy"
    b = bytearray(data.read_bytes())
    b[-1] ^= 1
    data.write_bytes(bytes(b))
    with pytest.raises(CacheMismatchError, match="wave.npy"):
        WaveCache(tmp_path / "w2", c, "abc")
    assert not WaveCache(tmp_path / "w2", c, "abc", verify_data=False).data_verified


class WaveWorld:
    """SynthWorld의 manifest(화자 6명 x clip 6개)와 soft label에 fold 3개(화자마다 test 한 번), 합성 파형 캐시, batch plan,
    작은 설정, MELD 목록과 캐시."""

    LENGTHS = (6400, 9001, 12000, 16000, 20287, 24000)
    FOLDS = {0: (("9003", "9004", "9005"), ("9006",), ("9001", "9002")),
             1: (("9005", "9006", "9001"), ("9002",), ("9003", "9004")),
             2: (("9001", "9002", "9003"), ("9004",), ("9005", "9006"))}

    def __init__(self, root, base_cfg):
        self.root = root
        (root / "world").mkdir()
        self.w = SynthWorld(root / "world", base_cfg)
        rng = np.random.default_rng(7)
        c = tiny_cfg()
        c["data"]["n_folds"] = len(self.FOLDS)
        c["sampler"].update(n_speakers=3, n_emotions=3, fallback=[], stop_min_batch_size=9, plan_epochs=2)
        c["training"].update(epochs=2, seeds=[SEED])
        c["scheduler"]["warmup_epochs"] = 1
        c["runtime"]["eval_batch_size"] = 4
        c["evaluation"]["bootstrap_resamples"] = 200
        self.cfg_path = root / "config.yaml"
        self.cfg_path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.cfg, self.cfg_bytes = T.read_config(self.cfg_path)
        self.folds_dir = root / "folds3"
        self.folds_dir.mkdir()
        for f, (tr, va, te) in self.FOLDS.items():
            (self.folds_dir / f"fold_{f}.json").write_text(
                json.dumps({"fold_id": f, "train": list(tr), "val": list(va), "test": list(te)}), encoding="utf-8")
        self.folds = {f.fold_id: f for f in load_folds(self.cfg, self.w.manifest, self.folds_dir, verify_meta=False)}
        ids = self.w.manifest.clip_ids
        self.ys = dict(zip(ids, waves(rng, [self.LENGTHS[i % 6] for i in range(len(ids))])))
        self.wave_dir = root / "wave"
        write_wave_cache(self.wave_dir, self.cfg, self.w.manifest.sha256, [(cid, self.ys[cid]) for cid in ids])
        self.plans = root / "plans"
        self.plans.mkdir()
        for f in self.FOLDS:
            plan = build_batch_plan(self.cfg, self.w.manifest, self.folds[f], SEED)
            assert plan.meta["stop_criterion"]["passed"]
            for p, b in plan.files(self.plans).items():
                p.write_bytes(b)
        # MELD 합성 목록과 파형 캐시
        mrows = []
        for i in range(6):
            cid = f"dia{i // 2}_utt{i % 2}"
            mrows.append([cid, f"MELD/test_audio/{cid}.wav", i // 2, i % 2, ("Joey", "Ross")[i % 2], "x", i % 6, 1, "0.1"])
        self.meld_list = root / "meld_list.csv"
        with open(self.meld_list, "w", newline="", encoding="utf-8") as fp:
            wr = csv.writer(fp, lineterminator="\n")
            wr.writerow(MELD_LIST_COLUMNS)
            wr.writerows(mrows)
        self.meld_meta = root / "meld_meta.json"
        self.meld_meta.write_text(json.dumps({"outputs_sha256": {self.meld_list.name: sha256_file(self.meld_list)},
                                              "counts": {"final": len(mrows)}}), encoding="utf-8")
        self.meld_dir = root / "meld_wave"
        write_wave_cache(self.meld_dir, self.cfg, sha256_file(self.meld_list),
                         list(zip([r[0] for r in mrows], waves(rng, [3000, 80000, 7000, 12000, 4000, 9000]))))

    def clips(self, fold_id, role):
        return self.w.manifest.clips_of(self.folds[fold_id].speakers(role))

    def train_sources(self, cache_dir=None):
        w = self.w
        return T.DataSources(manifest_path=w.manifest_path, folds_dir=self.folds_dir,
                             cache_dir=cache_dir or self.wave_dir, stats_path=None,
                             soft_labels_path=w.soft_labels_path, verify_meta=False)

    def eval_sources(self):
        w = self.w
        return E.EvalSources(manifest_path=w.manifest_path, folds_dir=self.folds_dir, cache_dir=self.wave_dir,
                             stats_path=None, verify_meta=False, meld_list=self.meld_list, meld_meta=self.meld_meta,
                             meld_cache_dir=self.meld_dir)

    def argv(self, runs, model, fold=0, *extra):
        return ["--fold", str(fold), "--seed", str(SEED), "--model", model, "--run-group", GROUP, "--device", "cpu",
                "--no-pretrained", "--config", str(self.cfg_path), "--plans-dir", str(self.plans),
                "--runs-dir", str(runs), *extra]


def fake_commit(mp):
    mp.setattr(T, "git_commit_info", lambda exclude=(): None)
    mp.setenv(T.COMMIT_ENV, COMMIT)


@pytest.fixture(scope="module")
def ww(tmp_path_factory, cfg):
    """WaveWorld와 실행 6개(fold 0, 1, 2 x A, B, 2 epoch)와 verify pass 기록."""
    root = tmp_path_factory.mktemp("wavlm_world")
    w = WaveWorld(root, cfg)
    w.runs = root / "runs"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(MW, "hf_config", lambda: tiny_hf_config())
        fake_commit(mp)
        st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
        for f, s, m in E.expected_runs(w.cfg):
            assert T.main(w.argv(w.runs, m, f), sources=w.train_sources()) == 0
            code = VC.main([str(w.runs / GROUP / T.run_name(f, s, m)), "--device", "cpu", "--config", str(w.cfg_path),
                            "--plans-dir", str(w.plans)], sources=w.train_sources())
            assert code == VC.EXIT_PASS
        random.setstate(st[0])
        np.random.set_state(st[1])
        torch.set_rng_state(st[2])
    return w


def run_dir(w, runs, model, fold=0):
    return Path(runs) / GROUP / T.run_name(fold, SEED, model)


def test_dataset_leakage_partial_and_items(ww):
    w, c = ww.w, ww.cfg
    cache = WaveCache(ww.wave_dir, c, w.manifest.sha256)
    ds = CremaWaveDataset(c, ww.folds[0], "train", w.manifest, cache)
    assert ds.clip_ids == ww.clips(0, "train") and ds.manifest_sha256 == w.manifest.sha256
    it = ds[1]
    assert it["x"].shape == (72000,) and it["x"].dtype == torch.float32 and it["n_real"] == len(ww.ys[it["clip_id"]])
    assert torch.equal(it["x"][:it["n_real"]], torch.from_numpy(ww.ys[it["clip_id"]])) and not it["x"][it["n_real"]:].any()
    assert set(it) == {"x", "n_real", "label", "speaker_id", "clip_id"}
    with pytest.raises(LeakageError):
        CremaWaveDataset(c, ww.folds[0], "train", w.manifest, cache, clip_ids=ww.clips(0, "val"))
    from src.soft_labels import load_soft_labels
    soft = load_soft_labels(c, w.manifest, w.soft_labels_path, None, False)
    with pytest.raises(LeakageError):
        CremaWaveDataset(c, ww.folds[0], "test", w.manifest, cache, soft_labels=soft)
    assert "soft" in CremaWaveDataset(c, ww.folds[0], "val", w.manifest, cache, soft_labels=soft)[0]
    part = ww.root / "partial_wave"
    keep = ww.clips(0, "train")[:5]
    write_wave_cache(part, c, w.manifest.sha256, [(k, ww.ys[k]) for k in keep], partial=True)
    pc = WaveCache(part, c, w.manifest.sha256)
    with pytest.raises(CacheMismatchError, match="시험용"):
        CremaWaveDataset(c, ww.folds[0], "train", w.manifest, pc)
    assert len(CremaWaveDataset(c, ww.folds[0], "train", w.manifest, pc, allow_partial_cache=True)) == len(ds)
    with pytest.raises(CacheMismatchError):
        CremaWaveDataset(c, ww.folds[0], "train", w.manifest, WaveCache(ww.wave_dir, c, w.manifest.sha256, False))
    from src.meld import load_meld_list
    ml = load_meld_list(c, ww.meld_list, ww.meld_meta)
    mc = WaveCache(ww.meld_dir, c, ml.sha256)
    md = MeldWaveDataset(c, ml, mc)
    assert len(md) == 6 and set(md[1]) == {"x", "n_real", "label", "clip_id"} and md[1]["n_real"] == 72000
    with pytest.raises(CacheMismatchError):
        MeldWaveDataset(c, ml, WaveCache(ww.wave_dir, c, w.manifest.sha256))


def test_training_refuses_partial_cache_except_smoke(ww, tmp_path, monkeypatch):
    monkeypatch.setattr(MW, "hf_config", lambda: tiny_hf_config())
    fake_commit(monkeypatch)
    part = tmp_path / "partial"
    w = ww.w
    plan_clips = set(ww.clips(0, "train")) | set(ww.clips(0, "val"))
    write_wave_cache(part, ww.cfg, w.manifest.sha256, [(k, ww.ys[k]) for k in w.manifest.clip_ids if k in plan_clips],
                     partial=True)
    assert T.main(ww.argv(tmp_path / "runs", "A"), sources=ww.train_sources(part)) == T.EXIT_RUN_ERROR
    assert T.main(ww.argv(tmp_path / "runs", "A", 0, "--smoke-steps", "1"), sources=ww.train_sources(part)) == 0


def test_pair_runs_match_and_record_time_masks(ww):
    a, b = run_dir(ww, ww.runs, "A"), run_dir(ww, ww.runs, "B")
    assert T.check_pair(a, b) == []
    ma = json.loads((a / T.RUN_META).read_text(encoding="utf-8"))
    idn = ma["identity"]
    assert idn["norm_mean"] is None and idn["norm_std"] is None and idn["cache_data_sha256"]
    assert ma["norm_stats"] is None and ma["config"]["input_kind"] == "waveform" and ma["config"]["channel_mode"] is None
    assert ma["model"]["hf_config"]["num_hidden_layers"] == 2 and ma["model"]["n_frozen_params"] > 0
    groups = {g["name"]: g for g in ma["optimizer"]["param_groups"]}
    assert groups["backbone"]["lr"] == 5e-5 * T.lr_factor(4, 2, 4) or groups["backbone"]["base_lr"] == 5e-5
    with open(a / T.STEP_LOG, newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) >= 4 and len({r["specaug_sha256"] for r in rows}) == len(rows)
    assert all(len(r["specaug_sha256"]) == 64 for r in rows)


def test_resume_matches_uninterrupted_run(ww, tmp_path, monkeypatch):
    """끊었다 이어 간 실행(epoch 1에서 멈춤, resume)의 마지막 가중치가 끊지 않은 실행과 같다 (시간 마스크, dropout,
    layerdrop 난수가 이어진다)."""
    monkeypatch.setattr(MW, "hf_config", lambda: tiny_hf_config())
    fake_commit(monkeypatch)
    runs = tmp_path / "runs"
    assert T.main(ww.argv(runs, "B", 0, "--stop-after-epoch", "1"), sources=ww.train_sources()) == 0
    assert T.main(ww.argv(runs, "B", 0, "--resume"), sources=ww.train_sources()) == 0
    got = torch.load(run_dir(ww, runs, "B") / T.CKPT_DIR / T.LAST, map_location="cpu", weights_only=False)
    want = torch.load(run_dir(ww, ww.runs, "B") / T.CKPT_DIR / T.LAST, map_location="cpu", weights_only=False)
    assert got["model_state"].keys() == want["model_state"].keys()
    assert all(torch.equal(got["model_state"][k], want["model_state"][k]) for k in want["model_state"])


def test_evaluate_predict_and_metrics_with_waveform(ww, tmp_path, monkeypatch):
    monkeypatch.setattr(MW, "hf_config", lambda: tiny_hf_config())
    fake_commit(monkeypatch)
    runs = tmp_path / "runs"
    shutil.copytree(ww.runs, runs)
    base = ["--run-group", GROUP, "--runs-dir", str(runs), "--config", str(ww.cfg_path)]
    assert E.main(["predict", *base, "--device", "cpu"], sources=ww.eval_sources()) == 0
    out = runs / GROUP / ww.cfg["evaluation"]["dir"]
    meta = json.loads((out / E.PRED_META).read_text(encoding="utf-8"))
    assert meta["data"]["norm_stats_file_sha256"] is None and meta["data"]["meld_n_truncated"] == 1
    assert meta["inference"]["normalization"].startswith("없음") and len(meta["runs"]) == 6
    with open(out / E.OOF_FILE, newline="", encoding="utf-8") as fp:
        oof = list(csv.DictReader(fp))
    assert sorted(r["clip_id"] for r in oof if r["model"] == "A") == sorted(
        c for f in ww.FOLDS for c in ww.clips(f, "test"))
    # 예측이 직접 계산한 값과 같다 (fold 1, B, test clip 하나)
    best = T.load_checkpoint(run_dir(ww, runs, "B", 1) / T.CKPT_DIR / T.BEST)
    net = E._load_model(ww.cfg, "B", SEED, best["model_state"], CPU).eval()
    cid = ww.clips(1, "test")[2]
    with torch.inference_mode():
        p = torch.softmax(net(*batch_of([ww.ys[cid]])).double(), 1)[0]
    row = next(r for r in oof if r["clip_id"] == cid and r["model"] == "B")
    assert np.allclose([float(row[f"prob_{k}"]) for k in ww.cfg["labels"]["class_names"]], p.numpy(), atol=1e-6)
    assert E.main(["metrics", *base], sources=ww.eval_sources()) == 0
    assert (out / E.SUMMARY_FILE).is_file()


def test_eval_ravdess_with_waveform(ww, tmp_path, monkeypatch):
    monkeypatch.setattr(MW, "hf_config", lambda: tiny_hf_config())
    fake_commit(monkeypatch)
    runs = tmp_path / "runs"
    shutil.copytree(ww.runs, runs)
    assert E.main(["predict", "--run-group", GROUP, "--runs-dir", str(runs), "--config", str(ww.cfg_path), "--device",
                   "cpu"], sources=ww.eval_sources()) == 0
    BL = ER.BL
    names = ww.cfg["labels"]["class_names"]
    inv = {v: k for k, v in BL.LABEL_MAP.items()}
    code_of = {v: k for k, v in BL.EMOTIONS.items()}
    rows, items = [], []
    rng = np.random.default_rng(8)
    for a in ("01", "02"):
        for j in range(6):
            emo = inv[names[j]]
            cid = f"03-01-{code_of[emo]}-01-01-01-{a}"
            n = (5000, 72000, 9000, 15000, 30000, 8000)[j]
            rows.append([cid, f"RAVDESS/Actor_{a}/{cid}.wav", a, code_of[emo], emo, j, "01", "01", "01",
                         int(BL.is_strong(emo, "01")), 1, 48000, "1.0", "0" * 64])
            items.append((cid, waves(rng, [n])[0]))
    rlist = tmp_path / "ravdess_list.csv"
    rlist.write_bytes(BL.csv_bytes(BL.COLUMNS, rows))
    rmeta = tmp_path / "ravdess_meta.json"
    rmeta.write_text(json.dumps({"outputs_sha256": {rlist.name: sha256_file(rlist)},
                                 "counts": {"final": len(rows), "strong": sum(r[9] for r in rows)}}), encoding="utf-8")
    rdir = tmp_path / "ravdess_wave"
    write_wave_cache(rdir, ww.cfg, sha256_file(rlist), items)
    src = ER.RavdessSources(manifest_path=ww.w.manifest_path, folds_dir=ww.folds_dir, cache_dir=ww.wave_dir,
                            stats_path=None, verify_meta=False, ravdess_list=rlist, ravdess_meta=rmeta,
                            ravdess_cache_dir=rdir)
    out = tmp_path / "rav.json"
    code = ER.main(["--runs-dir", str(runs), "--run-group", GROUP, "--config", str(ww.cfg_path), "--device", "cpu",
                    "--out", str(out)], sources=src)
    assert code == ER.EXIT_OK
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["counts"]["clips"] == 12 and res["counts"]["n_truncated"] == 0
    assert res["inference"]["normalization"] == "없음 (파형 입력)"
    assert "src/models_wavlm.py" in res["code"]["checked_inference_code"]
    assert set(res["code"]["checked_feature_code"]) == set(BW.FEATURE_CODE)


# ---------- 실제 데이터 (있으면) ----------
def _real_or_skip(cfg, rel):
    root = data_root(cfg)
    if not (root / rel).exists():
        pytest.skip(f"원본 데이터가 없다 ({root / rel})")


@pytest.mark.parametrize("dataset,logmel_env,list_sha", [
    ("crema", "LOGMEL_CACHE_DIR", None), ("meld", "MELD_LOGMEL_CACHE_DIR", None),
    ("ravdess", "RAVDESS_LOGMEL_CACHE_DIR", None)])
def test_real_wave_cache_matches_logmel_cache(tmp_path, dataset, logmel_env, list_sha, capsys):
    """시험용 파형 캐시(몇 clip)에서 다시 계산한 log-mel이 기존 log-mel 캐시와 바이트 단위로 같다 (같은 샘플)."""
    c = load_config(E3W)
    _real_or_skip(c, {"crema": "CREMA-D", "meld": "MELD", "ravdess": "RAVDESS"}[dataset])
    lm = os.environ.get(logmel_env)
    if not lm or not (Path(lm) / "meta.json").is_file():
        pytest.skip(f"{logmel_env} log-mel 캐시가 없다")
    out = tmp_path / dataset
    assert BW.main(["--dataset", dataset, "--limit", "4", "--out", str(out), "--compare-logmel", lm]) == 0
    assert "다른 clip 0개" in capsys.readouterr().out
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["selection"]["partial"] is True and meta["n_clips"] == 4
    assert BW.main(["--dataset", dataset, "--limit", "4", "--out", str(out)]) == 1  # 덮어쓰지 않는다


def test_builder_refuses_partial_build_at_default_location(tmp_path, monkeypatch, capsys):
    c = load_config(E3W)
    monkeypatch.setenv(c["cache"]["dir_env"], str(tmp_path / "crema_default"))
    assert BW.main(["--dataset", "crema", "--limit", "3"]) == 1
    assert "기본 위치" in capsys.readouterr().err and not (tmp_path / "crema_default").exists()


def test_real_pretrained_ab_identical_init():
    if not (model_dir(MW.HF_KEY) / MW.WEIGHTS_FILE).is_file():
        pytest.skip("WavLM 가중치 파일이 없다 (HF_WEIGHTS_DIR)")
    c = load_config(E3W)
    rec = MW.weights_record()
    assert rec["sha256"] == "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51"
    a = build_model("A", c, SEED)
    b = build_model("B", c, SEED)
    assert a.pretrained and T.init_hashes(a, "A")["backbone_classifier"] == T.init_hashes(b, "B")["backbone_classifier"]
    assert sum(p.numel() for p in a.parameters() if not p.requires_grad) == 4200448


# ---------- preflight (원격 실행 전 점검, E3-W) ----------
def _preflight(w, tmp_path, cache_dir=None, **model):
    c = yaml.safe_load(w.cfg_path.read_text(encoding="utf-8"))
    c["sampler"]["batch_plans_dir"] = str(w.plans)
    c["model"].update(model)
    path = tmp_path / f"pf_{len(list(tmp_path.glob('pf_*.yaml')))}.yaml"
    path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    out = tmp_path / f"{path.stem}.json"
    code = PF.main(["--config", str(path), "--runs-dir", str(tmp_path / "runs"), "--out", str(out)],
                   sources=w.train_sources(cache_dir), plan_runner=lambda cp, seeds: (0, "PASS\n"))
    res = json.loads(out.read_text(encoding="utf-8"))
    return code, {x["id"]: x for x in res["items"]}


def test_preflight_wave_cache_and_hf_weights(ww, tmp_path, monkeypatch):
    """preflight는 파형 캐시를 학습과 같은 클래스로 열어 sha256과 fold별 train Dataset을 보고, 시험용 부분 캐시를 거부한다.
    WavLM 가중치는 HF_WEIGHTS_DIR에서 확인하고 없으면 경로를 알려 주고 fail이다 (내려받지 않는다)."""
    fake_commit(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    code, items = _preflight(ww, tmp_path, pretrained=False)
    assert items["cache"]["status"] == "pass" and items["weights"]["status"] == "skip"
    v = items["cache"]["values"]
    assert v["input_kind"] == "waveform" and v["cache_dir_env"] == "CREMA_WAVE_CACHE_DIR" and v["partial"] is False
    assert v["cache_data_sha256"] == json.loads((ww.wave_dir / "meta.json").read_text(encoding="utf-8"))["data_sha256"]
    assert items["batch_plans"]["status"] == "pass" and code == PF.EXIT_OK

    part = tmp_path / "wave_partial"
    ids = ww.w.manifest.clip_ids
    write_wave_cache(part, ww.cfg, ww.w.manifest.sha256, [(cid, ww.ys[cid]) for cid in ids], partial=True)
    code, items = _preflight(ww, tmp_path, cache_dir=part, pretrained=False)
    assert code == PF.EXIT_FAIL and items["cache"]["status"] == "fail" and "부분 캐시" in items["cache"]["detail"]
    few = tmp_path / "wave_few"
    write_wave_cache(few, ww.cfg, ww.w.manifest.sha256, [(cid, ww.ys[cid]) for cid in ids[:-1]])
    code, items = _preflight(ww, tmp_path, cache_dir=few, pretrained=False)
    assert code == PF.EXIT_FAIL and items["cache"]["status"] == "fail"

    empty = tmp_path / "hf_empty"
    empty.mkdir()
    monkeypatch.setenv("HF_WEIGHTS_DIR", str(empty))
    code, items = _preflight(ww, tmp_path, pretrained=True)
    assert code == PF.EXIT_FAIL and items["weights"]["status"] == "fail"
    assert str(empty / "wavlm_base_plus") in items["weights"]["detail"] and "내려받지 않는다" in items["weights"]["detail"]
    assert items["weights"]["values"]["weights_dir_env_set"] is True
    rec = {"key": "wavlm_base_plus", "dir": str(empty / "wavlm_base_plus"), "sha256": "a" * 64,
           "files": {"model.safetensors": {"size": 1, "sha256": "a" * 64}}}
    monkeypatch.setattr(T, "backbone_weights_record", lambda cfg: rec)
    code, items = _preflight(ww, tmp_path, pretrained=True)
    assert items["weights"]["status"] == "pass" and code == PF.EXIT_OK
