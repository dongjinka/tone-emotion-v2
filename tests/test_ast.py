"""E3-T AST 입력과 모델 (docs/design.md 14.4절, src/input_ast.py, src/models_ast.py, scripts/build_ast_cache.py).

확인
  입력: fbank와 정규화, 패딩이 ASTFeatureExtractor(max_length 512) 출력과 비트 단위로 같다. 72,000 샘플이면 448 프레임,
    패딩 칸은 0.467032, 값이 0인 mel 필터는 index 3 하나이고 그 채널은 log(eps)다. 설정 값이 정의와 다르면 거부한다.
    v2 설정의 전처리 해시는 그대로다.
  캐시: 같은 입력이면 바이트 단위로 같다, 덮어쓰지 않는다, log-mel 캐시와 서로 섞이지 않는다, 부분 캐시는 평가에 쓰지 않는다.
  Dataset: 항목 키와 x [1, 128, 512], log-mel Dataset의 누수 검사(역할 화자, test에 soft label 금지)를 그대로 한다.
  SpecAugment: [mel, 시간] 배치에 넣은 결과가 AST의 [시간, mel] 배치에 같은 마스크를 넣은 것과 같다.
  모델: 같은 seed면 A와 B의 백본과 분류 헤드가 같고 전역 난수 상태를 건드리지 않는다, h는 cls와 distillation 토큰 출력의
    평균이다, 패치는 주파수 바깥 시간 안쪽 순서라 위치 임베딩을 시간 축으로 자른다, gradient checkpointing을 켜도 결과가 같다,
    Speaker ID 인자가 없다.
  위치 임베딩 자르기: [:, 2:]를 [1, 12, 101, 768]로 보고 시간 25 ~ 74를 쓴 것과 같다 (원 AST 코드의 식과도 같다).
  사전학습 가중치(고정 폴더가 있을 때만): 가중치 파일의 백본 텐서가 모두 실리고(위치 임베딩은 자른 값) 분류 헤드만 버려진다.
"""
import copy
import inspect
import json

import numpy as np
import pytest
import torch

from src import input_ast as IA
from src import models_ast as MA
from src.audio_features import CacheMismatchError, LeakageError, LogMelCache
from src.augment import apply_masks_, augment_settings, mask_generator, sample_masks, spec_augment_
from src.config import feature_config, feature_config_hash, load_config, repo_path, validate
from src.models import build_model, derive_seed

PAD = np.float32((np.float32(0.0) - -4.2677393) / (4.5689974 * 2))


@pytest.fixture(scope="module")
def acfg():
    return load_config(repo_path("configs/e3_t.yaml"))


@pytest.fixture(scope="module")
def small_cfg(acfg):
    """모델 테스트용: 층만 2개로 줄인 설정 (구조 값과 입력은 그대로)."""
    c = copy.deepcopy(acfg)
    c["model"]["ast"]["num_hidden_layers"] = 2
    return c


@pytest.fixture(scope="module")
def fbank(acfg):
    return IA.Fbank(acfg)


def waves(seed=0):
    g = np.random.default_rng(seed)
    out = []
    for n in (72000, 40000, 400, 12345, 159 + 400):
        x = (0.1 * g.standard_normal(n) * np.sin(np.linspace(0, 40, n)) ** 2).astype(np.float32)
        out.append(np.round(x * 32768).clip(-32768, 32767).astype(np.float32) / np.float32(32768.0))
    return out


# ---------- 입력 ----------
def test_matches_feature_extractor_bitwise(acfg, fbank):
    from transformers import ASTFeatureExtractor
    from transformers.utils import is_speech_available
    if is_speech_available():
        pytest.skip("torchaudio가 있으면 추출기가 numpy 경로를 쓰지 않는다")
    fe = ASTFeatureExtractor(max_length=512)
    s = IA.ast_settings(acfg)
    for x in waves():
        want = fe(x, sampling_rate=16000, return_tensors="np")["input_values"][0]  # [512, 128]
        f = fbank(x)
        got = IA.make_ast_input(np.ascontiguousarray(f.T), s["mean"], s["std"], s["max_length"], s["padding_value"])
        assert got.dtype == torch.float32 and got.shape == (1, 128, 512)
        assert np.array_equal(got[0].numpy().T, want)


def test_frames_padding_and_zero_filter(acfg, fbank):
    s = IA.ast_settings(acfg)
    assert fbank.frames(72000) == 448 and fbank.frames(400) == 1 and fbank.frames(399) == 0
    assert fbank.zero_filters == [3]
    x = waves()[1]
    f = fbank(x)
    assert f.shape == (1 + (len(x) - 400) // 160, 128) and f.dtype == np.float32
    assert np.all(f[:, 3] == np.float32(np.log(np.float32(1.192092955078125e-07))))
    inp = IA.make_ast_input(np.ascontiguousarray(f.T), s["mean"], s["std"], 512, 0.0)[0]
    assert torch.all(inp[:, f.shape[0]:] == torch.tensor(PAD))
    assert abs(float(PAD) - 0.467032) < 1e-6
    with pytest.raises(ValueError):
        fbank(np.zeros(399, np.float32))
    with pytest.raises(ValueError):
        IA.make_ast_input(np.zeros((128, 513), np.float32), s["mean"], s["std"], 512, 0.0)


@pytest.mark.parametrize("key,value", [("hop_length", 128), ("max_length", 1024 + 1), ("mean", -4.0), ("window", "hann"),
                                       ("min_frequency", 20), ("dither", 1.0), ("padding_value", 0.5)])
def test_unsupported_ast_settings_rejected(acfg, key, value):
    c = copy.deepcopy(acfg)
    c["ast_fbank"][key] = value
    with pytest.raises(ValueError):
        validate(c)


def test_feature_config_dispatch(cfg, acfg):
    assert set(feature_config(cfg)) == {"audio", "features"}
    assert feature_config_hash(cfg).startswith("9202ec5c")  # v2 캐시의 해시 그대로 (tests/test_train.py FEATURE_HASH)
    assert set(feature_config(acfg)) == {"audio", "ast_fbank"}
    assert feature_config_hash(acfg) != feature_config_hash(cfg)


def test_e3_t_config_differs_from_v2_only_in_section_14(cfg, acfg):
    same = ("data", "labels", "audio", "features", "normalization", "loss", "augment", "sampler", "scheduler",
            "diagnostics", "runtime", "runs")
    for k in same:
        assert acfg[k] == cfg[k], k
    assert acfg["optimizer"] == {**cfg["optimizer"], "lr_backbone": 1.0e-5}
    assert acfg["training"] == {**cfg["training"], "seeds": [2026]}
    assert acfg["input"] == {"kind": "ast_fbank"}
    m = {k: v for k, v in acfg["model"].items() if k != "ast"}
    assert m == {**{k: v for k, v in cfg["model"].items() if k != "pool_time_stride"},
                 "backbone": "ast_audioset", "feature_dim": 768, "pooling": "ast_pooler"}


# ---------- 캐시 ----------
def synth_clips(n_list, seed=0):
    g = np.random.default_rng(seed)
    arrays = {}
    for i, n in enumerate(n_list):
        arrays[f"c{i:02d}"] = (0.05 * g.standard_normal(n)).astype(np.float32)
    return arrays


def build(tmp, acfg, arrays, selection=None, manifest_sha="m" * 64):
    def read(cid):
        return arrays[cid], "0" * 64
    fields = {"manifest_sha256": manifest_sha,
              "selection": selection or {"limit": None, "partial": False, "rule": "테스트"}}
    return IA.build_ast_cache(tmp, [(c, len(a)) for c, a in arrays.items()], acfg, fields, read)


def test_cache_roundtrip_and_bytes(tmp_path, acfg, fbank):
    arrays = synth_clips([72000, 90000, 400, 5000])
    m1 = build(tmp_path / "a", acfg, arrays)
    m2 = build(tmp_path / "b", acfg, arrays)
    for n in ("logmel.npy", "index.csv", "meta.json"):
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes()
    assert m1 == m2 and m1["cache_format"] == IA.CACHE_FORMAT and m1["zero_mel_filters"] == [3]
    assert m1["n_truncated"] == 1 and m1["n_frames_total"] == 448 + 448 + 1 + fbank.frames(5000)
    c = IA.AstFbankCache(tmp_path / "a", acfg, "m" * 64)
    for cid, x in arrays.items():
        want = fbank(x[:72000])
        assert np.array_equal(c.get(cid), want.T)
    with pytest.raises(FileExistsError):
        build(tmp_path / "a", acfg, arrays)


def test_cache_kinds_do_not_mix(tmp_path, cfg, acfg):
    build(tmp_path / "a", acfg, synth_clips([8000]))
    with pytest.raises(CacheMismatchError):
        LogMelCache(tmp_path / "a", acfg, "m" * 64)  # cache_format이 다르다
    with pytest.raises(CacheMismatchError):
        IA.AstFbankCache(tmp_path / "a", acfg, "x" * 64)  # 다른 목록
    c = copy.deepcopy(acfg)
    c["audio"]["max_seconds"], c["audio"]["max_samples"] = 4.0, 64000
    with pytest.raises(CacheMismatchError):
        IA.AstFbankCache(tmp_path / "a", c, "m" * 64)  # 전처리 설정 해시


def test_partial_cache_refused_for_evaluation(tmp_path, acfg):
    build(tmp_path / "p", acfg, synth_clips([8000]), selection={"limit": 1, "partial": True, "rule": "테스트"})
    assert IA.AstFbankCache(tmp_path / "p", acfg, "m" * 64).partial
    with pytest.raises(CacheMismatchError):
        IA.open_eval_cache(tmp_path / "p", acfg, "m" * 64)


def test_build_script_limit_refuses_default_dir(acfg, monkeypatch, tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_ast_cache_script", repo_path("scripts/build_ast_cache.py"))
    BA = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(BA)
    monkeypatch.setenv("AST_FBANK_CACHE_DIR", str(tmp_path / "default"))
    assert BA.main(["--dataset", "cremad", "--limit", "3"]) == 2
    assert not (tmp_path / "default").exists()
    assert BA.pick(10, 3) == [0, 3, 6] and BA.pick(4, None) == [0, 1, 2, 3]


# ---------- Dataset ----------
def ast_world_cache(world, acfg, tmp_path, fbank):
    """SynthWorld의 manifest clip마다 실제 프레임 수가 다른 AST 캐시 (n_real 1 ~ 448)."""
    n_real = (1, 37, 200, 446, 447, 448)
    rows = []
    g = np.random.default_rng(1)
    for i, cid in enumerate(world.manifest.clip_ids):
        k = n_real[i % len(n_real)]
        rows.append((cid, (g.normal(-8, 3, size=(128, k))).astype(np.float32), k))
    w = IA.AstCacheWriter(tmp_path / "ast", 128, sum(k for *_, k in rows), 400, 160)
    for cid, a, k in rows:
        n_used = 400 + (k - 1) * 160
        w.add(cid, a, n_used, n_used, False, "0" * 64)
    w.finish({"cache_format": IA.CACHE_FORMAT, "feature_config_sha256": feature_config_hash(acfg),
              "manifest_sha256": world.manifest.sha256, "selection": {"limit": None, "partial": False, "rule": "t"}})
    return IA.AstFbankCache(tmp_path / "ast", acfg, world.manifest.sha256), {c: a for c, a, _ in rows}


def test_dataset_items_and_leakage_checks(world, acfg, tmp_path, fbank):
    from src.soft_labels import load_soft_labels
    cache, arrays = ast_world_cache(world, acfg, tmp_path, fbank)
    norm = IA.fixed_norm(acfg, 0, cache)
    assert norm.clip_list_sha256 is None and norm.complete and (norm.mean, norm.std) == (-4.2677393, 4.5689974)
    soft = load_soft_labels(acfg, world.manifest, world.soft_labels_path, None, False)
    ds = IA.CremaAstDataset(acfg, world.folds[0], "train", world.manifest, cache, norm, soft_labels=soft)
    assert ds.clip_ids == world.clips(0, "train")
    it = ds[3]
    assert set(it) == {"x", "n_real", "label", "speaker_id", "clip_id", "soft"}
    assert it["x"].shape == (1, 128, 512) and it["n_real"] == arrays[it["clip_id"]].shape[1]
    want = IA.make_ast_input(arrays[it["clip_id"]], -4.2677393, 4.5689974, 512, 0.0)
    assert torch.equal(it["x"], want)
    with pytest.raises(LeakageError):  # test 역할에 soft label
        IA.CremaAstDataset(acfg, world.folds[0], "test", world.manifest, cache, norm, soft_labels=soft)
    with pytest.raises(LeakageError):  # 다른 역할의 clip
        IA.CremaAstDataset(acfg, world.folds[0], "train", world.manifest, cache, norm,
                           clip_ids=world.clips(0, "test")[:1])
    with pytest.raises(ValueError):  # 다른 fold의 정규화 자리
        IA.CremaAstDataset(acfg, world.folds[0], "val", world.manifest, cache, IA.fixed_norm(acfg, 1, cache))
    logmel = LogMelCache(world.cache_dir, world.cfg, world.manifest.sha256)
    with pytest.raises(CacheMismatchError):  # log-mel 캐시를 AST Dataset에
        IA.CremaAstDataset(acfg, world.folds[0], "val", world.manifest, logmel, norm)
    with pytest.raises(CacheMismatchError):  # 데이터 sha256을 확인하지 않은 캐시
        IA.fixed_norm(acfg, 0, IA.AstFbankCache(tmp_path / "ast", acfg, world.manifest.sha256, verify_data=False))


def test_list_dataset_and_eval_dispatch(world, acfg, tmp_path, fbank):
    import src.evaluate as E
    from src.meld import MeldList
    cache, arrays = ast_world_cache(world, acfg, tmp_path, fbank)
    ids = tuple(world.manifest.clip_ids)
    ml = MeldList(path=tmp_path / "l.csv", sha256=world.manifest.sha256, clip_ids=ids, wav_path=ids,
                  label=tuple(0 for _ in ids), dialogue_id=tuple(0 for _ in ids), meld_speaker=ids, meta={})
    ds = IA.MeldAstDataset(acfg, ml, cache, IA.fixed_norm(acfg, 1, cache), 1)
    it = ds[5]
    assert set(it) == {"x", "n_real", "label", "clip_id"} and it["x"].shape == (1, 128, 512)

    assert type(E.list_eval_dataset(acfg, ml, cache, IA.fixed_norm(acfg, 1, cache), 1)) is IA.MeldAstDataset
    test_ds = E.crema_eval_dataset(acfg, world.folds[0], world.manifest, cache, IA.fixed_norm(acfg, 0, cache))
    assert type(test_ds) is IA.CremaAstDataset and test_ds.clip_ids == world.clips(0, "test")


# ---------- SpecAugment ----------
def test_specaugment_layout_equivalence(world, acfg, tmp_path, fbank):
    cache, _ = ast_world_cache(world, acfg, tmp_path, fbank)
    ds = IA.CremaAstDataset(acfg, world.folds[0], "train", world.manifest, cache, IA.fixed_norm(acfg, 0, cache))
    items = [ds[i] for i in range(len(ds))]
    x = torch.stack([b["x"] for b in items])
    n_real = torch.tensor([b["n_real"] for b in items])
    aug = acfg["augment"]
    ref = x[:, 0].transpose(1, 2).clone()  # AST 배치 [B, 시간, mel]
    masks, _ = spec_augment_(x, n_real, aug, 2026, 0, 1, 3)
    again = sample_masks(n_real, 128, aug, mask_generator(2026, aug["rng_stream"], 0, 1, 3))
    assert torch.equal(masks, again)
    nf = augment_settings(aug)[0]
    for i, k in enumerate(n_real.tolist()):
        for j, (start, w) in enumerate(masks[i].tolist()):
            if j < nf:
                ref[i, :k, start:start + w] = 0.0  # mel 축, 실제 프레임만
            else:
                ref[i, start:start + w, :] = 0.0  # 시간 축
                assert start + w <= k
    assert torch.equal(x[:, 0].transpose(1, 2), ref)
    assert torch.all(x[:, 0, :, 448:] == torch.tensor(PAD))  # 패딩 구간은 그대로
    y = torch.stack([b["x"] for b in items])
    apply_masks_(y, n_real, masks, nf, 0.0)
    assert torch.equal(x, y)


# ---------- 모델 ----------
def test_ab_same_init_rng_untouched_and_projector_stream(small_cfg):
    before = torch.get_rng_state().clone()
    a = build_model("A", small_cfg, 2026, pretrained=False)
    b = build_model("B", small_cfg, 2026, pretrained=False)
    assert torch.equal(before, torch.get_rng_state())
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sa) == {k for k in sb if not k.startswith("projector.")}
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    a2 = build_model("A", small_cfg, 2026, pretrained=False)
    assert all(torch.equal(v, a2.state_dict()[k]) for k, v in sa.items())
    c = build_model("A", small_cfg, 2027, pretrained=False)
    assert not torch.equal(sa["classifier.weight"], c.state_dict()["classifier.weight"])
    assert b.projection_seed == derive_seed(2026, "projection_head")
    assert isinstance(a, MA.AstModelA) and isinstance(b, MA.AstModelB) and not a.pretrained
    assert a.backbone.config.max_length == 512 and a.backbone.embeddings.position_embeddings.shape == (1, 602, 768)
    assert a.attn_implementation == "eager"


def test_features_are_pooler_output_and_shapes(small_cfg):
    m = build_model("B", small_cfg, 2026, pretrained=False).eval()
    x = torch.randn(3, 1, 128, 512)
    n = torch.tensor([448, 10, 1])
    with torch.no_grad():
        h = m.forward_features(x, n)
        out = m.backbone(input_values=x[:, 0].transpose(1, 2))
        seq = out.last_hidden_state
        assert seq.shape == (3, 602, 768)
        assert torch.allclose(h, (seq[:, 0] + seq[:, 1]) / 2) and torch.equal(h, out.pooler_output)
        assert m.forward(x, n).shape == (3, 6)
        z = m.project(h)
        assert torch.allclose(z.norm(dim=1), torch.ones(3))
        assert torch.equal(m.forward_features(x, torch.tensor([1, 1, 1])), h)  # n_real은 값에 쓰지 않는다
    for bad in (torch.randn(2, 1, 128, 451), torch.randn(2, 3, 128, 512), torch.randn(2, 128, 512)):
        with pytest.raises(ValueError):
            m.forward_features(bad, torch.tensor([1, 1]))
    with pytest.raises(ValueError):
        m.forward_features(torch.randn(2, 1, 128, 512), torch.tensor([1]))


def test_patch_order_is_frequency_outer_time_inner(small_cfg):
    """시간 프레임 0 ~ 9만 바꾸면 시간 패치 0의 임베딩만 바뀐다 (주파수 12개 모두). 위치 임베딩 자르기의 전제."""
    m = build_model("A", small_cfg, 2026, pretrained=False)
    pe = m.backbone.embeddings.patch_embeddings
    x = torch.zeros(1, 512, 128)
    y = x.clone()
    y[0, 0:10, :] = 1.0
    with torch.no_grad():
        d = (pe(y) - pe(x)).abs().sum(-1)[0]  # [600]
    changed = set(torch.nonzero(d > 0).flatten().tolist())
    assert changed == {f * 50 + 0 for f in range(12)}


def test_gradient_checkpointing_same_result(small_cfg):
    c = copy.deepcopy(small_cfg)
    c["model"]["ast"]["gradient_checkpointing"] = True
    x = torch.randn(2, 1, 128, 512)
    n = torch.tensor([448, 100])
    out = []
    for conf in (small_cfg, c):
        m = build_model("A", conf, 2026, pretrained=False).train()
        loss = m(x, n).logsumexp(1).sum()
        loss.backward()
        out.append((loss.detach(), {k: p.grad.clone() for k, p in m.named_parameters()}))
    assert torch.equal(out[0][0], out[1][0])
    assert all(torch.equal(out[0][1][k], out[1][1][k]) for k in out[0][1])


def test_eager_and_sdpa_agree(small_cfg):
    c = copy.deepcopy(small_cfg)
    c["model"]["ast"]["attn_implementation"] = "sdpa"
    x = torch.randn(2, 1, 128, 512)
    a = build_model("A", small_cfg, 2026, pretrained=False).eval()
    s = build_model("A", c, 2026, pretrained=False).eval()
    assert s.attn_implementation == "sdpa"
    with torch.no_grad():
        assert torch.allclose(a(x, torch.tensor([1, 1])), s(x, torch.tensor([1, 1])), atol=1e-5)


def test_no_speaker_argument():
    for f in (MA.AstModelA.forward, MA.AstModelA.forward_features):
        assert list(inspect.signature(f).parameters) == ["self", "x", "n_real"]
    assert list(inspect.signature(MA.AstModelB.project).parameters) == ["self", "h"]


@pytest.mark.parametrize("path,value", [(("model", "pooling"), "masked_mean"), (("model", "feature_dim"), 512),
                                        (("model", "ast", "attn_implementation"), "flash_attention_2"),
                                        (("model", "ast", "hidden_dropout_prob"), 0.1)])
def test_unsupported_model_settings(small_cfg, path, value):
    c = copy.deepcopy(small_cfg)
    d = c
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value
    with pytest.raises(ValueError):
        MA.ast_model_settings(c)


def test_train_config_checks(cfg, acfg):
    from src.train import RunError, build_optimizer, check_train_config
    check_train_config(acfg)
    check_train_config(cfg)
    c = copy.deepcopy(acfg)
    c["input"]["channel_mode"] = "replicate"
    with pytest.raises(RunError):
        check_train_config(c)
    c = copy.deepcopy(acfg)
    c["model"]["pooling"] = "masked_mean"
    with pytest.raises(RunError):
        check_train_config(c)
    small = copy.deepcopy(acfg)
    small["model"]["ast"]["num_hidden_layers"] = 1
    m = build_model("B", small, 2026, pretrained=False)
    opt = build_optimizer(m, "B", small)
    lrs = {g["name"]: g["lr"] for g in opt.param_groups}
    assert lrs == {"backbone": 1.0e-5, "classifier": 1.0e-3, "projector": 1.0e-3}
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(m.parameters()))


def _with(c, path, value):
    c = copy.deepcopy(c)
    d = c
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = value
    return c


def test_cross_experiment_combinations_refused(cfg, acfg):
    """E3-L(normalization.level), E3-W(waveform, wavlm_base_plus), E3-T(ast_fbank, ast_audioset)를 섞은 설정은 거부한다."""
    from src.train import RunError, check_train_config
    wcfg = load_config(repo_path("configs/e3_w.yaml"))
    lcfg = load_config(repo_path("configs/e3_l.yaml"))
    for c in (cfg, acfg, wcfg, lcfg):
        check_train_config(c)
    bad = [
        _with(acfg, ("model", "backbone"), "wavlm_base_plus"),  # wavlm에 AST 입력
        _with(acfg, ("model", "backbone"), "resnet18"),  # ResNet에 AST 입력
        _with(cfg, ("model", "backbone"), "ast_audioset"),  # AST 백본에 log-mel 입력
        _with(wcfg, ("model", "backbone"), "ast_audioset"),  # AST 백본에 파형 입력
        _with(wcfg, ("input", "kind"), "ast_fbank"),  # wavlm에 AST 입력
        _with(_with(acfg, ("normalization", "level"), "utterance_mean"), ("normalization", "level_floor_atol"), 1e-6),
        _with(_with(wcfg, ("normalization", "level"), "utterance_mean"), ("normalization", "level_floor_atol"), 1e-6),
        _with(acfg, ("input", "kind"), "spectrogram"),
    ]
    for c in bad:
        with pytest.raises(RunError):
            check_train_config(c)


# ---------- 위치 임베딩 ----------
def test_position_embedding_crop():
    g = torch.Generator().manual_seed(0)
    pos = torch.randn(1, 2 + 12 * 101, 768, generator=g)
    got = MA.crop_position_embeddings(pos, 12, 101, 50)
    assert got.shape == (1, 602, 768)
    assert torch.equal(got[:, :2], pos[:, :2])
    want = pos[:, 2:].reshape(1, 12, 101, 768)[:, :, 25:75].reshape(1, 600, 768)
    assert torch.equal(got[:, 2:], want)
    # 원 AST 코드: [1, 1212, 768] -> transpose -> [1, 768, 12, 101] -> 시간 50 - 25 : 50 - 25 + 50
    orig = pos[:, 2:].transpose(1, 2).reshape(1, 768, 12, 101)[:, :, :, 50 - 25:50 - 25 + 50]
    assert torch.equal(got[:, 2:], orig.reshape(1, 768, 600).transpose(1, 2))
    with pytest.raises(ValueError):
        MA.crop_position_embeddings(pos[:, :-1], 12, 101, 50)


# ---------- 사전학습 가중치 (고정 폴더가 있을 때만) ----------
@pytest.fixture(scope="module")
def weights_dir():
    from src.pretrained_hf import WeightsError, verified_dir
    try:
        return verified_dir("ast_audioset")
    except WeightsError as e:
        pytest.skip(f"AST 가중치 폴더가 없거나 고정 값과 다르다: {e}")


def test_pretrained_loads_every_backbone_tensor(acfg, weights_dir):
    from safetensors import safe_open
    m = build_model("A", acfg, 2026, pretrained=True)
    b = build_model("B", acfg, 2026, pretrained=True)
    sa, sb = m.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert m.pretrained and m.weights_info["position_embedding_crop"]["time_start"] == 25

    def key(t):
        return (tuple(t.shape), hash(t.numpy().tobytes()))
    ours = {}
    for k, v in sa.items():
        if k.startswith("backbone."):
            ours.setdefault(key(v), []).append(k)
    f = safe_open(str(weights_dir / "model.safetensors"), "pt")
    base = [k for k in f.keys() if k.startswith("audio_spectrogram_transformer.")]
    assert len(base) == len([k for k in sa if k.startswith("backbone.")]) == 199
    assert sorted(k for k in f.keys() if not k.startswith("audio_spectrogram_transformer.")) == sorted(
        MA.UNEXPECTED_PRETRAINED)
    for k in base:
        t = f.get_tensor(k)
        if k.endswith("position_embeddings"):
            assert torch.equal(sa["backbone.embeddings.position_embeddings"], MA.crop_position_embeddings(t, 12, 101, 50))
        else:
            assert key(t) in ours, k
    rec = MA.weights_record()
    assert rec["sha256"] == "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d"
    pre = json.loads((weights_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    assert IA.check_preprocessor_config(acfg, weights_dir / "preprocessor_config.json") == pre


# ---------- src/train.py와 scripts/verify_checkpoint.py 전체 흐름 (합성 세계, 1층 AST, 사전학습 없음) ----------
@pytest.fixture(scope="module")
def ast_pair(tmp_path_factory, cfg, acfg, fbank):
    """SynthWorld(화자 6명 x clip 6개)에 AST 캐시를 붙이고 1층 AST로 A와 B를 2 epoch씩 학습한 뒤 verify_checkpoint를 돈다."""
    import importlib.util
    import random

    import yaml

    import src.train as T
    from conftest import SynthWorld
    from src.batch_sampler import build_batch_plan
    root = tmp_path_factory.mktemp("ast_pair")
    (root / "world").mkdir()
    w = SynthWorld(root / "world", cfg)
    ast_world_cache(w, acfg, root, fbank)
    c = copy.deepcopy(acfg)
    c["sampler"].update(n_speakers=3, n_emotions=3, fallback=[], stop_min_batch_size=9, plan_epochs=2)
    c["training"].update(epochs=2, seeds=[2026])
    c["scheduler"]["warmup_epochs"] = 1
    c["model"]["ast"]["num_hidden_layers"] = 1
    path = root / "e3_t_tiny.yaml"
    path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    cdict, _ = T.read_config(path)
    plans = root / "plans"
    plans.mkdir()
    plan = build_batch_plan(cdict, w.manifest, w.folds[0], 2026)
    assert plan.steps_per_epoch == 2
    for p, b in plan.files(plans).items():
        p.write_bytes(b)
    sources = T.DataSources(manifest_path=w.manifest_path, folds_dir=w.folds_dir, cache_dir=root / "ast",
                            soft_labels_path=w.soft_labels_path, verify_meta=False)
    runs = root / "runs"
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(T, "git_commit_info", lambda exclude=(): None)
        mp.setenv(T.COMMIT_ENV, "test-commit")
        rc = {m: T.main(["--fold", "0", "--seed", "2026", "--model", m, "--run-group", "g", "--device", "cpu",
                         "--no-pretrained", "--config", str(path), "--plans-dir", str(plans), "--runs-dir", str(runs)],
                        sources=sources) for m in "AB"}
        spec = importlib.util.spec_from_file_location("verify_checkpoint_ast", repo_path("scripts/verify_checkpoint.py"))
        vc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vc)
        dirs = {m: runs / "g" / T.run_name(0, 2026, m) for m in "AB"}
        vrc = vc.main([str(dirs["A"]), "--config", str(path), "--plans-dir", str(plans), "--device", "cpu"],
                      sources=sources)
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])
    return {"T": T, "rc": rc, "dirs": dirs, "verify_rc": vrc, "cfg": cdict}


def test_train_pair_and_verify_checkpoint(ast_pair):
    T, d = ast_pair["T"], ast_pair["dirs"]
    assert ast_pair["rc"] == {"A": T.EXIT_OK, "B": T.EXIT_OK}
    assert T.check_pair(d["A"], d["B"]) == []
    ma, mb = (json.loads((d[m] / T.RUN_META).read_text(encoding="utf-8")) for m in "AB")
    assert ma["model"]["init_sha256"]["backbone_classifier"] == mb["model"]["init_sha256"]["backbone_classifier"]
    assert ma["norm_stats"]["mean"] == -4.2677393 and ma["norm_stats"]["clip_list_sha256"] is None
    assert ma["config"]["channel_mode"] is None
    assert (d["A"] / T.CKPT_DIR / T.BEST).is_file() and (d["B"] / T.CKPT_DIR / T.LAST).is_file()
    sd = torch.load(d["A"] / T.CKPT_DIR / T.BEST, map_location="cpu", weights_only=True)
    pos = [v for k, v in sd["model_state"].items() if k.endswith("position_embeddings")]
    assert [tuple(p.shape) for p in pos] == [(1, 602, 768)]
    assert ast_pair["verify_rc"] == 0


# ---------- preflight (원격 실행 전 점검, E3-T) ----------
def test_preflight_ast_cache(world, acfg, tmp_path, fbank, monkeypatch):
    """preflight는 AST 캐시를 학습과 같은 클래스(AstFbankCache, fixed_norm, CremaAstDataset)로 열어 본다. 가중치는
    HF_WEIGHTS_DIR에서 확인한다."""
    import importlib.util

    import yaml

    import src.train as T
    spec = importlib.util.spec_from_file_location("preflight_ast", repo_path("scripts/preflight.py"))
    PF = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(PF)
    monkeypatch.setattr(T, "git_commit_info", lambda exclude=(): None)
    monkeypatch.setenv(T.COMMIT_ENV, "test-commit")
    ast_world_cache(world, acfg, tmp_path, fbank)
    c = copy.deepcopy(acfg)
    c["data"]["n_folds"] = 2
    c["model"]["pretrained"] = True
    path = tmp_path / "e3_t_pf.yaml"
    path.write_text(yaml.safe_dump(c, allow_unicode=True, sort_keys=False), encoding="utf-8")
    empty = tmp_path / "hf"
    empty.mkdir()
    monkeypatch.setenv("HF_WEIGHTS_DIR", str(empty))
    sources = T.DataSources(manifest_path=world.manifest_path, folds_dir=world.folds_dir, cache_dir=tmp_path / "ast",
                            soft_labels_path=world.soft_labels_path, verify_meta=False)
    out = tmp_path / "pf.json"
    PF.main(["--config", str(path), "--runs-dir", str(tmp_path / "runs"), "--out", str(out)], sources=sources,
            plan_runner=lambda cp, seeds: (0, "PASS\n"))
    items = {x["id"]: x for x in json.loads(out.read_text(encoding="utf-8"))["items"]}
    assert items["cache"]["status"] == "pass", items["cache"]["detail"]
    v = items["cache"]["values"]
    assert v["input_kind"] == "ast_fbank" and v["cache_dir_env"] == "AST_FBANK_CACHE_DIR" and v["partial"] is False
    assert v["cache_data_sha256"] == json.loads((tmp_path / "ast" / "meta.json").read_text(encoding="utf-8"))["data_sha256"]
    assert items["weights"]["status"] == "fail" and str(empty / "ast_audioset") in items["weights"]["detail"]
