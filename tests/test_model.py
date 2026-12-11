"""C. 모델 A와 B, 입력 조건 P1과 P2, 마스킹 풀링 (docs/design.md 3절).

모든 테스트는 pretrained=False이며 내려받기는 conftest에서 막는다.
"""
import copy
import inspect
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import torchvision

import src.models as models
from src.config import REPO, load_config
from src.dataset import make_input
from src.models import ModelA, ModelB, build_model, identity_adapter, masked_mean, pooled_lengths

SHAPE = (1, 128, 451)
T_OUT = 15  # 451 프레임의 layer4 시간 칸


@pytest.fixture(scope="module")
def cfg_p2():
    return load_config(REPO / "configs" / "v2_p2.yaml")


def mk(cfg, kind, seed=0):
    return build_model(kind, cfg, seed, pretrained=False)


def with_mode(cfg, mode):
    c = copy.deepcopy(cfg)
    c["input"]["channel_mode"] = mode
    return c


def test_p1_p2_configs_differ_only_in_channel_mode(cfg, cfg_p2):
    """두 설정 파일은 input.channel_mode만 다르다 (design.md 3절. A와 B, P1과 P2의 나머지 값이 같다)."""
    assert cfg["input"]["channel_mode"] == "replicate" and cfg_p2["input"]["channel_mode"] == "adapter"
    assert with_mode(cfg_p2, "replicate") == cfg


def test_make_input_one_channel_right_padded():
    raw = np.random.default_rng(0).normal(-30, 14, size=(128, 300)).astype(np.float32)
    x = make_input(raw, -30.0, 14.0, 451, 0.0)
    assert x.shape == SHAPE and x.dtype == torch.float32
    assert (x[:, :, 300:] == 0).all()
    assert torch.allclose(x[0, :, :300], torch.from_numpy((raw - -30.0) / 14.0), atol=1e-6)


def test_replicate_gives_identical_channels(cfg):
    m = mk(cfg, "A")
    x = torch.randn(2, *SHAPE, generator=torch.Generator().manual_seed(0))
    rgb = m.to_rgb(x)
    assert m.adapter is None and rgb.shape == (2, 3, 128, 451)
    assert torch.equal(rgb[:, 0], rgb[:, 1]) and torch.equal(rgb[:, 1], rgb[:, 2]) and torch.equal(rgb[:, 0], x[:, 0])
    with pytest.raises(ValueError):
        m.to_rgb(torch.zeros(2, 3, 128, 451))


def test_adapter_initial_output_equals_replication(cfg, cfg_p2):
    """P2 어댑터의 초기 출력은 단순 복제와 같고, 그래서 처음 forward가 P1과 같다 (design.md 3절).

    가중치는 정확히 항등이지만 CPU 합성곱 구현의 부동소수점 순서 때문에 출력은 1e-6 안에서만 같다."""
    conv = identity_adapter()
    assert conv.in_channels == 1 and conv.out_channels == 3 and conv.kernel_size == (3, 3) and conv.padding == (1, 1)
    assert conv.bias is not None and torch.count_nonzero(conv.bias) == 0
    assert torch.count_nonzero(conv.weight) == 3 and torch.equal(conv.weight[:, 0, 1, 1], torch.ones(3))
    x = torch.randn(2, *SHAPE, generator=torch.Generator().manual_seed(1))
    p1, p2 = mk(cfg, "B", seed=5).eval(), mk(cfg_p2, "B", seed=5).eval()
    with torch.no_grad():
        torch.testing.assert_close(p2.to_rgb(x), p1.to_rgb(x), rtol=0, atol=1e-6)
        n = torch.tensor([451, 100])
        h1, h2 = p1.forward_features(x, n), p2.forward_features(x, n)
    torch.testing.assert_close(h1, h2, rtol=1e-4, atol=1e-5)


def test_p1_p2_same_backbone_and_heads_init(cfg, cfg_p2):
    """어댑터는 분류 헤드 뒤에 만들므로 P1과 P2의 백본, 분류 헤드, projection head 초기값이 같다."""
    for kind in ("A", "B"):
        s1, s2 = mk(cfg, kind, seed=3).state_dict(), mk(cfg_p2, kind, seed=3).state_dict()
        assert set(s2) - set(s1) == {"adapter.weight", "adapter.bias"}
        for k in s1:
            assert torch.equal(s1[k], s2[k]), (kind, k)


def test_shapes_and_unit_norm(cfg):
    x = torch.randn(2, *SHAPE, generator=torch.Generator().manual_seed(1))
    n = torch.tensor([451, 30])
    a, b = mk(cfg, "A").eval(), mk(cfg, "B").eval()
    with torch.no_grad():
        h = b.forward_features(x, n)
        logits, z = b.classify(h), b.project(h)
        assert h.shape == (2, 512) and logits.shape == (2, 6) and z.shape == (2, 128)
        assert torch.allclose(z.norm(dim=1), torch.ones(2), atol=1e-5)
        assert torch.equal(b(x, n), logits)
        assert a(x, n).shape == (2, 6) and a.forward_features(x, n).shape == (2, 512)
        assert b.feature_map(x).shape == (2, 512, 4, T_OUT)
    assert not hasattr(a, "project") and not hasattr(a, "projector")
    assert isinstance(a.backbone.fc, torch.nn.Identity)
    assert a.backbone.conv1.in_channels == 3 and a.backbone.conv1.weight.shape == (64, 3, 7, 7)


@pytest.mark.parametrize("n_real,want", [(1, 1), (31, 1), (32, 1), (33, 2), (300, 10), (449, 15), (450, 15), (451, 15)])
def test_pooled_lengths(n_real, want):
    assert int(pooled_lengths(torch.tensor([n_real]), 32, T_OUT)[0]) == want
    assert want == max(1, math.ceil(n_real / 32))


def test_pooled_lengths_rejects_too_long():
    with pytest.raises(ValueError):
        pooled_lengths(torch.tensor([481]), 32, T_OUT)


def test_masked_mean_hand_computed():
    g = torch.Generator().manual_seed(2)
    fmap = torch.randn(3, 5, 4, T_OUT, generator=g)
    n = torch.tensor([451, 33, 1])
    got = masked_mean(fmap, n, 32)
    for i, L in enumerate((15, 2, 1)):
        assert torch.allclose(got[i], fmap[i, :, :, :L].mean(dim=(1, 2)), atol=1e-6)
    assert torch.allclose(got[0], fmap[0].mean(dim=(1, 2)), atol=1e-6)  # 전체 길이면 전역 평균
    with pytest.raises(ValueError):
        masked_mean(fmap, torch.tensor([10, 20]), 32)


def test_padding_beyond_pooled_window_does_not_change_features(cfg):
    """풀링 칸 L 밖(뒤쪽)의 입력 값은 h에 들어가지 않는다 (패딩이 풀링에 섞이지 않는다).

    ResNet의 수용 영역 때문에 L칸 안쪽 출력도 조금 뒤 입력에 의존할 수 있어, 풀링 창의 수용 영역보다 충분히 뒤쪽만 바꾼다.
    """
    m = mk(cfg, "A", seed=0).eval()
    x = torch.zeros(1, *SHAPE)
    x[..., :64] = torch.randn(1, 1, 128, 64, generator=torch.Generator().manual_seed(4))
    y = x.clone()
    y[..., 300:] = 5.0  # n_real 64면 L = 2칸 (입력 0~63 근처), 수용 영역 밖
    n = torch.tensor([64])
    with torch.no_grad():
        assert torch.equal(m.forward_features(x, n), m.forward_features(y, n))
        assert not torch.equal(m.forward_features(x, torch.tensor([451])), m.forward_features(y, torch.tensor([451])))


def test_ab_same_init_and_rng_untouched(cfg):
    before = torch.get_rng_state()
    a, b = mk(cfg, "A", seed=7), mk(cfg, "B", seed=7)
    assert torch.equal(torch.get_rng_state(), before)  # 모델 생성이 전역 난수 상태를 바꾸지 않는다
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {k for k in sb if k.startswith("projector.")} and set(sa) <= set(sb)
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    a2 = mk(cfg, "A", seed=8)
    assert not torch.equal(a.classifier.weight, a2.classifier.weight)
    b2, b3 = mk(cfg, "B", seed=7), mk(cfg, "B", seed=8)
    for k in sb:
        if k.startswith("projector."):
            assert torch.equal(sb[k], b2.state_dict()[k])
            assert not torch.equal(sb[k], b3.state_dict()[k])


def test_projection_head_uses_own_stream(cfg):
    torch.manual_seed(123)
    mk(cfg, "A", seed=3)
    r_a = torch.rand(5)
    torch.manual_seed(123)
    b = mk(cfg, "B", seed=3)
    r_b = torch.rand(5)
    assert torch.equal(r_a, r_b)
    # projection head 값은 전용 Generator(derive_seed)에서만 온다
    g = torch.Generator().manual_seed(models.derive_seed(3, cfg["model"]["projection_init_stream"]))
    w = torch.empty(256, 512)
    torch.nn.init.kaiming_uniform_(w, a=math.sqrt(5), generator=g)
    assert torch.equal(b.projector[0].weight, w)
    bound = 1 / math.sqrt(512)
    assert float(b.projector[0].bias.detach().abs().max()) <= bound
    assert float(b.projector[2].bias.detach().abs().max()) <= 1 / math.sqrt(256)


def test_no_speaker_argument():
    for cls in (ModelA, ModelB):
        for name in ("__init__", "forward", "forward_features", "classify", "project"):
            fn = getattr(cls, name, None)
            if fn is None:
                assert cls is ModelA and name == "project"
                continue
            params = list(inspect.signature(fn).parameters)
            assert not any(s in p.lower() for p in params for s in ("speaker", "spk", "sid")), (cls, name, params)
    params = list(inspect.signature(build_model).parameters)
    assert not any("speaker" in p or "sid" in p for p in params)


def test_initial_ce_near_ln6(cfg):
    """무작위 초기화, train 모드, 작은 batch에서 초기 CE가 ln 6 근처다."""
    x = torch.randn(12, *SHAPE, generator=torch.Generator().manual_seed(0))
    n = torch.full((12,), 451)
    y = torch.arange(12) % 6
    for kind in ("A", "B"):
        m = mk(cfg, kind, seed=0).train()
        with torch.no_grad():
            logits = m(x, n)
        ce = float(F.cross_entropy(logits, y))
        assert math.isfinite(ce) and abs(ce - math.log(6)) < 0.25, (kind, ce)
        assert float(logits.std()) < 1.0


def test_no_download_when_not_pretrained(cfg, monkeypatch):
    calls = []
    real = torchvision.models.resnet18

    def spy(*, weights=None, **kw):
        calls.append(weights)
        return real(weights=None, **kw)  # 실제 가중치는 읽지 않는다

    monkeypatch.setattr(models, "resnet18", spy)
    got = []
    monkeypatch.setattr(torchvision.models._api.WeightsEnum, "get_state_dict",
                        lambda *a, **k: got.append(1) or (_ for _ in ()).throw(RuntimeError("내려받기 시도")))
    for kind in ("A", "B"):
        m = build_model(kind, cfg, 0, pretrained=False)
        assert m.pretrained is False
    assert calls == [None, None] and got == []
    # 설정의 pretrained(true)는 IMAGENET1K_V1로 옮겨진다 (spy가 받기만 하고 읽지 않는다)
    assert cfg["model"]["pretrained"] is True
    build_model("A", cfg, 0)
    assert calls[-1] == torchvision.models.ResNet18_Weights.IMAGENET1K_V1 and got == []


@pytest.mark.parametrize("change", [("model", "backbone", "resnet50"), ("model", "pooling", "mean"),
                                    ("input", "channel_mode", "learned")])
def test_unsupported_model_settings(cfg, change):
    c = copy.deepcopy(cfg)
    c[change[0]][change[1]] = change[2]
    with pytest.raises(ValueError):
        build_model("A", c, 0, pretrained=False)


def test_bad_model_type(cfg):
    with pytest.raises(ValueError):
        build_model("C", cfg, 0, pretrained=False)
