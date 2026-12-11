"""E. 손실 (design.md 4절, 7절): SAC(v1과 같은 함수)의 mask 정의, 분모에서 빠지는 쌍, 유효 anchor, 입력 검사, gradient,
soft target CE, SAC 진단.

모델은 모두 pretrained=False이며 내려받기는 conftest에서 막는다. CUDA 테스트는 CUDA가 없으면 skip한다 (학습 인스턴스에서 돈다).
"""
import inspect
import math

import pytest
import torch
import torch.nn.functional as F

from src.losses import (sac_diagnostics, sac_masks, sac_pair_counts, sac_per_anchor, soft_cross_entropy,
                        speaker_aware_contrastive_loss, summarize_diagnostics)
from src.models import build_model

SHAPE = (1, 128, 451)


def grid(n_spk, n_emo, device="cpu"):
    """화자 n_spk명 x 감정 n_emo개 직사각형 batch의 (labels, speaker_ids)."""
    s = torch.arange(n_spk, device=device).repeat_interleave(n_emo)
    y = torch.arange(n_emo, device=device).repeat(n_spk)
    return y, s + 1000


def rand_batch(seed, b=20, n_lab=3, n_spk=4, d=16):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(b, d, generator=g), torch.randint(0, n_lab, (b,), generator=g),
            torch.randint(0, n_spk, (b,), generator=g))


def ref_per_anchor(z, y, s, tau, denom="pn"):
    """float64 반복문 기준값 {anchor: 손실}. denom: 'pn'(P와 N만, 정의), 'all'(자기 자신 말고 전부), 'self'(P, N, 자기 자신)."""
    z = F.normalize(z.double(), dim=1)
    q = z @ z.T / tau
    y, s = y.tolist(), s.tolist()
    out = {}
    for i in range(len(y)):
        P = [j for j in range(len(y)) if j != i and y[j] == y[i] and s[j] != s[i]]
        N = [j for j in range(len(y)) if j != i and y[j] != y[i] and s[j] == s[i]]
        if not P or not N:
            continue
        cand = {"pn": P + N, "all": [j for j in range(len(y)) if j != i], "self": P + N + [i]}[denom]
        lse = torch.logsumexp(q[i, cand], 0)
        out[i] = float(-(q[i, P] - lse).mean())
    return out


# ---------- mask ----------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_masks_match_definition(seed):
    _, y, s = rand_batch(seed)
    pos, neg = sac_masks(y, s)
    b = len(y)
    for i in range(b):
        for j in range(b):
            same_y, same_s = bool(y[i] == y[j]), bool(s[i] == s[j])
            assert bool(pos[i, j]) == (i != j and same_y and not same_s)
            assert bool(neg[i, j]) == (i != j and not same_y and same_s)
    assert not pos.diagonal().any() and not neg.diagonal().any()
    assert not (pos & neg).any()
    # 둘 다 같거나 둘 다 다른 쌍은 어느 mask에도 없다
    ignored = (y[:, None].eq(y[None, :]) == s[:, None].eq(s[None, :]))
    assert not ((pos | neg) & ignored).any()
    p, n = sac_pair_counts(y, s)
    assert torch.equal(p, pos.sum(1)) and torch.equal(n, neg.sum(1))


def test_masks_batched_same_as_single():
    """앞쪽 차원으로 묶어 계산해도 batch마다 따로 계산한 것과 같다 (sampler 검사가 쓴다)."""
    ys, ss = zip(*[rand_batch(k, b=12)[1:] for k in range(5)])
    P, N = sac_masks(torch.stack(ys), torch.stack(ss))
    for k in range(5):
        p, n = sac_masks(ys[k], ss[k])
        assert torch.equal(P[k], p) and torch.equal(N[k], n)


def test_grid_6x4_counts():
    y, s = grid(6, 4)
    p, n = sac_pair_counts(y, s)
    assert (p == 5).all() and (n == 3).all()
    z = torch.randn(24, 128, generator=torch.Generator().manual_seed(0))
    loss, st = speaker_aware_contrastive_loss(z, y, s, 0.1)
    assert torch.isfinite(loss)
    assert float(st["valid_anchor_fraction"]) == 1.0
    assert float(st["mean_positive_count"]) == 5.0 and float(st["mean_negative_count"]) == 3.0
    assert int(st["n_anchors"]) == int(st["n_valid_anchors"]) == 24
    assert int(st["n_positive_pairs"]) == 24 * 5 and int(st["n_negative_pairs"]) == 24 * 3


# ---------- 분모 ----------
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("tau", [0.05, 0.1, 0.5])
def test_matches_float64_reference(seed, tau):
    z, y, s = rand_batch(seed)
    ref = ref_per_anchor(z, y, s, tau)
    assert ref, "유효 anchor가 있는 batch여야 한다"
    loss, st = speaker_aware_contrastive_loss(z, y, s, tau)
    assert loss.dtype == torch.float32
    assert float(loss) == pytest.approx(sum(ref.values()) / len(ref), rel=1e-5)
    per, valid, _, _ = sac_per_anchor(z, y, s, tau)
    assert valid.nonzero().flatten().tolist() == sorted(ref)
    assert per.tolist() == pytest.approx([ref[i] for i in sorted(ref)], rel=1e-5)
    assert int(st["n_valid_anchors"]) == len(ref)
    # 무시할 쌍이나 자기 자신을 분모에 넣은 값과는 다르다 (테스트가 분모의 차이를 구분할 수 있다)
    for other in ("all", "self"):
        alt = ref_per_anchor(z, y, s, tau, denom=other)
        assert abs(sum(alt.values()) / len(alt) - float(loss)) > 1e-3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_ignored_pairs_do_not_change_anchor_value(seed):
    """anchor i에서 무시하는 쌍(감정과 화자가 둘 다 같거나 둘 다 다름)의 임베딩만 바꾸면 i의 값이 그대로다."""
    z, y, s = rand_batch(seed)
    per, valid, _, _ = sac_per_anchor(z, y, s, 0.1)
    vidx = valid.nonzero().flatten().tolist()
    g = torch.Generator().manual_seed(100 + seed)
    checked = 0
    for pos_i, i in enumerate(vidx):
        ignored = [k for k in range(len(y)) if k != i and bool(y[k] == y[i]) == bool(s[k] == s[i])]
        same_same = [k for k in ignored if bool(y[k] == y[i])]
        diff_diff = [k for k in ignored if bool(y[k] != y[i])]
        if not same_same or not diff_diff:
            continue
        z2 = z.clone()
        z2[ignored] = torch.randn(len(ignored), z.shape[1], generator=g) * 3
        per2, valid2, _, _ = sac_per_anchor(z2, y, s, 0.1)
        assert torch.equal(valid2, valid)
        assert float(per2[pos_i]) == pytest.approx(float(per[pos_i]), abs=1e-5)
        # positive 하나를 바꾸면 값이 바뀐다
        pk = next(k for k in range(len(y)) if k != i and bool(y[k] == y[i]) and bool(s[k] != s[i]))
        z3 = z.clone()
        z3[pk] = -z3[i]
        per3, _, _, _ = sac_per_anchor(z3, y, s, 0.1)
        assert abs(float(per3[pos_i]) - float(per[pos_i])) > 1e-3
        checked += 1
    assert checked >= 2


def test_identical_embeddings_give_log_candidate_count():
    """임베딩이 모두 같으면 anchor마다 -log(1 / |P와 N|)이다. 6 x 4에서는 log 8."""
    y, s = grid(6, 4)
    loss, _ = speaker_aware_contrastive_loss(torch.ones(24, 8), y, s, 0.1)
    assert float(loss) == pytest.approx(math.log(8), rel=1e-6)


# ---------- 유효 anchor ----------
@pytest.mark.parametrize("y,s", [
    ([0, 0, 0, 0], [1, 2, 3, 4]),        # positive만 있다
    ([0, 1, 2, 3], [1, 1, 1, 1]),        # negative만 있다
    ([0, 0, 1, 1], [1, 1, 2, 2]),        # 같은 감정은 같은 화자뿐
    ([0, 1, 2, 3], [1, 2, 3, 4]),        # 둘 다 없다
    ([3], [7]),
    ([], []),
])
def test_no_valid_anchor_raises(y, s):
    z = torch.randn(len(y), 8)
    with pytest.raises(RuntimeError, match="유효한 SAC anchor"):
        speaker_aware_contrastive_loss(z, torch.tensor(y, dtype=torch.long), torch.tensor(s, dtype=torch.long), 0.1)


def test_partial_valid_anchors_only_in_mean():
    # anchor 0~3은 유효하고 4는 positive가 없다. 4는 다른 anchor와 둘 다 다른 쌍이라 어디에도 들어가지 않는다
    y = torch.tensor([0, 0, 1, 1, 2])
    s = torch.tensor([10, 11, 10, 11, 12])
    z = torch.randn(5, 8, generator=torch.Generator().manual_seed(0))
    ref = ref_per_anchor(z, y, s, 0.1)
    assert sorted(ref) == [0, 1, 2, 3]
    loss, st = speaker_aware_contrastive_loss(z, y, s, 0.1)
    assert float(loss) == pytest.approx(sum(ref.values()) / 4, rel=1e-6)
    assert float(st["valid_anchor_fraction"]) == pytest.approx(0.8)
    assert int(st["n_valid_anchors"]) == 4 and int(st["n_anchors"]) == 5
    assert float(st["mean_positive_count"]) == 1.0 and float(st["mean_negative_count"]) == 1.0
    z2 = z.clone()
    z2[4] = torch.randn(8) * 10
    assert float(speaker_aware_contrastive_loss(z2, y, s, 0.1)[0]) == pytest.approx(float(loss), abs=1e-6)


# ---------- 입력 검사와 수치 ----------
def test_bad_inputs_raise_value_error():
    y, s = grid(2, 2)
    z = torch.randn(4, 8)
    bad = [
        (torch.randn(4), y, s, 0.1),                      # 임베딩이 1차원
        (torch.randn(4, 8, 2), y, s, 0.1),                # 임베딩이 3차원
        (torch.ones(4, 8, dtype=torch.long), y, s, 0.1),  # 임베딩이 정수
        (torch.randn(5, 8), y, s, 0.1),                   # batch 크기 불일치
        (z, y[:3], s, 0.1),
        (z, y, s[:3], 0.1),
        (z, y[None], s[None], 0.1),                       # labels가 2차원
        (z, y.float(), s, 0.1),                           # labels가 실수
        (z, y, s.float(), 0.1),
        (z, y.tolist(), s, 0.1),                          # tensor가 아니다
        (z, y, s, 0.0),                                   # temperature 0 이하
        (z, y, s, -0.1),
        (z, y, s, float("nan")),
        (z, y, s, float("inf")),
        (z, y, s, True),
    ]
    for args in bad:
        with pytest.raises(ValueError):
            speaker_aware_contrastive_loss(*args)
    with pytest.raises(ValueError):
        sac_masks(y, s[:3])


def test_temperature_has_no_default():
    """lambda와 temperature는 설정에서 읽는 쪽이 넘긴다. 코드에 기본값을 두지 않는다."""
    for fn in (speaker_aware_contrastive_loss, sac_per_anchor):
        assert inspect.signature(fn).parameters["temperature"].default is inspect.Parameter.empty


@pytest.mark.parametrize("case", ["identical", "tiny_tau", "huge_norm", "zero_rows", "near_duplicates"])
def test_degenerate_inputs_stay_finite(case):
    y, s = grid(6, 4)
    g = torch.Generator().manual_seed(0)
    tau = 0.1
    z = torch.randn(24, 128, generator=g)
    if case == "identical":
        z = torch.ones(24, 128)
    elif case == "tiny_tau":
        tau = 1e-4
    elif case == "huge_norm":
        z = z * 1e6
    elif case == "zero_rows":
        z[:5] = 0
    elif case == "near_duplicates":
        z = torch.ones(24, 128) + 1e-7 * z
    z.requires_grad_(True)
    loss, st = speaker_aware_contrastive_loss(z, y, s, tau)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
    assert all(not v.requires_grad and torch.isfinite(v.float()).all() for v in st.values())


# ---------- gradient ----------
def test_gradient_reaches_backbone_and_projection(cfg):
    """ModelB(pretrained=False)에서 SAC만으로 backbone과 projection head에 0이 아닌 gradient가 흐른다."""
    m = build_model("B", cfg, 0, pretrained=False).train()
    x = torch.randn(8, *SHAPE, generator=torch.Generator().manual_seed(0))
    y, s = grid(2, 4)
    z = m.project(m.forward_features(x, torch.full((8,), 451)))
    loss, st = speaker_aware_contrastive_loss(z, y, s, cfg["loss"]["temperature"])
    assert torch.isfinite(loss) and float(st["valid_anchor_fraction"]) == 1.0
    (cfg["loss"]["lambda_sac"] * loss).backward()
    named = dict(m.named_parameters())
    for name in ("backbone.conv1.weight", "backbone.layer1.0.conv1.weight", "backbone.layer4.1.conv2.weight",
                 "projector.0.weight", "projector.0.bias", "projector.2.weight"):
        g = named[name].grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0, name
    assert m.classifier.weight.grad is None  # SAC는 분류 헤드를 지나지 않는다
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


# ---------- 반정밀도 임베딩 (SAC 함수는 v1 그대로, float32로 계산한다) ----------
def test_half_embeddings_close_to_float32():
    y, s = grid(6, 4)
    z32 = F.normalize(torch.randn(24, 128, generator=torch.Generator().manual_seed(0)), dim=1)
    loss32, _ = speaker_aware_contrastive_loss(z32, y, s, 0.1)
    z16 = z32.half().requires_grad_(True)
    loss16, _ = speaker_aware_contrastive_loss(z16, y, s, 0.1)
    loss16.backward()
    assert loss16.dtype == torch.float32 and torch.isfinite(loss16)
    assert float(loss16.detach()) == pytest.approx(float(loss32), abs=5e-3)
    assert z16.grad.dtype == torch.float16 and torch.isfinite(z16.grad).all()
    zb = z32.bfloat16()
    lossb, _ = speaker_aware_contrastive_loss(zb, y, s, 0.1)
    assert lossb.dtype == torch.float32 and float(lossb) == pytest.approx(float(loss32), abs=3e-2)


# ---------- soft target CE (design.md 4절) ----------
def test_soft_cross_entropy_matches_definition():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(5, 6, generator=g, dtype=torch.float64)
    q = torch.softmax(torch.randn(5, 6, generator=g, dtype=torch.float64), dim=1)
    ref = -sum(float((q[i] * torch.log_softmax(logits[i], 0)).sum()) for i in range(5)) / 5
    assert float(soft_cross_entropy(logits, q)) == pytest.approx(ref, abs=1e-12)


def test_soft_cross_entropy_one_hot_equals_hard_ce():
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(7, 6, generator=g)
    y = torch.randint(0, 6, (7,), generator=g)
    assert torch.allclose(soft_cross_entropy(logits, F.one_hot(y, 6).float()), F.cross_entropy(logits, y), atol=1e-6)


def test_soft_cross_entropy_gradient_and_shape_checks():
    logits = torch.zeros(3, 6, requires_grad=True)
    q = torch.tensor([[0.7, 0.1, 0.1, 0.1, 0, 0]] * 3)
    loss = soft_cross_entropy(logits, q)
    loss.backward()
    # d/dlogits = (softmax - q) / B
    assert torch.allclose(logits.grad, (torch.full((3, 6), 1 / 6) - q) / 3, atol=1e-7)
    assert float(loss.detach()) == pytest.approx(math.log(6), abs=1e-6)  # 균등 예측이면 ln 6
    with pytest.raises(ValueError):
        soft_cross_entropy(torch.zeros(3, 6), torch.zeros(3, 5))
    with pytest.raises(ValueError):
        soft_cross_entropy(torch.zeros(6), torch.zeros(6))


# ---------- SAC 진단 (design.md 7절) ----------
def test_sac_diagnostics_match_loss_and_reference():
    y, s = grid(6, 4)
    z = torch.randn(24, 16, generator=torch.Generator().manual_seed(3))
    tau, margin = 0.1, 0.01
    d = sac_diagnostics(z, y, s, tau, margin)
    loss, st = speaker_aware_contrastive_loss(z, y, s, tau)
    assert set(d) == {"sac_sum", "n_valid_anchors", "n_saturated", "pos_cos_sum", "n_pos_pairs", "neg_cos_sum",
                      "n_neg_pairs"}
    assert d["n_valid_anchors"] == 24 and d["n_pos_pairs"] == 24 * 5 and d["n_neg_pairs"] == 24 * 3
    assert d["sac_sum"] / d["n_valid_anchors"] == pytest.approx(float(loss), abs=1e-5)
    zn = F.normalize(z.double(), dim=1)
    cos = zn @ zn.T
    pos, neg = sac_masks(y, s)
    assert d["pos_cos_sum"] == pytest.approx(float(cos[pos].sum()), abs=1e-6)
    assert d["neg_cos_sum"] == pytest.approx(float(cos[neg].sum()), abs=1e-6)
    per, valid, pc, _ = sac_per_anchor(z, y, s, tau)
    want = int((per.double() < torch.log(pc.double()) + margin)[valid].sum())
    assert d["n_saturated"] == want
    summ = summarize_diagnostics([d, d])
    assert summ["sac_mean"] == pytest.approx(float(loss), abs=1e-5)
    assert summ["saturated_fraction"] == want / 24
    assert summarize_diagnostics([]) == {"sac_mean": None, "saturated_fraction": None, "pos_cos_mean": None,
                                         "neg_cos_mean": None}


def test_sac_diagnostics_saturation_when_collapsed():
    """감정마다 한 점으로 모이면 anchor 손실은 ln|P(i)|에 가깝고 모두 포화로 센다."""
    y, s = grid(6, 4)
    base = F.normalize(torch.eye(16)[:4] * 10, dim=1)
    z = base[y]
    d = sac_diagnostics(z, y, s, 0.1, 0.01)
    assert d["n_saturated"] == d["n_valid_anchors"] == 24
    assert d["pos_cos_sum"] / d["n_pos_pairs"] == pytest.approx(1.0) and d["neg_cos_sum"] / d["n_neg_pairs"] == 0.0


def test_sac_diagnostics_has_no_gradient():
    y, s = grid(2, 4)
    z = torch.randn(8, 16, requires_grad=True)
    d = sac_diagnostics(z, y, s, 0.1, 0.01)
    assert all(isinstance(v, (int, float)) for v in d.values()) and z.grad is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA가 없다. 학습 인스턴스에서 돈다")
def test_cuda_fp32_step_soft_ce_and_sac(cfg):
    """CUDA FP32로 B 한 step (soft CE + λ SAC). loss와 gradient, 갱신한 파라미터가 유한하다 (design.md 5절 FP32)."""
    dev = torch.device("cuda")
    m = build_model("B", cfg, 0, pretrained=False).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    x = torch.randn(8, *SHAPE, device=dev)
    n = torch.tensor([451, 300, 200, 100, 451, 50, 20, 5], device=dev)
    y, s = grid(2, 4, device=dev)
    q = F.one_hot(y, 6).float() * 0.7 + 0.05
    tau, lam = cfg["loss"]["temperature"], cfg["loss"]["lambda_sac"]
    h = m.forward_features(x, n)
    logits, z = m.classify(h), m.project(h)
    assert logits.dtype == torch.float32 and z.dtype == torch.float32
    ce = soft_cross_entropy(logits, q)
    sac, _ = speaker_aware_contrastive_loss(z, y, s, tau)
    total = ce + lam * sac
    assert all(torch.isfinite(v) for v in (ce, sac, total))
    total.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())
