"""SpecAugment (docs/design.md 5절, src/augment.py).

확인: 마스크는 실제 구간 [0, n_real) 안에만 들어간다, 폭이 규칙 범위 안이다, 같은 (seed, fold, epoch, step)이면 같은 마스크
(A와 B가 같은 batch에서 같은 마스크, resume 뒤에도 같다), 다른 step이나 seed면 다르다, 전역 난수 상태를 건드리지 않는다.
"""
import copy
import random

import numpy as np
import pytest
import torch

from src.augment import augment_settings, mask_generator, mask_sha256, sample_masks, spec_augment_

N_MELS, N_FRAMES = 128, 451


def batch(n_real, seed=0):
    """정규화 입력처럼 실제 구간은 0이 아닌 값, 뒤는 0인 [B, 1, 128, 451]."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(len(n_real), 1, N_MELS, N_FRAMES)
    for i, k in enumerate(n_real):
        x[i, 0, :, :k] = torch.rand(N_MELS, k, generator=g) + 1.0  # 1 이상이라 0(mask_value)과 구분된다
    return x


def test_config_values(cfg):
    aug = cfg["augment"]
    assert augment_settings(aug)[:4] == (2, 15, 2, 40)
    assert aug["time_max_ratio"] == 0.2 and aug["mask_value"] == 0.0 and aug["name"] == "specaugment"


@pytest.mark.parametrize("key,value", [("name", "mixup"), ("freq_masks", -1), ("time_max_width", 2.5),
                                       ("time_max_ratio", 1.5), ("rng_stream", ""), ("freq_masks", True)])
def test_bad_settings_rejected(cfg, key, value):
    aug = copy.deepcopy(cfg["augment"])
    aug[key] = value
    with pytest.raises(ValueError):
        augment_settings(aug)


def test_masks_stay_inside_real_region(cfg):
    aug = cfg["augment"]
    n_real = [1, 4, 5, 37, 200, 449, 451]
    for step in range(30):
        x = batch(n_real, seed=step)
        before = x.clone()
        masks, _ = spec_augment_(x, torch.tensor(n_real), aug, 2026, 0, 1, step)
        for i, k in enumerate(n_real):
            assert torch.equal(x[i, 0, :, k:], before[i, 0, :, k:])  # 패딩 구간은 그대로
            for j, (start, w) in enumerate(masks[i].tolist()):
                if j < 2:
                    assert 0 <= w <= 15 and 0 <= start <= N_MELS - w
                else:
                    assert 0 <= w <= min(40, int(0.2 * k)) and 0 <= start <= k - w
            changed = x[i, 0] != before[i, 0]
            assert bool((x[i, 0][changed] == 0).all())  # 바뀐 칸은 mask_value


def test_mask_cells_match_masks(cfg):
    aug = cfg["augment"]
    n_real = [300, 120]
    x = batch(n_real, seed=3)
    masks, _ = spec_augment_(x, torch.tensor(n_real), aug, 2027, 2, 4, 9)
    for i, k in enumerate(n_real):
        want = torch.zeros(N_MELS, N_FRAMES, dtype=torch.bool)
        for j, (start, w) in enumerate(masks[i].tolist()):
            if j < 2:
                want[start:start + w, :k] = True
            else:
                want[:, start:start + w] = True
        assert torch.equal(x[i, 0] == 0, want | (torch.arange(N_FRAMES) >= k)[None, :])


def test_short_clip_has_no_time_mask(cfg):
    """floor(0.2 x n_real)가 0이면 (n_real 4 이하) 시간 마스크 폭은 0이다."""
    gen = mask_generator(2026, "specaugment", 0, 1, 0)
    for k in (1, 2, 3, 4):
        m = sample_masks(torch.tensor([k] * 20), N_MELS, cfg["augment"], gen)
        assert (m[:, 2:, 1] == 0).all()


def test_deterministic_and_same_for_a_and_b(cfg):
    """같은 (seed, fold, epoch, step)이면 같은 마스크다. A와 B는 같은 plan으로 같은 batch를 받으므로 같은 마스크를 받는다."""
    aug = cfg["augment"]
    n_real = torch.tensor([451, 300, 17, 88])
    xa, xb = batch(n_real.tolist(), 1), batch(n_real.tolist(), 1)
    ma, sa = spec_augment_(xa, n_real, aug, 2026, 3, 7, 11)
    mb, sb = spec_augment_(xb, n_real, aug, 2026, 3, 7, 11)
    assert torch.equal(ma, mb) and sa == sb == mask_sha256(ma) and torch.equal(xa, xb)
    for other in ((2027, 3, 7, 11), (2026, 4, 7, 11), (2026, 3, 8, 11), (2026, 3, 7, 12)):
        mo, so = spec_augment_(batch(n_real.tolist(), 1), n_real, aug, *other)
        assert so != sa, other


def test_global_rng_untouched(cfg):
    st = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    spec_augment_(batch([451, 200], 0), torch.tensor([451, 200]), cfg["augment"], 2026, 0, 1, 0)
    ns = np.random.get_state()
    assert random.getstate() == st[0]
    assert np.array_equal(ns[1], st[1][1]) and ns[2] == st[1][2]
    assert torch.equal(torch.get_rng_state(), st[2])


def test_mask_does_not_depend_on_global_seed(cfg):
    out = []
    for s in (0, 1):
        torch.manual_seed(s)
        out.append(spec_augment_(batch([451], 0), torch.tensor([451]), cfg["augment"], 2026, 0, 1, 0)[1])
    assert out[0] == out[1]


def test_rejects_non_cpu_or_bad_shape(cfg):
    with pytest.raises(ValueError):
        spec_augment_(torch.zeros(2, 3, N_MELS, N_FRAMES), torch.tensor([10, 10]), cfg["augment"], 2026, 0, 1, 0)
    with pytest.raises(ValueError):
        sample_masks(torch.tensor([0]), N_MELS, cfg["augment"], mask_generator(1, "s", 0, 1, 0))
