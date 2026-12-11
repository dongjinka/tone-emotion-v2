"""SpecAugment (학습 batch에만, docs/design.md 5절).

정규화하고 오른쪽을 0으로 채운 1채널 입력 x [B, 1, n_mels, n_frames]의 실제 구간(시간 [0, n_real))에만 마스크를 넣는다.
  주파수 마스크 augment.freq_masks개: 폭 w는 0~freq_max_width에서 균등한 정수, 시작은 0~n_mels - w에서 균등.
    그 bin 범위의 실제 프레임 [0, n_real)을 mask_value로 바꾼다.
  시간 마스크 augment.time_masks개: 폭 w는 0~min(time_max_width, floor(time_max_ratio x n_real))에서 균등한 정수,
    시작은 0~n_real - w에서 균등 (마스크가 실제 구간 안에 있다). 모든 bin의 그 프레임을 mask_value로 바꾼다.
  폭 0이면 바뀌는 칸이 없다. 마스크끼리 겹칠 수 있다.
난수: 학습 seed, fold, epoch, step에서 만든 seed(src.models.derive_seed,
  "{augment.rng_stream}/fold_{fold}/epoch_{epoch}/step_{step}")로 초기화한 전용 CPU torch.Generator만 쓴다.
  clip마다 주파수 마스크(폭, 시작)를 차례로, 이어서 시간 마스크(폭, 시작)를 차례로 뽑는다. 전역 난수 상태를 건드리지 않고,
  A와 B는 같은 batch(같은 plan)에서 같은 마스크를 받으며, 끊었다 이어 가도 같은 마스크가 나온다.
"""
import hashlib
from fractions import Fraction

import torch

from src.models import derive_seed


def augment_settings(aug):
    """augment 절의 값 검사. 어기면 ValueError. (주파수 마스크 수, 최대 폭, 시간 마스크 수, 최대 폭, 비율(Fraction), 값)."""
    def nonneg_int(v):
        return isinstance(v, int) and not isinstance(v, bool) and v >= 0
    ok = (aug.get("name") == "specaugment" and all(nonneg_int(aug.get(k)) for k in
                                                     ("freq_masks", "freq_max_width", "time_masks", "time_max_width"))
          and isinstance(aug.get("time_max_ratio"), (int, float)) and not isinstance(aug.get("time_max_ratio"), bool)
          and 0 <= aug["time_max_ratio"] <= 1
          and isinstance(aug.get("mask_value"), (int, float)) and not isinstance(aug.get("mask_value"), bool)
          and isinstance(aug.get("rng_stream"), str) and bool(aug["rng_stream"]))
    if not ok:
        raise ValueError(f"augment 설정이 규칙에 맞지 않는다: {aug}")
    return (aug["freq_masks"], aug["freq_max_width"], aug["time_masks"], aug["time_max_width"],
            Fraction(str(aug["time_max_ratio"])), float(aug["mask_value"]))


def mask_generator(seed, stream, fold, epoch, step):
    """(seed, fold, epoch, step)의 전용 CPU Generator."""
    return torch.Generator(device="cpu").manual_seed(derive_seed(seed, f"{stream}/fold_{fold}/epoch_{epoch}/step_{step}"))


def _randint(lo, hi, gen):
    """lo 이상 hi 이하의 균등 정수."""
    return int(torch.randint(lo, hi + 1, (1,), generator=gen))


def sample_masks(n_real, n_mels, aug, gen):
    """마스크 [B, freq_masks + time_masks, 2] int64 (시작, 폭). 주파수 마스크가 앞이다."""
    nf, fmax, nt, tmax, ratio, _ = augment_settings(aug)
    n_real = [int(k) for k in torch.as_tensor(n_real).reshape(-1).tolist()]
    out = torch.zeros(len(n_real), nf + nt, 2, dtype=torch.int64)
    if fmax > n_mels:
        raise ValueError(f"freq_max_width {fmax}가 n_mels {n_mels}보다 크다")
    for i, k in enumerate(n_real):
        if k < 1:
            raise ValueError(f"n_real은 1 이상이다: {k}")
        for j in range(nf):
            w = _randint(0, fmax, gen)
            out[i, j] = torch.tensor([_randint(0, n_mels - w, gen), w])
        cap = min(tmax, int(ratio * k))  # floor(ratio x n_real), 유리수로 정확히
        for j in range(nt):
            w = _randint(0, cap, gen)
            out[i, nf + j] = torch.tensor([_randint(0, k - w, gen), w])
    return out


def apply_masks_(x, n_real, masks, n_freq_masks, value):
    """x [B, 1, n_mels, n_frames]에 마스크를 넣는다 (제자리). 실제 구간 [0, n_real) 밖은 건드리지 않는다."""
    if x.dim() != 4 or x.shape[1] != 1:
        raise ValueError(f"입력은 [B, 1, n_mels, n_frames]여야 한다: {tuple(x.shape)}")
    for i, k in enumerate(torch.as_tensor(n_real).reshape(-1).tolist()):
        for j, (start, w) in enumerate(masks[i].tolist()):
            if w == 0:
                continue
            if j < n_freq_masks:
                x[i, 0, start:start + w, :k] = value
            else:
                x[i, 0, :, start:start + w] = value
    return x


def spec_augment_(x, n_real, aug, seed, fold, epoch, step):
    """학습 batch 하나에 SpecAugment를 넣는다 (CPU tensor, 제자리). (마스크 [B, M, 2], 마스크 sha256)."""
    if x.device.type != "cpu":
        raise ValueError("SpecAugment는 장치로 옮기기 전의 CPU batch에 넣는다")
    gen = mask_generator(seed, aug["rng_stream"], fold, epoch, step)
    masks = sample_masks(n_real, x.shape[2], aug, gen)
    nf, _, _, _, _, value = augment_settings(aug)
    apply_masks_(x, n_real, masks, nf, value)
    return masks, mask_sha256(masks)


def mask_sha256(masks):
    """마스크 값(int64 little endian, shape 포함)의 sha256. A와 B 대조와 기록용."""
    t = masks.to(torch.int64).contiguous()
    h = hashlib.sha256(str(tuple(t.shape)).encode("utf-8") + b"\0")
    h.update(t.numpy().astype("<i8").tobytes())
    return h.hexdigest()


__all__ = ["apply_masks_", "augment_settings", "mask_generator", "mask_sha256", "sample_masks", "spec_augment_"]
