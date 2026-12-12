"""추가 실험 E3-L. 발화 단위 음량 정규화 (docs/design.md 14.5).

설정 normalization.level
  none (기본. 키가 없어도 none): v2 그대로다. 이 모듈은 입력을 바꾸지 않는다.
  utterance_mean: clip의 정규화 전 log-mel 실제 프레임 [n_mels, n_real]에서 바닥값이 아닌 bin만으로 평균 m을 구하고,
    실제 프레임의 모든 bin(바닥값 bin도)에서 m을 뺀다. 바닥값이 아닌 bin이 하나도 없으면 m = 0이다.
    바닥값은 features.log_multiplier x log10(features.log_floor) (-100 dB)이고, 값이 바닥값 + normalization.level_floor_atol
    이하인 bin을 바닥값 bin으로 본다. 계산은 float64다.
    그다음은 v2와 같다. fold train clip 실제 프레임의 이 값으로 다시 계산한 전역 평균과 표준편차로 (x - mean) / std를 하고
    오른쪽을 pad_value(0)로 채운다 (src.dataset.make_input). 패딩은 이 값과 상관없이 0이다.

통계와 설정의 짝
  scripts/compute_norm_stats.py가 level이 none이 아닌 설정에서 만든 통계(NormStats)에는 normalization_level과
  level_settings_sha256(level, 바닥값, 허용 오차의 sha256)이 들어간다. none 통계(v2 파일)에는 두 키가 없고 읽으면 none, None이다.
  Dataset(src.dataset.CremaLogMelDataset, src.meld.MeldLogMelDataset)은 input_transform으로 통계의 두 값이 설정과 같은지
  확인하고 다르면 CacheMismatchError를 낸다. 그래서 v2 통계를 E3-L 설정에, E3-L 통계를 v2 설정에 쓸 수 없다.
  학습, CREMA-D test, MELD, RAVDESS, 화자 probe가 모두 이 두 Dataset을 거치므로 같은 규칙이 모든 경로에 걸린다.
"""
import dataclasses
import math

import numpy as np

from src.audio_features import CacheMismatchError, Moments, compute_norm_stats
from src.config import canonical_json, sha256_bytes

LEVEL_NONE = "none"
LEVEL_UTTERANCE_MEAN = "utterance_mean"
LEVELS = (LEVEL_NONE, LEVEL_UTTERANCE_MEAN)
RULE = ("clip마다 정규화 전 log-mel 실제 프레임에서 바닥값(floor_db + floor_atol 이하)이 아닌 bin의 평균 m(float64)을 구해 "
        "실제 프레임의 모든 bin에서 뺀다. 바닥값이 아닌 bin이 없으면 m = 0. 그 뒤 fold train 통계로 (x - mean) / std, "
        "오른쪽 0 채움 (docs/design.md 14.5)")


def level_of(cfg):
    """설정의 normalization.level. 없으면 none. 지원하지 않는 값이면 ValueError."""
    lv = (cfg.get("normalization") or {}).get("level", LEVEL_NONE)
    if lv not in LEVELS:
        raise ValueError(f"normalization.level은 {LEVELS} 가운데 하나다: {lv!r}")
    return lv


def floor_db(cfg):
    """log-mel 바닥값 (float64). log_multiplier x log10(log_floor) = -100 dB."""
    f = cfg["features"]
    return float(f["log_multiplier"]) * math.log10(float(f["log_floor"]))


def level_settings(cfg):
    """level을 정하는 값. none이면 None. utterance_mean이면 {level, floor_db, floor_atol}.

    floor_atol(normalization.level_floor_atol)은 0 이상의 유한한 수여야 한다 (아니면 ValueError).
    """
    lv = level_of(cfg)
    if lv == LEVEL_NONE:
        return None
    atol = cfg["normalization"].get("level_floor_atol")
    if isinstance(atol, bool) or not isinstance(atol, (int, float)) or not math.isfinite(atol) or atol < 0:
        raise ValueError(f"normalization.level_floor_atol은 0 이상의 유한한 수다: {atol!r}")
    return {"level": lv, "floor_db": floor_db(cfg), "floor_atol": float(atol)}


def settings_sha256(cfg):
    """level_settings의 sha256 (키 정렬 JSON). none이면 None."""
    s = level_settings(cfg)
    return None if s is None else sha256_bytes(canonical_json(s))


def utterance_mean(raw, floor, atol):
    """(m, 바닥값이 아닌 bin 수). m은 바닥값이 아닌 bin의 float64 평균이고, 그런 bin이 없으면 0."""
    x = np.asarray(raw, dtype=np.float64)
    keep = x > floor + atol
    n = int(keep.sum())
    return (float(x[keep].mean()) if n else 0.0), n


@dataclasses.dataclass(frozen=True)
class UtteranceCenter:
    """raw [n_mels, n_real] -> raw - m (float64 같은 shape). 바닥값 bin에서도 m을 뺀다. DataLoader worker로 넘길 수 있다."""
    floor: float
    atol: float

    def __call__(self, raw):
        m, _ = utterance_mean(raw, self.floor, self.atol)
        return np.asarray(raw, dtype=np.float64) - m


def center_of(cfg):
    """설정의 level이 utterance_mean이면 UtteranceCenter, none이면 None."""
    s = level_settings(cfg)
    return None if s is None else UtteranceCenter(s["floor_db"], s["floor_atol"])


def check_stats(cfg, stats):
    """통계의 normalization_level과 level_settings_sha256이 설정과 같은지. 다르면 CacheMismatchError."""
    want = (level_of(cfg), settings_sha256(cfg))
    got = (getattr(stats, "normalization_level", LEVEL_NONE), getattr(stats, "level_settings_sha256", None))
    if got != want:
        raise CacheMismatchError(f"정규화 통계의 level {got[0]}(설정 sha256 {got[1]})가 설정의 level {want[0]}"
                                 f"(설정 sha256 {want[1]})와 다르다. 이 설정으로 만든 통계만 쓴다 (docs/design.md 14.5)")


def input_transform(cfg, stats):
    """Dataset이 정규화 전 raw에 적용할 함수. none이면 None (v2 그대로). 통계와 설정이 짝이 아니면 CacheMismatchError."""
    check_stats(cfg, stats)
    return center_of(cfg)


def compute_level_norm_stats(cache, fold, manifest, cfg, clip_ids=None, memo=None):
    """utterance_mean 값으로 계산한 fold train 통계 (NormStats). clip 선택과 누수 검사는 compute_norm_stats 그대로다.

    clip별 충분통계는 캐시 색인의 값 대신 데이터에서 centering한 값으로 다시 계산한다 (Moments.of, float64).
    raw_min, raw_max는 centering한 값의 min, max다. memo(dict)를 주면 clip별 결과를 fold 사이에서 다시 쓴다.
    """
    center = center_of(cfg)
    if center is None:
        raise ValueError("normalization.level이 none이다. v2 통계는 src.audio_features.compute_norm_stats로 만든다")
    memo = {} if memo is None else memo

    def moments_of(clip_id):
        if clip_id not in memo:
            memo[clip_id] = Moments.of(center(cache.get(clip_id)))
        return memo[clip_id]

    st = compute_norm_stats(cache, fold, manifest, clip_ids, moments_of=moments_of)
    return dataclasses.replace(st, normalization_level=level_of(cfg), level_settings_sha256=settings_sha256(cfg))


def describe_m(cache, clip_ids, cfg):
    """clip별 m의 기술 통계 (데이터 감사용. 정규화에 쓰지 않는다). n, mean, std(ddof 0), min, max, 바닥값만 있는 clip 수."""
    s = level_settings(cfg)
    if s is None:
        raise ValueError("normalization.level이 none이다")
    ms, n_empty = [], 0
    for c in clip_ids:
        m, n = utterance_mean(cache.get(c), s["floor_db"], s["floor_atol"])
        ms.append(m)
        n_empty += int(n == 0)
    v = np.asarray(ms, dtype=np.float64)
    return {"n_clips": int(v.size), "mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
            "max": float(v.max()), "n_clips_without_nonfloor_bin": n_empty}


__all__ = ["LEVELS", "LEVEL_NONE", "LEVEL_UTTERANCE_MEAN", "RULE", "UtteranceCenter", "center_of", "check_stats",
           "compute_level_norm_stats", "describe_m", "floor_db", "input_transform", "level_of", "level_settings",
           "settings_sha256", "utterance_mean"]
