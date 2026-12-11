"""손실: soft target CE와 Selective Speaker-aware Contrastive loss, SAC (docs/design.md 4절, 7절).

soft target CE: L_CE = -(1/B) sum_i sum_c q_ic log softmax(logits_i)_c. q는 soft label (manifests/soft_labels.csv).
SAC (v1과 같고 바꾸지 않는다. 감정은 VoiceVote 다수결 라벨):
  positive P(i) = {j != i : 감정이 같고 화자가 다르다}
  negative N(i) = {j != i : 감정이 다르고 화자가 같다}
  감정과 화자가 둘 다 같거나 둘 다 다른 쌍, 그리고 자기 자신은 분모에서 뺀다.
  q_ij = z_i^T z_j / tau (z는 L2 정규화한 임베딩)
  유효 anchor I = {i : |P(i)| > 0 이고 |N(i)| > 0}
  L = -(1 / |I|) sum_{i in I} (1 / |P(i)|) sum_{p in P(i)} log( exp(q_ip) / sum_{a in P(i) 또는 N(i)} exp(q_ia) )
유효 anchor가 없으면 0을 돌려주지 않고 RuntimeError를 낸다.

lambda와 temperature는 configs/v2_*.yaml의 loss 절에서 읽는 쪽이 넘긴다. 이 모듈에는 기본값을 두지 않는다.
Speaker ID는 mask를 만드는 데만 쓴다. batch sampler의 검사도 같은 mask 함수(sac_masks)를 쓴다.

정밀도: 임베딩을 float32로 바꾸고 autocast를 끈 채로 계산한다 (v2 학습은 FP32라 autocast를 쓰지 않는다).

진단 (sac_diagnostics, 기록 전용): SAC와 같은 sac_per_anchor로 anchor 손실을 구해 포화 anchor 비율(anchor 손실 <
ln|P(i)| + margin), positive와 negative 쌍의 평균 cosine을 낸다. 학습에 쓰지 않는다 (기울기 없음).
"""
import math

import torch
import torch.nn.functional as F


def _check_index_tensor(t, name):
    if not torch.is_tensor(t):
        raise ValueError(f"{name}는 tensor여야 한다: {type(t)}")
    if t.is_floating_point() or t.is_complex() or t.dtype == torch.bool:
        raise ValueError(f"{name}는 정수형이어야 한다: {t.dtype}")


def sac_masks(labels, speaker_ids):
    """positive, negative mask [..., B, B] (bool). 앞쪽 차원이 있으면 그 차원의 batch마다 따로 만든다.

    positive: 감정이 같고 화자가 다른 쌍. negative: 감정이 다르고 화자가 같은 쌍. 자기 자신은 둘 다 False.
    나머지 두 관계(감정과 화자가 둘 다 같거나 둘 다 다름)는 둘 다 False다.
    """
    _check_index_tensor(labels, "labels")
    _check_index_tensor(speaker_ids, "speaker_ids")
    if labels.dim() < 1 or labels.shape != speaker_ids.shape:
        raise ValueError(f"labels {tuple(labels.shape)}와 speaker_ids {tuple(speaker_ids.shape)}의 shape이 다르거나 "
                         "0차원이다")
    if labels.device != speaker_ids.device:
        raise ValueError("labels와 speaker_ids의 device가 다르다")
    n = labels.shape[-1]
    eye = torch.eye(n, dtype=torch.bool, device=labels.device)
    same_label = labels.unsqueeze(-1).eq(labels.unsqueeze(-2))
    same_speaker = speaker_ids.unsqueeze(-1).eq(speaker_ids.unsqueeze(-2))
    positive = same_label & ~same_speaker & ~eye
    negative = ~same_label & same_speaker & ~eye
    return positive, negative


def sac_pair_counts(labels, speaker_ids):
    """anchor별 |P|, |N| [..., B] (int64). sac_masks를 그대로 센다."""
    positive, negative = sac_masks(labels, speaker_ids)
    return positive.sum(-1), negative.sum(-1)


def _check_inputs(embeddings, labels, speaker_ids, temperature):
    if not torch.is_tensor(embeddings) or embeddings.dim() != 2 or not embeddings.is_floating_point():
        raise ValueError(f"embeddings는 실수형 [B, D] tensor여야 한다: "
                         f"{tuple(embeddings.shape) if torch.is_tensor(embeddings) else type(embeddings)}")
    _check_index_tensor(labels, "labels")
    _check_index_tensor(speaker_ids, "speaker_ids")
    if labels.dim() != 1 or speaker_ids.dim() != 1:
        raise ValueError("labels와 speaker_ids는 1차원이어야 한다")
    if not embeddings.shape[0] == labels.numel() == speaker_ids.numel():
        raise ValueError(f"batch 크기가 다르다: embeddings {embeddings.shape[0]}, labels {labels.numel()}, "
                         f"speaker_ids {speaker_ids.numel()}")
    if not (labels.device == speaker_ids.device == embeddings.device):
        raise ValueError("embeddings, labels, speaker_ids의 device가 다르다")
    if isinstance(temperature, bool):
        raise ValueError("temperature는 양의 실수여야 한다")
    t = float(temperature)
    if not (math.isfinite(t) and t > 0):
        raise ValueError(f"temperature는 0보다 큰 유한한 값이어야 한다: {temperature}")
    return t


def sac_per_anchor(embeddings, labels, speaker_ids, temperature):
    """유효 anchor별 손실 [유효 anchor 수] (float32)와 유효 mask [B], |P| [B], |N| [B].

    손실의 순서는 batch 안 유효 anchor의 순서다. 유효 anchor가 없으면 RuntimeError.
    """
    t = _check_inputs(embeddings, labels, speaker_ids, temperature)
    positive, negative = sac_masks(labels, speaker_ids)
    pos_count, neg_count = positive.sum(1), negative.sum(1)
    valid = (pos_count > 0) & (neg_count > 0)
    if not bool(valid.any()):
        raise RuntimeError("유효한 SAC anchor가 없다 (positive와 negative가 모두 있는 anchor가 0개). "
                           "speaker-emotion batch sampler를 확인한다")
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        z = F.normalize(embeddings.float(), p=2, dim=1)
        logits = torch.matmul(z, z.T) / t
        v_logits = logits[valid]
        v_positive = positive[valid]
        v_candidate = (positive | negative)[valid]
        # 분모는 P(i)와 N(i)만. 나머지 쌍과 자기 자신은 -inf로 빼서 logsumexp에 들어가지 않는다.
        log_denom = torch.logsumexp(v_logits.masked_fill(~v_candidate, float("-inf")), dim=1, keepdim=True)
        log_prob = v_logits - log_denom
        # positive가 아닌 칸은 0으로 채운 뒤 더한다 (곱하지 않으므로 -inf * 0 = NaN이 생기지 않는다).
        per_anchor = -log_prob.masked_fill(~v_positive, 0.0).sum(1) / pos_count[valid]
    return per_anchor, valid, pos_count, neg_count


def speaker_aware_contrastive_loss(embeddings, labels, speaker_ids, temperature):
    """SAC. (loss, stats). loss는 유효 anchor 평균의 float32 scalar다.

    embeddings: [B, D] projection 출력 (float16, bfloat16도 받는다. 안에서 float32로 바꾼다).
    labels, speaker_ids: [B] 정수. temperature: 0보다 큰 실수 (설정의 loss.temperature).
    stats (모두 detach): valid_anchor_fraction, mean_positive_count, mean_negative_count (design.md 7절 진단과 함께 기록하는 세 값.
    뒤의 두 값은 유효 anchor 평균), n_anchors, n_valid_anchors, n_positive_pairs, n_negative_pairs (유효 anchor의
    (anchor, positive)와 (anchor, negative) 순서쌍 수. 손실에 실제로 들어간 쌍이다).
    """
    per_anchor, valid, pos_count, neg_count = sac_per_anchor(embeddings, labels, speaker_ids, temperature)
    loss = per_anchor.mean()
    with torch.no_grad():
        stats = {
            "valid_anchor_fraction": valid.float().mean(),
            "mean_positive_count": pos_count[valid].float().mean(),
            "mean_negative_count": neg_count[valid].float().mean(),
            "n_anchors": torch.tensor(valid.numel(), device=valid.device),
            "n_valid_anchors": valid.sum(),
            "n_positive_pairs": pos_count[valid].sum(),
            "n_negative_pairs": neg_count[valid].sum(),
        }
    return loss, {k: v.detach() for k, v in stats.items()}


def soft_cross_entropy(logits, targets):
    """soft target CE. logits [B, C], targets [B, C] (행마다 확률 분포) -> batch 평균 scalar.

    -(1/B) sum_i sum_c q_ic log softmax(logits_i)_c. targets는 logits와 같은 dtype으로 바꿔 계산한다.
    """
    if logits.dim() != 2 or targets.shape != logits.shape:
        raise ValueError(f"logits {tuple(logits.shape)}와 targets {tuple(targets.shape)}는 같은 [B, C]여야 한다")
    log_p = F.log_softmax(logits, dim=1)
    return -(targets.to(log_p.dtype) * log_p).sum(dim=1).mean()


def sac_diagnostics(embeddings, labels, speaker_ids, temperature, margin):
    """SAC 진단 합계 (기울기 없음). 여러 batch를 합칠 수 있게 합과 개수를 돌려준다 (Python 수).

    sac_sum, n_valid_anchors: 유효 anchor 손실의 합과 수 (평균 = SAC).
    n_saturated: anchor 손실 < ln|P(i)| + margin인 유효 anchor 수.
    pos_cos_sum, n_pos_pairs, neg_cos_sum, n_neg_pairs: 유효 anchor의 (anchor, positive), (anchor, negative) 순서쌍의
      cosine 합과 수 (임베딩을 L2 정규화한 내적).
    """
    with torch.no_grad():
        per_anchor, valid, pos_count, neg_count = sac_per_anchor(embeddings, labels, speaker_ids, temperature)
        positive, negative = sac_masks(labels, speaker_ids)
        z = F.normalize(embeddings.detach().float(), p=2, dim=1)
        cos = z @ z.T
        vp, vn = positive & valid[:, None], negative & valid[:, None]
        floor = torch.log(pos_count[valid].double()) + margin
        out = torch.stack([per_anchor.double().sum(), valid.sum().double(),
                           (per_anchor.double() < floor).sum().double(),
                           cos[vp].double().sum(), vp.sum().double(), cos[vn].double().sum(), vn.sum().double()])
        vals = out.tolist()
    keys = ("sac_sum", "n_valid_anchors", "n_saturated", "pos_cos_sum", "n_pos_pairs", "neg_cos_sum", "n_neg_pairs")
    d = dict(zip(keys, vals))
    for k in ("n_valid_anchors", "n_saturated", "n_pos_pairs", "n_neg_pairs"):
        d[k] = int(d[k])
    return d


def summarize_diagnostics(parts):
    """sac_diagnostics 결과 여러 개 -> {sac_mean, saturated_fraction, pos_cos_mean, neg_cos_mean} (개수가 0이면 None)."""
    tot = {k: sum(p[k] for p in parts) for k in ("sac_sum", "n_valid_anchors", "n_saturated", "pos_cos_sum",
                                                 "n_pos_pairs", "neg_cos_sum", "n_neg_pairs")}
    div = lambda a, b: (a / b) if b else None  # noqa: E731
    return {"sac_mean": div(tot["sac_sum"], tot["n_valid_anchors"]),
            "saturated_fraction": div(tot["n_saturated"], tot["n_valid_anchors"]),
            "pos_cos_mean": div(tot["pos_cos_sum"], tot["n_pos_pairs"]),
            "neg_cos_mean": div(tot["neg_cos_sum"], tot["n_neg_pairs"])}


__all__ = ["sac_diagnostics", "sac_masks", "sac_pair_counts", "sac_per_anchor", "soft_cross_entropy",
           "speaker_aware_contrastive_loss", "summarize_diagnostics"]
