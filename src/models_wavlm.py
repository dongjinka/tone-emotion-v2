"""E3-W 모델: WavLM base plus 백본 (docs/design.md 14.3절). 인터페이스는 src/models.py의 ModelA, ModelB와 같다.

forward_features(x, n_real) -> h [B, 768]
  x [B, L] float32 파형 (오른쪽을 0으로 채움, 정규화하지 않음), n_real [B] 실제 샘플 수.
  1. CNN 특징 추출기(고정, 기울기 없음)를 clip마다 패딩 없는 x[i, :n_real[i]]에 따로 돌린다. CNN의 첫 GroupNorm이 시간 축
     전체로 정규화하므로 batch로 돌리면 패딩이 결과를 바꾼다. 프레임 수는 _get_feat_extract_output_lengths(n_real)와 같아야 한다.
  2. 특징 열을 batch 안 최대 프레임 수까지 오른쪽을 0으로 채우고, 실제 프레임 mask(attention mask)를 만든다.
  3. feature projection(LayerNorm, Linear, dropout), 학습 때만 시간 마스킹(아래), Transformer encoder(attention mask를 준다.
     encoder가 패딩 프레임을 0으로 만들고, attention은 패딩 key를 보지 않는다) 순서다. HF WavLMModel.forward와 같은 순서다.
  4. 마지막 층 출력을 실제 프레임만 평균한다 (masked mean).
  eval 모드에서 h는 batch 구성(다른 clip, 패딩 길이)과 무관하다 (부동소수 오차 안에서. tests/test_wavlm.py).
classify(h) -> logits, project(h) -> L2 정규화 z [B, 128] (B만).

학습 중 시간 마스킹: 사전학습 설정 값(mask_time_prob 0.05, mask_time_length 10, mask_time_min_masks 2)으로 HF의
  _compute_mask_indices를 그대로 쓴다. 이 함수는 numpy 전역 난수를 쓰므로, 부를 때만 전역 상태를
  derive_seed(seed, "{model.time_mask_stream}/fold_{f}/epoch_{e}/step_{s}") % 2**32로 바꿨다가 원래 상태로 되돌린다
  (time_mask). 그래서 같은 (seed, fold, epoch, step)과 batch면 A와 B가 같은 마스크를 받고, 끊었다 이어 가도 같으며, 학습
  루프의 numpy 전역 난수 흐름은 바뀌지 않는다. 학습 루프가 step마다 prepare_train_step으로 마스크를 정하고(sha256은 step 기록의
  specaug_sha256 열에 남는다) 바로 다음 학습 forward가 그 마스크를 한 번 쓴다. 마스크를 정하지 않은 학습 forward는 멈춘다.
  마스크된 프레임은 masked_spec_embed로 바꾼다 (HF와 같다). eval 모드에서는 마스크가 없다. feature 축 마스킹(0)은 쓰지 않는다.
dropout(0.1)과 layerdrop(0.05)은 사전학습 설정 그대로다. layerdrop은 torch 전역 CPU 난수(torch.rand([])), dropout은 장치의
  난수를 쓰고 둘 다 학습 모드에서만 쓴다. 학습 루프가 seed_everything으로 시작 상태를 정한다.
초기화: 백본과 분류 헤드는 torch.random.fork_rng 안에서 torch.manual_seed(seed)로 만들어 A와 B가 같다 (사전학습이면 가중치는
  고정 파일에서 읽는다). B의 projection head는 derive_seed(seed, model.projection_init_stream)의 전용 Generator로 초기화한다.
가중치와 설정 파일은 src.pretrained_hf로 크기와 sha256을 대조하고 네트워크 없이 읽는다. 설정 값(model.hf_config_expect)이 고정
  config.json과 다르면 멈춘다 (조용히 바꾸지 않는다).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.augment import mask_sha256
from src.models import _init_linear_, derive_seed
from src.pretrained_hf import WeightsError, check_file, describe, get_model, load_pretrained, model_dir, verify

BACKBONE = "wavlm_base_plus"
HF_KEY = "wavlm_base_plus"
WEIGHTS_FILE = "pytorch_model.bin"
CONFIG_FILE = "config.json"
# 이 구현이 가정하는 구조 (HF WavLMModel.forward를 그대로 따르는 범위)
REQUIRED_STRUCTURE = {"add_adapter": False, "mask_feature_prob": 0.0}
RECORD_KEYS = ("mask_time_prob", "mask_time_length", "mask_time_min_masks", "mask_feature_prob", "apply_spec_augment",
               "layerdrop", "hidden_dropout", "attention_dropout", "activation_dropout", "feat_proj_dropout",
               "hidden_size", "num_hidden_layers", "num_attention_heads", "feat_extract_norm", "do_stable_layer_norm",
               "conv_kernel", "conv_stride")


def hf_config():
    """고정한 config.json(크기와 sha256 대조)으로 만든 WavLMConfig. 네트워크를 쓰지 않는다."""
    from transformers import WavLMConfig
    pinned = next(f for f in get_model(HF_KEY).files if f.name == CONFIG_FILE)
    path = model_dir(HF_KEY) / CONFIG_FILE
    status, size, digest = check_file(path, pinned)
    if status != "ok":
        raise WeightsError(describe(status, path, pinned, size, digest))
    return WavLMConfig.from_json_file(str(path))


def weights_record():
    """사전학습 가중치 기록 (모든 고정 파일의 크기와 sha256 대조). sha256은 pytorch_model.bin의 값이다."""
    rec = verify(HF_KEY)
    return {**rec, "file": WEIGHTS_FILE, "sha256": rec["files"][WEIGHTS_FILE]["sha256"]}


def check_hf_config(hfc, model_cfg):
    """HF 설정이 model.hf_config_expect, model.feature_dim, 이 구현의 가정과 같은지. 다르면 ValueError."""
    expect = dict(model_cfg["hf_config_expect"])
    expect.update(REQUIRED_STRUCTURE)
    expect["hidden_size"] = model_cfg["feature_dim"]
    bad = {k: (getattr(hfc, k, None), v) for k, v in expect.items() if getattr(hfc, k, None) != v}
    if bad:
        raise ValueError(f"WavLM 설정이 고정 값과 다르다 (지금 값, 기대 값): {bad}")


def time_mask(frame_lengths, hfc, seed):
    """HF _compute_mask_indices로 시간 마스크 [B, max(frame_lengths)] bool을 만든다. numpy 전역 난수를 seed % 2**32로 잠시
    바꿨다가 되돌린다 (부르기 전 전역 상태가 그대로 남는다)."""
    from transformers.models.wavlm.modeling_wavlm import _compute_mask_indices
    lens = [int(k) for k in frame_lengths]
    t = max(lens)
    attn = (torch.arange(t)[None, :] < torch.tensor(lens)[:, None]).long()
    state = np.random.get_state()
    try:
        np.random.seed(int(seed) % (2 ** 32))
        m = _compute_mask_indices((len(lens), t), mask_prob=hfc.mask_time_prob, mask_length=hfc.mask_time_length,
                                  attention_mask=attn, min_masks=hfc.mask_time_min_masks)
    finally:
        np.random.set_state(state)
    out = torch.from_numpy(np.asarray(m, dtype=bool))
    if out.shape != (len(lens), t) or (out & ~attn.bool()).any():
        raise RuntimeError("시간 마스크가 실제 프레임 밖에 있다")
    return out


class WavLMModelA(nn.Module):
    """WavLM 백본과 분류 헤드. forward(x, n_real) -> logits."""

    def __init__(self, cfg, seed, pretrained=None):
        super().__init__()
        m = cfg["model"]
        if m["backbone"] != BACKBONE:
            raise ValueError(f"지원하지 않는 백본: {m['backbone']}")
        if m.get("pooling") != "masked_mean":
            raise ValueError(f"지원하지 않는 풀링: {m.get('pooling')}")
        if m.get("freeze_feature_encoder") is not True:
            raise ValueError("model.freeze_feature_encoder는 true다 (CNN 특징 추출기 고정, design.md 14.3절)")
        from transformers import WavLMModel
        use_pre = m["pretrained"] if pretrained is None else pretrained
        self.pretrained = bool(use_pre)
        self.seed = int(seed)
        self.time_mask_stream = m["time_mask_stream"]
        hfc = None if use_pre else hf_config()
        if hfc is not None:
            check_hf_config(hfc, m)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.backbone = load_pretrained(HF_KEY, WavLMModel) if use_pre else WavLMModel(hfc)
            self.classifier = nn.Linear(m["feature_dim"], m["num_classes"])
        check_hf_config(self.backbone.config, m)
        self.backbone.freeze_feature_encoder()
        self.feature_dim = m["feature_dim"]
        self._pending = None

    # ---------- 입력 ----------
    def frame_lengths(self, n_real):
        """실제 샘플 수 [B] -> CNN 출력 프레임 수 [B] (int64)."""
        return self.backbone._get_feat_extract_output_lengths(torch.as_tensor(n_real).to(torch.long)).to(torch.long)

    def extract(self, x, n_real):
        """CNN(고정)을 clip마다 패딩 없이 돌린다. (특징 [B, T, 512], 프레임 수 목록). T는 batch 안 최대 프레임 수."""
        if x.dim() != 2:
            raise ValueError(f"입력은 [B, 샘플]이어야 한다: {tuple(x.shape)}")
        ns = [int(k) for k in torch.as_tensor(n_real).reshape(-1).tolist()]
        if len(ns) != x.shape[0] or any(not 1 <= k <= x.shape[1] for k in ns):
            raise ValueError(f"n_real {ns}가 입력 길이 {x.shape[1]}와 맞지 않는다")
        want = self.frame_lengths(torch.tensor(ns)).tolist()
        if min(want) < 1:
            raise ValueError(f"CNN 출력 프레임이 없는 clip이 있다 (실제 샘플 {min(ns)}개)")
        fe = self.backbone.feature_extractor
        with torch.no_grad():
            feats = [fe(x[i:i + 1, :k])[0].transpose(0, 1) for i, k in enumerate(ns)]
        lens = [f.shape[0] for f in feats]
        if lens != want:
            raise RuntimeError(f"CNN 출력 프레임 수 {lens}가 _get_feat_extract_output_lengths {want}와 다르다")
        return nn.utils.rnn.pad_sequence(feats, batch_first=True), lens

    # ---------- 학습 중 시간 마스킹 ----------
    def prepare_train_step(self, n_real, seed, fold, epoch, step):
        """학습 step 하나의 시간 마스크를 정해 둔다 (다음 학습 forward가 한 번 쓴다). 마스크 sha256 (A와 B 대조와 기록용)."""
        lens = self.frame_lengths(torch.as_tensor(n_real).cpu()).tolist()
        mask = time_mask(lens, self.backbone.config,
                         derive_seed(seed, f"{self.time_mask_stream}/fold_{fold}/epoch_{epoch}/step_{step}"))
        self._pending = (lens, mask)
        return mask_sha256(mask.to(torch.int64))

    def _take_time_mask(self, lens, t):
        if self._pending is None:
            raise RuntimeError("학습 forward 전에 prepare_train_step으로 시간 마스크를 정해야 한다")
        plens, mask = self._pending
        self._pending = None
        if plens != list(lens) or tuple(mask.shape) != (len(lens), t):
            raise RuntimeError("정해 둔 시간 마스크가 이 batch의 프레임 수와 다르다")
        return mask

    # ---------- 계산 ----------
    def forward_features(self, x, n_real):
        """x [B, L], n_real [B] -> h [B, 768] (마지막 층 출력의 실제 프레임 평균)."""
        wl = self.backbone
        feats, lens = self.extract(x, n_real)
        b, t = feats.shape[:2]
        mask = torch.arange(t, device=feats.device)[None, :] < torch.tensor(lens, device=feats.device)[:, None]
        hidden, _ = wl.feature_projection(feats)
        if self.training and wl.config.apply_spec_augment and wl.config.mask_time_prob > 0:
            tm = self._take_time_mask(lens, t).to(hidden.device)
            hidden[tm] = wl.masked_spec_embed.to(hidden.dtype)
        out = wl.encoder(hidden, attention_mask=mask).last_hidden_state
        w = mask.unsqueeze(-1).to(out.dtype)
        return (out * w).sum(1) / w.sum(1)

    def classify(self, h):
        return self.classifier(h)

    def forward(self, x, n_real):
        return self.classify(self.forward_features(x, n_real))

    def meta_record(self):
        """run_meta.json의 model 절에 더하는 값."""
        c = self.backbone.config
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        return {"hf_key": HF_KEY, "hf_config": {k: getattr(c, k) for k in RECORD_KEYS},
                "frozen": "backbone.feature_extractor (CNN). optimizer에 넣지 않는다", "n_frozen_params": frozen,
                "time_mask_stream": self.time_mask_stream,
                "time_mask_seed_rule": "numpy 전역 난수를 derive_seed(seed, '{time_mask_stream}/fold_{f}/epoch_{e}/step_{s}') "
                                       "% 2**32로 잠시 바꿔 HF _compute_mask_indices를 부르고 되돌린다",
                "input": "16 kHz 파형 (정규화 없음), CNN은 clip마다 패딩 없이, Transformer는 attention mask와 함께",
                "pooling": "마지막 층 출력의 실제 프레임 평균"}


class WavLMModelB(WavLMModelA):
    """A에 projection head를 더한 것. project(h) -> L2 정규화 z [B, 128]. src.models.ModelB와 같은 초기화 규칙."""

    def __init__(self, cfg, seed, pretrained=None):
        super().__init__(cfg, seed, pretrained)
        m = cfg["model"]
        with torch.random.fork_rng(devices=[]):  # 모듈 생성의 기본 초기화가 전역 난수를 쓰지 않게 한다
            self.projector = nn.Sequential(
                nn.Linear(m["feature_dim"], m["projection_hidden"]),
                nn.ReLU(inplace=True),
                nn.Linear(m["projection_hidden"], m["projection_dim"]),
            )
        self.projection_seed = derive_seed(seed, m["projection_init_stream"])
        gen = torch.Generator(device="cpu").manual_seed(self.projection_seed)
        with torch.no_grad():
            for layer in self.projector:
                if isinstance(layer, nn.Linear):
                    _init_linear_(layer, gen)

    def project(self, h):
        return F.normalize(self.projector(h), dim=1)


def build_wavlm_model(model_type, cfg, seed, pretrained=None):
    if model_type == "A":
        return WavLMModelA(cfg, seed, pretrained)
    if model_type == "B":
        return WavLMModelB(cfg, seed, pretrained)
    raise ValueError(f"model_type은 'A' 또는 'B'다: {model_type}")


__all__ = ["BACKBONE", "HF_KEY", "WavLMModelA", "WavLMModelB", "build_wavlm_model", "check_hf_config", "hf_config",
           "time_mask", "weights_record"]
