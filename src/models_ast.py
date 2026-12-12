"""E3-T(docs/design.md 14.4절) 모델 A와 B: AST(Audio Spectrogram Transformer) 백본.

인터페이스는 src/models.py의 ModelA, ModelB와 같다: forward(x, n_real) -> logits, forward_features(x, n_real) -> h [B, 768],
classify(h), B의 project(h). 속성 이름 backbone, classifier, projector도 같다 (src/train.py의 파라미터 그룹과 초기 가중치 해시).

입력: src/input_ast.py의 x [B, 1, 128(mel), 512(시간)] (정규화와 패딩을 마친 fbank, SpecAugment도 이 배치에 넣는다).
  모델 안에서 [B, 512, 128] (AST의 input_values 배치 [시간, mel])로 바꾼다. n_real은 shape만 확인하고 쓰지 않는다
  (원 AST처럼 패딩 프레임도 attention에 들어간다. 마스킹 풀링은 없다).
백본: transformers ASTModel. 구조 값은 설정의 model.ast, num_mel_bins와 max_length(512)는 ast_fbank 절에서 온다.
  패치 16 x 16, stride 10 x 10이라 주파수 12 x 시간 50 = 600 패치, cls와 distillation 토큰을 더해 602 토큰이다.
  attention 구현은 model.ast.attn_implementation (eager 또는 sdpa), gradient checkpointing은 model.ast.gradient_checkpointing
  (기본 false. 켜도 계산 결과는 같다. dropout이 모두 0이다).
h: 마지막 LayerNorm 뒤 cls와 distillation 토큰 출력의 평균 (ASTModel의 pooler_output). 분류 헤드 Linear(768, 6).
projection head: B에만. Linear(768, 256), ReLU, Linear(256, 128), L2 정규화 (src/models.py ModelB와 같은 초기화 규칙).

사전학습 가중치 (pretrained가 참일 때)
  src/pretrained_hf.py로 고정 파일을 모두 대조한 폴더에서 local_files_only로 ASTModel.from_pretrained를 부른다 (transformers가
  옛 키 이름을 지금 구조로 바꾼다). 빠진 키와 shape가 다른 키는 없어야 하고, 남는 키는 AudioSet 분류 헤드(classifier.*)뿐이어야
  한다. 위치 임베딩 [1, 2 + 12 x 101, 768]은 원 AST 코드와 같이 시간 축 가운데 50 패치(25 ~ 74)를 잘라 [1, 602, 768]로 만든다
  (crop_position_embeddings). 그 뒤 load_state_dict(strict=True)로 백본에 싣는다. config.json과 preprocessor_config.json의
  값이 설정과 같은지도 대조한다.

초기화: src/models.py와 같다. 백본과 분류 헤드는 torch.random.fork_rng 안에서 torch.manual_seed(seed)로 이 순서대로 만든다
  (같은 seed면 A와 B가 같다). 사전학습 가중치는 그 뒤에 덮어쓴다. B의 projection head는 derive_seed(seed,
  projection_init_stream)의 전용 Generator로 다시 초기화한다. 밖의 전역 난수 상태는 바꾸지 않는다.
어떤 함수도 Speaker ID를 받지 않는다.
"""
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.input_ast import ast_settings, check_preprocessor_config
from src.models import _init_linear_, derive_seed

BACKBONE = "ast_audioset"
POOLING = "ast_pooler"
ATTN_IMPLEMENTATIONS = ("eager", "sdpa")
WEIGHTS_KEY = "ast_audioset"
# model.ast 절의 키 (ASTConfig 인자). 사전학습 config.json과 같아야 하는 값이다
ARCH_KEYS = ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "hidden_act",
             "hidden_dropout_prob", "attention_probs_dropout_prob", "initializer_range", "layer_norm_eps", "patch_size",
             "qkv_bias", "frequency_stride", "time_stride")
OTHER_KEYS = ("pretrained_max_length", "attn_implementation", "gradient_checkpointing")
UNEXPECTED_PRETRAINED = frozenset({"classifier.dense.weight", "classifier.dense.bias", "classifier.layernorm.weight",
                                   "classifier.layernorm.bias"})


def ast_model_settings(cfg):
    """model 절의 AST 값 검사. 어기면 ValueError. (구조 dict, 나머지 dict)."""
    m, s = cfg["model"], ast_settings(cfg)
    a = m.get("ast")
    if m.get("backbone") != BACKBONE or m.get("pooling") != POOLING:
        raise ValueError(f"model.backbone은 {BACKBONE}, pooling은 {POOLING}이어야 한다")
    if not isinstance(a, dict) or set(a) != set(ARCH_KEYS) | set(OTHER_KEYS):
        raise ValueError(f"model.ast의 키가 {sorted(ARCH_KEYS + OTHER_KEYS)}와 다르다")
    if m.get("feature_dim") != a["hidden_size"]:
        raise ValueError("model.feature_dim은 model.ast.hidden_size와 같아야 한다")
    if a["attn_implementation"] not in ATTN_IMPLEMENTATIONS or not isinstance(a["gradient_checkpointing"], bool):
        raise ValueError(f"model.ast.attn_implementation은 {ATTN_IMPLEMENTATIONS}, gradient_checkpointing은 bool")
    if a["hidden_dropout_prob"] != 0 or a["attention_probs_dropout_prob"] != 0:
        raise ValueError("dropout은 0이어야 한다 (A와 B의 난수 소비와 checkpointing 결과가 같게)")
    arch = {k: a[k] for k in ARCH_KEYS}
    arch.update(num_mel_bins=s["num_mel_bins"], max_length=s["max_length"])
    f_dim, t_new = patch_grid(arch["num_mel_bins"], arch["max_length"], arch)
    _, t_pre = patch_grid(arch["num_mel_bins"], a["pretrained_max_length"], arch)
    if t_new > t_pre:
        raise ValueError("max_length가 사전학습 길이보다 길다 (위치 임베딩을 자를 수 없다)")
    return arch, {k: a[k] for k in OTHER_KEYS}


def patch_grid(num_mel_bins, max_length, arch):
    """(주파수 패치 수, 시간 패치 수). ASTEmbeddings.get_shape와 같은 식."""
    p = arch["patch_size"]
    return (num_mel_bins - p) // arch["frequency_stride"] + 1, (max_length - p) // arch["time_stride"] + 1


def crop_position_embeddings(pos, f_dim, t_pre, t_new):
    """pos [1, 2 + f_dim x t_pre, d] -> [1, 2 + f_dim x t_new, d]. 앞 두 토큰(cls, distillation)은 그대로 두고, 패치는
    [주파수, 시간] 격자(주파수 바깥, 시간 안쪽)의 시간 축 가운데 t_new개(시작 t_pre // 2 - t_new // 2)를 쓴다.
    원 AST 코드(ast_models.py)의 new_pos_embedding[:, :, :, t_pre/2 - t_new/2 : ... + t_new]와 같다."""
    if pos.dim() != 3 or pos.shape[0] != 1 or pos.shape[1] != 2 + f_dim * t_pre:
        raise ValueError(f"위치 임베딩 shape {tuple(pos.shape)}가 [1, 2 + {f_dim} x {t_pre}, d]가 아니다")
    d = pos.shape[2]
    start = t_pre // 2 - t_new // 2
    grid = pos[:, 2:].reshape(1, f_dim, t_pre, d)[:, :, start:start + t_new]
    return torch.cat([pos[:, :2], grid.reshape(1, f_dim * t_new, d)], dim=1)


def ast_config(cfg):
    """설정에서 만든 transformers ASTConfig (max_length 512)."""
    from transformers import ASTConfig
    arch, other = ast_model_settings(cfg)
    conf = ASTConfig(**arch)
    conf._attn_implementation = other["attn_implementation"]
    return conf


def load_pretrained_backbone_(backbone, cfg):
    """고정 가중치를 백본에 싣는다 (제자리). 실은 내용의 기록 dict를 돌려준다."""
    from transformers import ASTModel

    from src.pretrained_hf import load_pretrained, verified_dir
    arch, other = ast_model_settings(cfg)
    d = verified_dir(WEIGHTS_KEY)
    check_preprocessor_config(cfg, d / "preprocessor_config.json")
    pinned = json.loads((d / "config.json").read_text(encoding="utf-8"))
    bad = {k: (pinned.get(k), v) for k, v in arch.items() if k != "max_length" and pinned.get(k) != v}
    if pinned.get("max_length") != other["pretrained_max_length"]:
        bad["max_length"] = (pinned.get("max_length"), other["pretrained_max_length"])
    if bad:
        raise ValueError(f"고정 config.json의 값이 설정과 다르다 (파일, 설정): {bad}")
    with torch.random.fork_rng(devices=[]):
        src, info = load_pretrained(WEIGHTS_KEY, ASTModel, output_loading_info=True)
    problems = {k: sorted(info.get(k) or []) for k in ("missing_keys", "mismatched_keys", "error_msgs")
                if info.get(k)}
    if problems or set(info.get("unexpected_keys") or []) != UNEXPECTED_PRETRAINED:
        raise RuntimeError(f"사전학습 가중치를 온전히 읽지 못했다: {problems}, 남는 키 {sorted(info.get('unexpected_keys') or [])}")
    state = {k: v.detach().clone() for k, v in src.state_dict().items()}
    del src
    f_dim, t_new = patch_grid(arch["num_mel_bins"], arch["max_length"], arch)
    _, t_pre = patch_grid(arch["num_mel_bins"], other["pretrained_max_length"], arch)
    key = "embeddings.position_embeddings"
    state[key] = crop_position_embeddings(state[key], f_dim, t_pre, t_new)
    backbone.load_state_dict(state, strict=True)
    return {"key": WEIGHTS_KEY, "n_tensors": len(state), "dropped_keys": sorted(UNEXPECTED_PRETRAINED),
            "position_embedding_crop": {"f_dim": f_dim, "t_pretrained": t_pre, "t_used": t_new,
                                        "time_start": t_pre // 2 - t_new // 2}}


def train_config_checks(cfg):
    """src/train.py check_train_config의 입력과 모델 항목 자리 (이름, 통과 여부) 두 개."""
    def ok(fn):
        try:
            fn(cfg)
            return True
        except (ValueError, KeyError, TypeError):
            return False
    return [("input.kind ast_fbank: input.channel_mode가 없고 ast_fbank 절이 지원하는 정의 (src/input_ast.py)",
             "channel_mode" not in (cfg.get("input") or {}) and ok(ast_settings)),
            (f"model.backbone {BACKBONE}, pooling {POOLING}, model.ast 값이 규칙에 맞다 (src/models_ast.py)",
             ok(ast_model_settings))]


def weights_record():
    """고정 가중치 폴더의 모든 파일을 대조한 기록. sha256은 model.safetensors의 값 (src/train.py 식별 정보)."""
    import safetensors
    import transformers

    from src.pretrained_hf import verify
    rec = verify(WEIGHTS_KEY)
    return {"key": rec["key"], "repo": rec["repo"], "revision": rec["revision"], "file": "model.safetensors",
            "sha256": rec["files"]["model.safetensors"]["sha256"], "files": rec["files"],
            "packages": {"transformers": transformers.__version__, "safetensors": safetensors.__version__}}


class AstModelA(nn.Module):
    """AST 백본과 분류 헤드. forward(x, n_real) -> logits."""

    def __init__(self, cfg, seed, pretrained=None):
        super().__init__()
        from transformers import ASTModel
        m = cfg["model"]
        arch, other = ast_model_settings(cfg)
        use_pre = m["pretrained"] if pretrained is None else pretrained
        self.pretrained = bool(use_pre)
        self.seed = int(seed)
        self.channel_mode = None
        self.n_mels, self.max_length = arch["num_mel_bins"], arch["max_length"]
        conf = ast_config(cfg)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.backbone = ASTModel(conf)
            self.classifier = nn.Linear(m["feature_dim"], m["num_classes"])
        self.weights_info = load_pretrained_backbone_(self.backbone, cfg) if use_pre else None
        if other["gradient_checkpointing"]:
            enable = getattr(self.backbone, "activation_checkpointing_enable", None)
            if enable is not None:
                enable({"use_reentrant": False})
            else:
                self.backbone.gradient_checkpointing_enable({"use_reentrant": False})
        self.gradient_checkpointing = other["gradient_checkpointing"]
        self.attn_implementation = self.backbone.config._attn_implementation
        if self.attn_implementation != other["attn_implementation"]:
            raise RuntimeError(f"attention 구현 {self.attn_implementation}이 설정 {other['attn_implementation']}과 다르다")
        self.feature_dim = m["feature_dim"]

    def forward_features(self, x, n_real):
        """x [B, 1, n_mels, max_length], n_real [B] -> h [B, 768] (cls와 distillation 토큰 출력의 평균)."""
        if x.dim() != 4 or x.shape[1:] != (1, self.n_mels, self.max_length):
            raise ValueError(f"입력은 [B, 1, {self.n_mels}, {self.max_length}]여야 한다: {tuple(x.shape)}")
        n = torch.as_tensor(n_real)
        if n.shape != (x.shape[0],):
            raise ValueError(f"n_real shape {tuple(n.shape)}가 batch {x.shape[0]}와 맞지 않는다")
        return self.backbone(input_values=x[:, 0].transpose(1, 2)).pooler_output

    def classify(self, h):
        return self.classifier(h)

    def forward(self, x, n_real):
        return self.classify(self.forward_features(x, n_real))


class AstModelB(AstModelA):
    """A에 projection head를 더한 것. project(h) -> L2 정규화 z [B, 128]."""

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


def build_ast_model(model_type, cfg, seed, pretrained=None):
    if model_type == "A":
        return AstModelA(cfg, seed, pretrained)
    if model_type == "B":
        return AstModelB(cfg, seed, pretrained)
    raise ValueError(f"model_type은 'A' 또는 'B'다: {model_type}")


__all__ = ["ARCH_KEYS", "BACKBONE", "POOLING", "AstModelA", "AstModelB", "ast_config", "ast_model_settings",
           "build_ast_model", "crop_position_embeddings", "load_pretrained_backbone_", "patch_grid",
           "train_config_checks", "weights_record"]
