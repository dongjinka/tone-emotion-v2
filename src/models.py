"""모델 A(soft CE)와 B(soft CE + SAC)의 구조 (docs/design.md 3절).

입력: 정규화하고 오른쪽을 0으로 채운 1채널 log-mel x [B, 1, 128, 451]와 clip별 실제 프레임 수 n_real [B].
  input.channel_mode
    replicate (P1): x를 3채널로 복제해 ResNet18에 넣는다.
    adapter   (P2): Conv2d(1 -> 3, 3 x 3, padding 1, bias 있음)를 거쳐 넣는다. 초기값은 세 출력 채널 모두 가운데 가중치 1,
                    나머지 0, bias 0이라 처음 출력이 단순 복제와 같다. 어댑터는 백본 파라미터 그룹에 든다 (src/train.py).
  백본: torchvision resnet18 (사전학습이면 IMAGENET1K_V1). conv1부터 layer4까지만 쓰고 avgpool과 fc는 쓰지 않는다.
  마스킹 풀링: layer4 출력 [B, 512, F', T'] (128 x 451이면 4 x 15)에서 주파수 칸은 모두, 시간 칸은 앞쪽
    L = ceil(n_real / model.pool_time_stride) (1 이상 T' 이하)칸만 평균해 h [B, 512]를 만든다. n_real이 451이면 L = 15 = T'라
    전역 평균과 같다.
  분류 헤드: Linear(512, 6). A와 B가 같은 구조다.
  projection head: B에만. Linear(512, 256), ReLU, Linear(256, 128), 출력 L2 정규화 z. SAC 계산에만 쓰고 추론에 쓰지 않는다.

초기화
  - 백본, 분류 헤드, 어댑터는 torch.random.fork_rng 안에서 torch.manual_seed(seed)로 이 순서대로 만든다. 같은 seed면
    A와 B가 같고, 어댑터를 분류 헤드 뒤에 만들므로 P1과 P2의 백본과 분류 헤드도 같다. 어댑터 값은 난수와 무관한 항등
    초기값이다. 밖의 전역 난수 상태는 바꾸지 않는다.
  - B의 projection head는 전용 torch.Generator로 다시 초기화한다 (PyTorch Linear 기본 분포와 같은 분포).
    Generator의 seed는 학습 seed와 설정의 projection_init_stream 이름에서 sha256으로 만든다.
    그래서 projection head가 A와 B의 다른 초기값이나 전역 난수 상태에 영향을 주지 않는다.

어떤 함수도 Speaker ID를 인자로 받지 않는다. 감정 예측은 h -> classifier 경로로만 한다.
"""
import hashlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

CHANNEL_MODES = ("replicate", "adapter")


def derive_seed(seed, stream):
    """학습 seed와 stream 이름에서 63비트 seed를 만든다."""
    d = hashlib.sha256(f"{int(seed)}/{stream}".encode("utf-8")).digest()
    return int.from_bytes(d[:8], "little") & ((1 << 63) - 1)


def _init_linear_(layer, gen):
    """nn.Linear.reset_parameters와 같은 분포를 전용 Generator로 뽑는다."""
    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=gen)
    bound = 1.0 / math.sqrt(layer.weight.shape[1])
    nn.init.uniform_(layer.bias, -bound, bound, generator=gen)


def identity_adapter():
    """Conv2d(1, 3, 3, padding=1, bias=True)의 항등 초기값 (세 출력 채널 모두 가운데 1, 나머지 0, bias 0)."""
    conv = nn.Conv2d(1, 3, kernel_size=3, padding=1, bias=True)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[:, 0, 1, 1] = 1.0
        conv.bias.zero_()
    return conv


def pooled_lengths(n_real, stride, t_out):
    """L = ceil(n_real / stride), 1 이상. t_out보다 크면 ValueError (입력이 n_frames보다 길다)."""
    n = torch.as_tensor(n_real, dtype=torch.long)
    L = torch.div(n + stride - 1, stride, rounding_mode="floor").clamp_min(1)
    if n.numel() and int(L.max()) > t_out:
        raise ValueError(f"풀링 시간 칸 {int(L.max())}가 layer4 시간 칸 {t_out}보다 많다 (n_real {int(n.max())})")
    return L


def masked_mean(fmap, n_real, stride):
    """fmap [B, C, F', T']에서 주파수 칸 전부와 시간 앞쪽 L칸의 평균 [B, C]."""
    b, _, f_out, t_out = fmap.shape
    L = pooled_lengths(n_real, stride, t_out).to(fmap.device)
    if L.shape != (b,):
        raise ValueError(f"n_real shape {tuple(L.shape)}가 batch {b}와 맞지 않는다")
    mask = (torch.arange(t_out, device=fmap.device)[None, :] < L[:, None]).to(fmap.dtype)  # [B, T']
    s = (fmap * mask[:, None, None, :]).sum(dim=(2, 3))
    return s / (f_out * L).to(fmap.dtype)[:, None]


class ModelA(nn.Module):
    """백본과 분류 헤드. forward(x, n_real) -> logits."""

    def __init__(self, cfg, seed, pretrained=None):
        super().__init__()
        m = cfg["model"]
        if m["backbone"] != "resnet18":
            raise ValueError(f"지원하지 않는 백본: {m['backbone']}")
        if m.get("pooling") != "masked_mean":
            raise ValueError(f"지원하지 않는 풀링: {m.get('pooling')}")
        mode = cfg["input"]["channel_mode"]
        if mode not in CHANNEL_MODES:
            raise ValueError(f"input.channel_mode는 {CHANNEL_MODES} 가운데 하나다: {mode}")
        use_pre = m["pretrained"] if pretrained is None else pretrained
        self.pretrained = bool(use_pre)
        self.seed = int(seed)
        self.channel_mode = mode
        self.pool_stride = int(m["pool_time_stride"])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if use_pre else None)
            self.backbone.fc = nn.Identity()
            self.classifier = nn.Linear(m["feature_dim"], m["num_classes"])
            self.adapter = identity_adapter() if mode == "adapter" else None
        self.feature_dim = m["feature_dim"]

    def to_rgb(self, x):
        """x [B, 1, n_mels, n_frames] -> [B, 3, n_mels, n_frames] (복제 또는 어댑터)."""
        if x.dim() != 4 or x.shape[1] != 1:
            raise ValueError(f"입력은 [B, 1, n_mels, n_frames]여야 한다: {tuple(x.shape)}")
        return self.adapter(x) if self.adapter is not None else x.expand(-1, 3, -1, -1).contiguous()

    def feature_map(self, x):
        """x [B, 1, ...] -> layer4 출력 [B, 512, F', T']."""
        b = self.backbone
        y = b.maxpool(b.relu(b.bn1(b.conv1(self.to_rgb(x)))))
        return b.layer4(b.layer3(b.layer2(b.layer1(y))))

    def forward_features(self, x, n_real):
        """x [B, 1, n_mels, n_frames], n_real [B] -> h [B, 512] (마스킹 풀링)."""
        return masked_mean(self.feature_map(x), n_real, self.pool_stride)

    def classify(self, h):
        """h [B, 512] -> logits [B, num_classes]."""
        return self.classifier(h)

    def forward(self, x, n_real):
        return self.classify(self.forward_features(x, n_real))


class ModelB(ModelA):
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
        """h [B, 512] -> z [B, 128], 행마다 L2 노름 1."""
        return F.normalize(self.projector(h), dim=1)


def build_model(model_type, cfg, seed, pretrained=None):
    """model_type 'A' 또는 'B'. cfg는 설정 전체 (model 절과 input.channel_mode를 읽는다).
    pretrained를 주면 설정 값을 덮어 쓴다 (smoke와 테스트는 False). model.backbone이 wavlm_base_plus면 E3-W의 WavLM
    모델(src/models_wavlm.py), ast_audioset이면 E3-T의 AST 모델(src/models_ast.py)이다."""
    if cfg["model"]["backbone"] == "wavlm_base_plus":  # E3-W (docs/design.md 14.3절, src/models_wavlm.py)
        from src.models_wavlm import build_wavlm_model
        return build_wavlm_model(model_type, cfg, seed, pretrained)
    if cfg["model"]["backbone"] == "ast_audioset":  # E3-T (docs/design.md 14.4절, src/models_ast.py)
        from src.models_ast import build_ast_model
        return build_ast_model(model_type, cfg, seed, pretrained)
    if model_type == "A":
        return ModelA(cfg, seed, pretrained)
    if model_type == "B":
        return ModelB(cfg, seed, pretrained)
    raise ValueError(f"model_type은 'A' 또는 'B'다: {model_type}")
