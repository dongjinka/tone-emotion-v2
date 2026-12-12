"""Hugging Face 사전학습 가중치의 고정, 내려받기, 확인 (docs/design.md 14.3절 E3-W, 14.4절 E3-T).

고정 값 (REGISTRY): 모델마다 저장소, revision(커밋 40자리), 파일 이름, 크기, sha256. 큰 가중치 파일의 sha256은 design.md
  14.3절, 14.4절과 같다. config.json과 preprocessor_config.json의 sha256과 크기는 2026-12-13에 같은 revision에서 받아 계산했다.
  AST는 model.safetensors만 쓴다 (같은 revision의 pytorch_model.bin은 받지 않는다).
위치: 환경변수 HF_WEIGHTS_DIR, 없으면 저장소의 outputs/weights/ (.gitignore가 뺀다). 모델마다 하위 폴더 <키>/에 파일 이름
  그대로 둔다. 이 폴더를 transformers의 from_pretrained(폴더)에 그대로 준다.
내려받기 (fetch): https://huggingface.co/<저장소>/resolve/<revision>/<파일>을 같은 폴더의 새 임시 파일
  <파일>.partial.<UTC>.<pid>에 받으면서 sha256을 계산하고, 크기와 sha256이 고정 값과 같을 때만 이름을 바꾼다. 이미 있는
  파일은 덮어쓰지 않고 대조만 하며 다르면 멈춘다. 대조에 실패한 임시 파일은 지우지 않고 남긴다 (경로를 알린다). 인증 정보를
  보내지 않는다 (urllib만 쓴다. HF_TOKEN을 읽지 않는다).
확인 (verified_dir, verify): 부를 때마다 모든 파일의 크기와 전체 sha256을 대조한다. 두 모델을 합쳐 약 724 MB이고 이 Mac
  (Apple Silicon, 파일이 페이지 캐시에 있을 때)에서 두 모델 합쳐 0.3초쯤 걸려 학습 시작마다 한 번 해도 무겁지 않다. 확인 표시
  파일(marker)은 두지 않는다 (표시 파일은 가중치가 나중에 바뀌어도 맞다고 할 수 있다). 폴더에 고정 파일과 남은 임시 파일(.partial.) 말고 다른 파일이 있어도
  멈춘다 (예: transformers는 pytorch_model.bin보다 model.safetensors를 먼저 읽으므로 확인하지 않은 파일이 대신 읽힐 수 있다).
학습 코드: load_pretrained(키, 모델 클래스)는 확인한 폴더에서 local_files_only=True, use_kernels=False로만 읽고, 그 전에 이 프로세스에
  HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1을 둔다 (set_offline). 학습 코드는 네트워크를 쓰지 않는다. transformers는
  load_pretrained 안에서 처음 import하며, 이 모듈의 다른 부분은 표준 라이브러리만 쓴다 (scripts/fetch_weights.py).
"""
import hashlib
import json
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ENV_DIR = "HF_WEIGHTS_DIR"
DEFAULT_DIR = REPO / "outputs" / "weights"
URL_FORMAT = "https://huggingface.co/{repo}/resolve/{revision}/{name}"
RECORD_FORMAT = "tone_emotion_hf_weights_v1"
OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
PARTIAL_MARK = ".partial."
CHUNK = 1 << 22
USER_AGENT = "tone-emotion-fetch-weights"


class WeightsError(RuntimeError):
    """가중치 파일이 없거나, 고정 값과 다르거나, 내려받기에 실패했다."""


@dataclass(frozen=True)
class PinnedFile:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class PinnedModel:
    key: str
    repo: str
    revision: str
    files: tuple

    def url(self, name):
        return URL_FORMAT.format(repo=self.repo, revision=self.revision, name=name)


REGISTRY = {
    "wavlm_base_plus": PinnedModel(  # design.md 14.3절
        key="wavlm_base_plus",
        repo="microsoft/wavlm-base-plus",
        revision="4c66d4806a428f2e922ccfa1a962776e232d487b",
        files=(
            PinnedFile("config.json", 2232, "fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4"),
            PinnedFile("preprocessor_config.json", 215,
                       "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2"),
            PinnedFile("pytorch_model.bin", 377617425,
                       "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51"),
        ),
    ),
    "ast_audioset": PinnedModel(  # design.md 14.4절
        key="ast_audioset",
        repo="MIT/ast-finetuned-audioset-10-10-0.4593",
        revision="f826b80d28226b62986cc218e5cec390b1096902",
        files=(
            PinnedFile("config.json", 26763, "a93d525511d77e8ecc933d09674b85099815bbbb417c228a4edd655e252fb9ff"),
            PinnedFile("preprocessor_config.json", 297,
                       "8d04ba5a9c6fca5d39d0de2b1fd05ecf79deb589fbba279728bbebac39934231"),
            PinnedFile("model.safetensors", 346404948,
                       "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d"),
        ),
    ),
}


# ---------- 위치 ----------
def weights_root(root=None):
    """가중치를 두는 최상위 폴더: 인자, 환경변수 HF_WEIGHTS_DIR, 기본 outputs/weights/ 순서."""
    if root is not None:
        return Path(root)
    env = os.environ.get(ENV_DIR)
    return Path(env) if env else DEFAULT_DIR


def get_model(key):
    if isinstance(key, PinnedModel):
        return key
    try:
        return REGISTRY[key]
    except KeyError:
        raise WeightsError(f"모르는 가중치 키 {key!r}. 고정한 키: {', '.join(REGISTRY)}") from None


def model_dir(key, root=None):
    return weights_root(root) / get_model(key).key


# ---------- 대조 ----------
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            b = fp.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_file(path, pinned):
    """파일 하나를 고정 값과 대조한다. (상태, 크기, sha256). 상태는 ok, missing, not_file, size, sha256.
    크기가 다르면 해시하지 않는다 (sha256 자리는 None)."""
    path = Path(path)
    if not path.exists():
        return "missing", None, None
    if not path.is_file():
        return "not_file", None, None
    size = path.stat().st_size
    if size != pinned.size:
        return "size", size, None
    digest = sha256_file(path)
    return ("ok" if digest == pinned.sha256 else "sha256"), size, digest


def describe(status, path, pinned, size, digest):
    if status == "ok":
        return f"{path}: 크기 {size}, sha256 {digest}"
    if status == "missing":
        return f"{path}가 없다"
    if status == "not_file":
        return f"{path}가 파일이 아니다"
    if status == "size":
        return f"{path}의 크기 {size}가 고정 값 {pinned.size}와 다르다"
    return f"{path}의 sha256 {digest}가 고정 값 {pinned.sha256}과 다르다"


def unexpected_entries(model, d):
    """폴더에서 고정 파일과 남은 임시 파일(<고정 파일>.partial.*) 말고 다른 항목의 이름 (정렬)."""
    names = {f.name for f in model.files}
    out = []
    for p in sorted(Path(d).iterdir()):
        if p.name in names:
            continue
        if p.is_file() and any(p.name.startswith(n + PARTIAL_MARK) for n in names):
            continue
        out.append(p.name)
    return out


def verify(key, root=None):
    """모든 파일의 크기와 전체 sha256을 고정 값과 대조하고 기록(dict)을 돌려준다. 하나라도 다르거나 없거나, 폴더에 다른
    파일이 있으면 WeightsError."""
    model = get_model(key)
    d = model_dir(model, root)
    if not d.is_dir():
        raise WeightsError(f"{d}가 없다. 먼저 scripts/fetch_weights.py --only {model.key}로 받는다")
    files = {}
    for pf in model.files:
        status, size, digest = check_file(d / pf.name, pf)
        if status != "ok":
            raise WeightsError(describe(status, d / pf.name, pf, size, digest))
        files[pf.name] = {"size": size, "sha256": digest}
    extra = unexpected_entries(model, d)
    if extra:
        raise WeightsError(f"{d}에 고정하지 않은 항목이 있다: {', '.join(extra)}. 확인하지 않은 파일이 대신 읽힐 수 있어 멈춘다")
    return {"key": model.key, "repo": model.repo, "revision": model.revision, "dir": str(d.resolve()), "files": files}


def verified_dir(key, root=None):
    """확인한(verify) 모델 폴더의 절대 경로. transformers의 from_pretrained(폴더, local_files_only=True)에 준다."""
    return Path(verify(key, root)["dir"])


# ---------- 내려받기 ----------
def _utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _default_opener(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(req, timeout=60)  # noqa: S310 (https만. 아래에서 최종 주소를 확인한다)


def download_file(model, pinned, d, opener=None, log=print):
    """pinned 파일을 d/<이름>으로 받는다. 이미 있으면 대조만 하고 다르면 WeightsError (덮어쓰지 않는다)."""
    dst = d / pinned.name
    if dst.exists():
        status, size, digest = check_file(dst, pinned)
        if status != "ok":
            raise WeightsError(describe(status, dst, pinned, size, digest) + ". 덮어쓰지 않는다")
        log(f"이미 있고 같다: {model.key}/{pinned.name} sha256 {digest}")
        return digest
    url = model.url(pinned.name)
    part = d / f"{pinned.name}{PARTIAL_MARK}{_utc_stamp()}.{os.getpid()}"
    log(f"내려받는다: {url} -> {part.name} ({pinned.size} 바이트)")
    t0 = time.monotonic()
    h = hashlib.sha256()
    n = 0
    with (opener or _default_opener)(url) as resp:
        final = resp.geturl() if hasattr(resp, "geturl") else url
        if not str(final).startswith("https://"):
            raise WeightsError(f"{url}이 https가 아닌 주소로 넘어갔다. 받지 않는다")
        length = resp.headers.get("Content-Length") if getattr(resp, "headers", None) is not None else None
        if length is not None and str(length).isdigit() and int(length) != pinned.size:
            raise WeightsError(f"{url}의 Content-Length {length}가 고정 크기 {pinned.size}와 다르다. 받지 않는다")
        with open(part, "xb") as out:
            next_mark = 0.1
            while True:
                b = resp.read(CHUNK)
                if not b:
                    break
                n += len(b)
                if n > pinned.size:
                    raise WeightsError(f"{url}이 고정 크기 {pinned.size}보다 길다. 임시 파일 {part}를 남겼다")
                h.update(b)
                out.write(b)
                if pinned.size >= 50 * CHUNK and n >= next_mark * pinned.size:
                    log(f"  {pinned.name}: {n * 100 // pinned.size}% ({n} 바이트, {time.monotonic() - t0:.0f}초)")
                    next_mark += 0.1
            out.flush()
            os.fsync(out.fileno())
    digest = h.hexdigest()
    if n != pinned.size:
        raise WeightsError(f"받은 크기 {n}가 고정 값 {pinned.size}와 다르다. 임시 파일 {part}를 남겼다")
    if digest != pinned.sha256:
        raise WeightsError(f"받은 파일의 sha256 {digest}가 고정 값 {pinned.sha256}과 다르다. 임시 파일 {part}를 남겼다")
    if dst.exists():
        raise WeightsError(f"{dst}가 받는 도중 생겼다. 덮어쓰지 않는다. 임시 파일 {part}를 남겼다")
    os.rename(part, dst)
    log(f"받았다: {model.key}/{pinned.name} 크기 {n}, sha256 {digest} ({time.monotonic() - t0:.1f}초)")
    return digest


def fetch(key, root=None, opener=None, log=print):
    """없는 파일만 받고 모두 대조한 뒤 기록을 돌려준다 (verify와 같은 형식)."""
    model = get_model(key)
    d = model_dir(model, root)
    d.mkdir(parents=True, exist_ok=True)
    for pf in model.files:
        download_file(model, pf, d, opener=opener, log=log)
    return verify(model, root)


# ---------- 학습 코드 (네트워크 없음) ----------
def set_offline():
    """이 프로세스에서 Hugging Face 라이브러리가 네트워크를 쓰지 않게 한다. transformers를 import하기 전에 부르는 것이 좋다.
    huggingface_hub가 이미 import되었으면 그 상수도 바꾼다 (환경변수는 import 때 읽기 때문이다)."""
    for k in OFFLINE_ENV:
        os.environ[k] = "1"
    hub = sys.modules.get("huggingface_hub.constants")
    if hub is not None and hasattr(hub, "HF_HUB_OFFLINE"):
        hub.HF_HUB_OFFLINE = True


def load_pretrained(key, model_cls, root=None, **kwargs):
    """확인한 폴더에서 model_cls.from_pretrained(폴더, local_files_only=True, use_kernels=False, **kwargs). 네트워크를 쓰지 않는다.
    use_kernels=False: transformers 5는 use_kernels 기본값이 켜짐이라 kernels 패키지가 있으면 GPU에서 model.train() 때
    kernels-community 커널을 받으려 한다. 고정하지 않은 외부 코드를 받지 않고 CPU에서 시험한 PyTorch 연산 그대로 학습하려고 끈다."""
    set_offline()
    if "local_files_only" in kwargs and kwargs["local_files_only"] is not True:
        raise WeightsError("local_files_only는 True만 받는다")
    if "use_kernels" in kwargs and kwargs["use_kernels"] is not False:
        raise ValueError("use_kernels는 False만 받는다 (Hub 커널을 쓰지 않는다)")
    kwargs["local_files_only"] = True
    kwargs["use_kernels"] = False
    d = verified_dir(key, root)
    return model_cls.from_pretrained(str(d), **kwargs)


def record_json(records, root=None):
    """scripts/fetch_weights.py --json과 setup.sh의 환경 기록에 남기는 JSON 문자열."""
    return json.dumps({"format": RECORD_FORMAT, "root": str(weights_root(root).resolve()),
                       "models": {r["key"]: r for r in records}}, ensure_ascii=False, sort_keys=True)
