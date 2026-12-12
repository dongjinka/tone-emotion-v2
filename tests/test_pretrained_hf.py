"""E3 사전학습 가중치의 고정과 확인: src/pretrained_hf.py, scripts/fetch_weights.py (docs/design.md 14.3절, 14.4절).

네트워크를 쓰지 않는다 (urllib.request.urlopen을 막는다). 작은 가짜 모델 파일을 임시 HF_WEIGHTS_DIR에 두고 대조, 덮어쓰기
금지, 가짜 opener로 내려받기, load_pretrained의 오프라인 읽기와 Hub 커널 끄기, --check 종료 코드를 본다. 실제 가중치 파일은
Hub 커널 테스트(test_real_load_never_uses_hub_kernels)에서만 읽으며 고정 폴더가 없거나 다르면 skip한다.
"""
import hashlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import urllib.request

import pytest

from src import pretrained_hf as P
from src.config import REPO

WAVLM_REV = "4c66d4806a428f2e922ccfa1a962776e232d487b"
AST_REV = "f826b80d28226b62986cc218e5cec390b1096902"
CONTENTS = {"config.json": b'{"model_type": "fake"}\n', "preprocessor_config.json": b'{"sampling_rate": 16000}\n',
            "model.safetensors": bytes(range(256)) * 9}
SECRET_VALUE = "hf_should-never-be-printed-123"


def sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*a, **k):
        raise RuntimeError("테스트에서 네트워크를 쓰려 했다")

    monkeypatch.setattr(urllib.request, "urlopen", deny)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """가짜 모델 하나만 든 REGISTRY와 임시 HF_WEIGHTS_DIR. (모델, 최상위 폴더)."""
    model = P.PinnedModel(key="fake", repo="org/fake-model", revision="0123456789abcdef" * 2 + "01234567",
                          files=tuple(P.PinnedFile(n, len(b), sha(b)) for n, b in CONTENTS.items()))
    root = tmp_path / "weights"
    monkeypatch.setattr(P, "REGISTRY", {"fake": model})
    monkeypatch.setenv(P.ENV_DIR, str(root))
    return model, root


def put(root, model, contents=CONTENTS):
    d = root / model.key
    d.mkdir(parents=True, exist_ok=True)
    for n, b in contents.items():
        (d / n).write_bytes(b)
    return d


class FakeResp:
    def __init__(self, data, url, length=None):
        self._b = io.BytesIO(data)
        self._url = url
        self.headers = {"Content-Length": str(len(data) if length is None else length)}

    def read(self, n=-1):
        return self._b.read(n)

    def geturl(self):
        return self._url

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener_for(model, contents=CONTENTS, calls=None, final=None, length=None):
    by_url = {model.url(n): b for n, b in contents.items()}

    def opener(url):
        if calls is not None:
            calls.append(url)
        return FakeResp(by_url[url], final or url, length)

    return opener


def dir_state(d):
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


# ---------- 고정 값 ----------
def test_registry_values_are_well_formed_and_pinned():
    assert list(P.REGISTRY) == ["wavlm_base_plus", "ast_audioset"]
    for key, m in P.REGISTRY.items():
        assert m.key == key and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", m.repo)
        assert re.fullmatch(r"[0-9a-f]{40}", m.revision), key
        assert [f.name for f in m.files][:2] == ["config.json", "preprocessor_config.json"] and len(m.files) == 3
        for f in m.files:
            assert re.fullmatch(r"[0-9a-f]{64}", f.sha256), (key, f.name)
            assert type(f.size) is int and f.size > 0
        assert m.url("config.json") == f"https://huggingface.co/{m.repo}/resolve/{m.revision}/config.json"
    w, a = P.REGISTRY["wavlm_base_plus"], P.REGISTRY["ast_audioset"]
    assert (w.repo, w.revision) == ("microsoft/wavlm-base-plus", WAVLM_REV)
    assert w.files[2] == P.PinnedFile("pytorch_model.bin", 377617425,
                                      "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51")
    assert (a.repo, a.revision) == ("MIT/ast-finetuned-audioset-10-10-0.4593", AST_REV)
    assert a.files[2] == P.PinnedFile("model.safetensors", 346404948,
                                      "ae0c1e2ad4e1381d851fa9bf298ba13ebc9c5a914cdee2dbe427a6583869924d")
    assert "pytorch_model.bin" not in [f.name for f in a.files]  # AST는 safetensors만 쓴다 (design.md 14.4절)


def test_registry_matches_design_doc():
    """design.md 14.3절, 14.4절의 저장소, revision, 가중치 파일 이름과 sha256이 REGISTRY와 같다."""
    text = (REPO / "docs" / "design.md").read_text(encoding="utf-8")
    sec = {"wavlm_base_plus": text[text.index("### 14.3"):text.index("### 14.4")],
           "ast_audioset": text[text.index("### 14.4"):text.index("### 14.5")]}
    for key, m in P.REGISTRY.items():
        w = m.files[2]
        assert f"`{m.repo}`" in sec[key] and f"`{m.revision}`" in sec[key], key
        assert f"`{w.name}` sha256 `{w.sha256}`" in sec[key], key


def test_default_location_and_gitignore(monkeypatch):
    monkeypatch.delenv(P.ENV_DIR, raising=False)
    assert P.weights_root() == REPO / "outputs" / "weights"
    assert P.model_dir("ast_audioset") == REPO / "outputs" / "weights" / "ast_audioset"
    monkeypatch.setenv(P.ENV_DIR, "/somewhere/hf")
    assert P.model_dir("wavlm_base_plus") == P.Path("/somewhere/hf/wavlm_base_plus")
    r = subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "outputs/weights/wavlm_base_plus/x.bin"])
    assert r.returncode == 0  # 가중치는 커밋하지 않는다
    with pytest.raises(P.WeightsError, match="모르는 가중치 키"):
        P.model_dir("resnet18")


def test_module_imports_no_hf_library():
    """scripts/fetch_weights.py(인스턴스의 setup.sh)는 transformers 없이 돈다. 이 모듈은 표준 라이브러리만 import한다."""
    code = (f"import sys; sys.path.insert(0, {str(REPO)!r}); import src.pretrained_hf; "
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('transformers', 'huggingface_hub', 'torch')))")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "[]"


# ---------- 대조 ----------
def test_verify_passes_on_matching_files(fake):
    model, root = fake
    d = put(root, model)
    rec = P.verify("fake")
    assert rec == {"key": "fake", "repo": model.repo, "revision": model.revision, "dir": str(d.resolve()),
                   "files": {n: {"size": len(b), "sha256": sha(b)} for n, b in CONTENTS.items()}}
    assert P.verified_dir("fake") == d.resolve()
    # 남은 임시 파일(<고정 파일>.partial.*)은 transformers가 읽지 않으므로 허용한다
    (d / "model.safetensors.partial.20261213T000000Z.1").write_bytes(b"half")
    assert P.verify("fake")["files"] == rec["files"]


@pytest.mark.parametrize("case", ["missing", "size", "sha256", "extra_file", "extra_dir", "no_dir"])
def test_verify_fails_loudly(fake, case):
    model, root = fake
    d = put(root, model)
    if case == "missing":
        (d / "preprocessor_config.json").unlink()
        want = "없다"
    elif case == "size":
        (d / "config.json").write_bytes(CONTENTS["config.json"] + b" ")
        want = "크기"
    elif case == "sha256":
        b = bytearray(CONTENTS["model.safetensors"])
        b[100] ^= 1
        (d / "model.safetensors").write_bytes(bytes(b))
        want = "sha256"
    elif case == "extra_file":
        (d / "pytorch_model.bin").write_bytes(b"unverified")  # 확인하지 않은 가중치가 대신 읽힐 수 있다
        want = "고정하지 않은 항목"
    elif case == "extra_dir":
        (d / "sub").mkdir()
        want = "고정하지 않은 항목"
    else:
        model = P.PinnedModel("other", model.repo, model.revision, model.files)  # root/other/가 없다
        want = "fetch_weights.py --only other"
    with pytest.raises(P.WeightsError, match=want):
        P.verify(model)


# ---------- 내려받기 ----------
def test_fetch_downloads_only_missing_and_renames(fake):
    model, root = fake
    d = root / "fake"
    d.mkdir(parents=True)
    (d / "config.json").write_bytes(CONTENTS["config.json"])
    calls, logs = [], []
    rec = P.fetch("fake", opener=opener_for(model, calls=calls), log=logs.append)
    assert calls == [model.url("preprocessor_config.json"), model.url("model.safetensors")]
    assert dir_state(d) == dict(sorted(CONTENTS.items()))  # 임시 파일이 남지 않는다
    assert rec == P.verify("fake")
    assert any("이미 있고 같다: fake/config.json" in s for s in logs)
    # 다시 부르면 아무것도 받지 않는다
    calls.clear()
    P.fetch("fake", opener=opener_for(model, calls=calls), log=logs.append)
    assert calls == []


def test_fetch_never_overwrites_existing_different_file(fake):
    model, root = fake
    d = root / "fake"
    d.mkdir(parents=True)
    (d / "config.json").write_bytes(b'{"model_type": "other"}\n')
    calls = []
    with pytest.raises(P.WeightsError, match="덮어쓰지 않는다"):
        P.fetch("fake", opener=opener_for(model, calls=calls), log=lambda s: None)
    assert calls == [] and (d / "config.json").read_bytes() == b'{"model_type": "other"}\n'


@pytest.mark.parametrize("case", ["sha256", "short", "long", "content_length", "http_redirect"])
def test_fetch_rejects_bad_download_and_keeps_partial(fake, case):
    model, root = fake
    good = CONTENTS["model.safetensors"]
    bad = dict(CONTENTS)
    final, length, want = None, None, None
    if case == "sha256":
        bad["model.safetensors"] = bytes([good[0] ^ 1]) + good[1:]
        want = "sha256"
    elif case == "short":
        bad["model.safetensors"] = good[:-1]
        length = len(good)  # 헤더는 맞는데 본문이 짧다
        want = "받은 크기"
    elif case == "long":
        bad["model.safetensors"] = good + b"x" * (P.CHUNK + 1)
        length = len(good)
        want = "보다 길다"
    elif case == "content_length":
        want = "Content-Length"
        length = len(good) + 1
    else:
        final = "http://example.test/model.safetensors"
        want = "https가 아닌"
    d = put(root, model, {n: b for n, b in CONTENTS.items() if n != "model.safetensors"})
    opener = opener_for(model, bad, final=final, length=length) if case != "content_length" else \
        (lambda url: FakeResp(CONTENTS["model.safetensors"], url, length))
    with pytest.raises(P.WeightsError, match=want):
        P.fetch("fake", opener=opener, log=lambda s: None)
    assert not (d / "model.safetensors").exists()
    # 본문을 받기 시작한 뒤의 실패는 임시 파일을 지우지 않고 남긴다 (헤더와 주소 검사는 파일을 만들기 전이다)
    parts = [p.name for p in d.iterdir() if ".partial." in p.name]
    assert len(parts) == (1 if case in ("sha256", "short", "long") else 0)
    assert all(p.startswith("model.safetensors.partial.") for p in parts)


# ---------- 학습 코드: 오프라인 읽기 ----------
class FakeModelCls:
    calls = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.calls.append((path, kwargs, {k: os.environ.get(k) for k in P.OFFLINE_ENV}))
        return "loaded"


def test_load_pretrained_is_offline_and_verified(fake, monkeypatch):
    model, root = fake
    for k in P.OFFLINE_ENV:
        monkeypatch.delenv(k, raising=False)
    hub = sys.modules.get("huggingface_hub.constants")
    if hub is not None:
        monkeypatch.setattr(hub, "HF_HUB_OFFLINE", hub.HF_HUB_OFFLINE)
    FakeModelCls.calls = []
    with pytest.raises(P.WeightsError):  # 파일이 없으면 from_pretrained를 부르지 않는다
        P.load_pretrained("fake", FakeModelCls)
    assert FakeModelCls.calls == []
    d = put(root, model)
    assert P.load_pretrained("fake", FakeModelCls, max_length=512) == "loaded"
    assert FakeModelCls.calls == [(str(d.resolve()), {"max_length": 512, "local_files_only": True, "use_kernels": False},
                                   {k: "1" for k in P.OFFLINE_ENV})]
    with pytest.raises(P.WeightsError, match="local_files_only"):
        P.load_pretrained("fake", FakeModelCls, local_files_only=False)


@pytest.mark.parametrize("value", [True, None, 1, 0])
def test_load_pretrained_rejects_hub_kernels(fake, value, monkeypatch):
    """use_kernels는 False만 받는다. 다른 값이면 from_pretrained를 부르지 않고 ValueError."""
    model, root = fake
    d = put(root, model)
    for k in P.OFFLINE_ENV:
        monkeypatch.setenv(k, "1")
    FakeModelCls.calls = []
    with pytest.raises(ValueError, match="use_kernels"):
        P.load_pretrained("fake", FakeModelCls, use_kernels=value)
    assert FakeModelCls.calls == []
    assert P.load_pretrained("fake", FakeModelCls, use_kernels=False) == "loaded"
    assert [c[:2] for c in FakeModelCls.calls] == [(str(d.resolve()), {"use_kernels": False, "local_files_only": True})]


@pytest.mark.parametrize("key", ["wavlm_base_plus", "ast_audioset"])
def test_real_load_never_uses_hub_kernels(key, monkeypatch):
    """transformers는 kernels 패키지가 있으면 use_kernels 기본값을 True로 잡고 model.train() 때 Hub 커널로 바꾼다 (GPU에서는
    kernels-community 커널을 받으려 해 오프라인에서 멈췄다). 고정 가중치를 load_pretrained로 읽은 모델은 읽을 때도 train()과
    eval() 뒤에도 use_kernels가 False이고 kernelize를 한 번도 부르지 않는다."""
    try:
        P.verify(key)
    except P.WeightsError as e:
        pytest.skip(f"{key} 가중치 폴더가 없거나 고정 값과 다르다: {e}")
    for k in P.OFFLINE_ENV:
        monkeypatch.setenv(k, "1")
    import transformers
    import transformers.modeling_utils as mu
    hub = sys.modules["huggingface_hub.constants"]
    monkeypatch.setattr(hub, "HF_HUB_OFFLINE", hub.HF_HUB_OFFLINE)

    def deny(*a, **k):
        raise AssertionError("Hub 커널로 바꾸려 했다 (kernelize)")

    monkeypatch.setattr(mu, "kernelize", deny)
    cls = {"wavlm_base_plus": transformers.WavLMModel, "ast_audioset": transformers.ASTModel}[key]
    m = P.load_pretrained(key, cls)
    assert isinstance(m, cls) and m.use_kernels is False and not m.training
    m.train()
    assert m.training and m.use_kernels is False
    m.eval()
    assert not m.training and m.use_kernels is False
    with pytest.raises(ValueError, match="use_kernels"):
        P.load_pretrained(key, cls, use_kernels=True)


# ---------- CLI ----------
@pytest.fixture
def cli():
    spec = importlib.util.spec_from_file_location("fetch_weights_cli", REPO / "scripts" / "fetch_weights.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cli_check_exit_codes(fake, cli, capsys, monkeypatch):
    model, root = fake
    monkeypatch.setenv("HF_TOKEN", SECRET_VALUE)
    assert cli.main(["--check"]) == 1  # 폴더가 없다
    d = put(root, model)
    assert cli.main(["--check"]) == 0
    out = capsys.readouterr().out
    for n, b in CONTENTS.items():
        assert sha(b) in out and f"OK    {d / n}" in out
    (d / "config.json").write_bytes(b"{}")
    assert cli.main(["--check", "--only", "fake"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "고정 값과 다르거나 없는 항목 1개" in out
    (d / "config.json").write_bytes(CONTENTS["config.json"])
    (d / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert cli.main(["--check"]) == 1
    assert "고정하지 않은 항목" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cli.main(["--check", "--only", "nope"])
    assert e.value.code == 2
    assert SECRET_VALUE not in capsys.readouterr().out


def test_cli_check_never_downloads(fake, cli, monkeypatch):
    def deny(url):
        raise AssertionError("--check에서 내려받으려 했다")

    monkeypatch.setattr(P, "_default_opener", deny)
    assert cli.main(["--check"]) == 1
    assert not (fake[1] / "fake").exists()


def test_cli_default_downloads_then_json_record(fake, cli, capsys, monkeypatch):
    model, root = fake
    calls = []
    monkeypatch.setattr(P, "_default_opener", opener_for(model, calls=calls))
    assert cli.main([]) == 0
    assert len(calls) == 3 and dir_state(root / "fake") == dict(sorted(CONTENTS.items()))
    capsys.readouterr()
    assert cli.main(["--check", "--json"]) == 0
    cap = capsys.readouterr()
    (line,) = cap.out.splitlines()  # 표준 출력은 JSON 한 줄뿐이다
    rec = json.loads(line)
    assert rec["format"] == P.RECORD_FORMAT and rec["root"] == str(root.resolve())
    assert rec["models"]["fake"]["files"] == {n: {"size": len(b), "sha256": sha(b)} for n, b in CONTENTS.items()}
    assert "OK" in cap.err
    # 받는 도중 오류: 다른 파일이 고정 값과 다르면 1
    (root / "fake" / "config.json").write_bytes(b"{}")
    assert cli.main([]) == 1
    assert "멈춤" in capsys.readouterr().out
