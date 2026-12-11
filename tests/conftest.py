"""공통 fixture. CPU 스레드 1개, 내려받기 차단, 합성 manifest와 캐시 도우미.

합성 신호만 쓰는 테스트는 항상 돈다. 원본 WAV나 전체 캐시가 필요한 테스트는 없으면 skip한다.
"""
import csv
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.audio_features import CacheWriter, n_stft_frames
from src.config import data_root, feature_config, feature_config_hash, load_config, repo_path, set_cpu_threads
from src.dataset import load_fold, load_manifest
from src.soft_labels import FLOAT_DIGITS as SOFT_DIGITS
from src.soft_labels import columns as soft_columns

set_cpu_threads(1)


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(autouse=True)
def no_download(monkeypatch):
    """사전학습 가중치나 그 밖의 파일을 내려받으려 하면 바로 실패시킨다."""
    import torchvision.models._api as api

    def deny(*a, **k):
        raise RuntimeError("테스트에서 내려받기를 시도했다")

    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", deny)
    monkeypatch.setattr(torch.hub, "download_url_to_file", deny)
    monkeypatch.setattr(api, "load_state_dict_from_url", deny)
    monkeypatch.setattr(api.WeightsEnum, "get_state_dict", deny)


# ---------- 원본 데이터 ----------
@pytest.fixture(scope="session")
def real_manifest(cfg):
    """저장소의 고정 manifest (오디오 없이 읽을 수 있다)."""
    return load_manifest(cfg)


@pytest.fixture(scope="session")
def real_root(cfg, real_manifest):
    """원본 CREMA-D WAV가 있으면 데이터 루트, 없으면 skip."""
    root = data_root(cfg)
    first = root / real_manifest.wav_of(real_manifest.clip_ids[0])
    if not first.is_file():
        pytest.skip(f"원본 데이터가 없다 ({root})")
    return root


@pytest.fixture(scope="session")
def manifest_durations(cfg):
    """테스트에서 고를 clip을 찾는 데만 쓰는 duration_sec (src 코드는 이 열을 읽지 않는다)."""
    df = pd.read_csv(repo_path(cfg["data"]["manifest"]), usecols=["clip_id", "duration_sec"], dtype={"clip_id": str})
    return dict(zip(df.clip_id, df.duration_sec))


# ---------- 합성 캐시 ----------
def write_array_cache(out_dir, cfg, manifest_sha256, items, partial=False):
    """items: [(clip_id, [n_mels, n_real] float32)]. WAV 없이 캐시 형식 그대로 쓴다."""
    hop = cfg["features"]["hop_length"]
    total = sum(a.shape[1] for _, a in items)
    w = CacheWriter(out_dir, cfg["features"]["n_mels"], total)
    for cid, a in items:
        n_real = a.shape[1]
        n_used = max(1, (n_real - 1) * hop)  # n_used // hop + 1 = n_real
        assert n_stft_frames(n_used, hop) == n_real
        w.add(cid, a, n_used, n_used, False, "0" * 64, hop)
    return w.finish({"feature_config": feature_config(cfg), "feature_config_sha256": feature_config_hash(cfg),
                     "manifest_sha256": manifest_sha256,
                     "selection": {"limit": None, "partial": partial, "rule": "테스트용 합성 캐시"}})


def write_soft_labels(path, cfg, clip_labels, n_votes=10, majority=7):
    """clip_labels: [(clip_id, label_id)]. label_id에 majority표, 나머지 표를 다음 감정부터 하나씩 나눈 soft label 파일."""
    codes = list(cfg["labels"]["codes"])
    k = len(codes)
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(soft_columns(codes))
        for cid, lab in clip_labels:
            votes = [0] * k
            votes[int(lab)] = majority
            for j in range(n_votes - majority):
                votes[(int(lab) + 1 + j) % k] += 1
            w.writerow([cid, n_votes, *(f"{v / n_votes:.{SOFT_DIGITS}f}" for v in votes)])
    return path


class SynthWorld:
    """화자 6명, 화자마다 clip 6개인 합성 manifest와 fold 2개, soft label 파일, 정규화 전 log-mel 캐시.

    fold 0: train 9001 9002 9003, val 9004, test 9005 9006
    fold 1: train 9004 9005 9006, val 9001, test 9002 9003
    n_real은 1부터 451(패딩 없음)까지 섞는다. 화자마다 평균과 분산이 다르다.
    soft label은 clip마다 응답 SOFT_VOTES개 가운데 label_id에 SOFT_MAJORITY개, 나머지를 다음 감정들에 하나씩 나눈다.
    """
    SPEAKERS = ("9001", "9002", "9003", "9004", "9005", "9006")
    FOLDS = {0: (("9001", "9002", "9003"), ("9004",), ("9005", "9006")),
             1: (("9004", "9005", "9006"), ("9001",), ("9002", "9003"))}
    N_REAL = (1, 37, 200, 449, 450, 451)
    SOFT_VOTES = 10
    SOFT_MAJORITY = 7

    def __init__(self, root, cfg, seed=0):
        self.root, self.cfg = root, cfg
        rng = np.random.default_rng(seed)
        n_mels = cfg["features"]["n_mels"]
        rows, self.arrays = [], {}
        for si, s in enumerate(self.SPEAKERS):
            for j, n in enumerate(self.N_REAL):
                cid = f"{s}_SYN_{j:02d}"
                a = (rng.normal(-30.0 + 5 * si, 10.0 + si, size=(n_mels, n))).astype(np.float32)
                self.arrays[cid] = a
                rows.append([cid, f"SYN/{cid}.wav", s, "X", "0.5", (si + j) % 6, "1.0", "SYN", "XXX"])
        self.manifest_path = root / "manifest.csv"
        with open(self.manifest_path, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(["clip_id", "wav_path", "speaker_id", "voice_vote", "agreement", "label_id", "duration_sec",
                        "sentence_code", "intended_emotion_code"])
            w.writerows(rows)
        self.folds_dir = root / "folds"
        self.folds_dir.mkdir()
        for f, (tr, va, te) in self.FOLDS.items():
            (self.folds_dir / f"fold_{f}.json").write_text(
                json.dumps({"fold_id": f, "train": list(tr), "val": list(va), "test": list(te)}), encoding="utf-8")
        self.soft_labels_path = root / "soft_labels.csv"
        write_soft_labels(self.soft_labels_path, cfg, [(r[0], r[5]) for r in rows], self.SOFT_VOTES, self.SOFT_MAJORITY)
        self.manifest = load_manifest(cfg, path=self.manifest_path, verify_meta=False)
        self.folds = {f: load_fold(cfg, f, self.manifest, folds_dir=self.folds_dir, verify_meta=False)
                      for f in self.FOLDS}
        self.cache_dir = root / "cache"
        write_array_cache(self.cache_dir, cfg, self.manifest.sha256, [(c, self.arrays[c]) for c in self.manifest.clip_ids])

    def clips(self, fold_id, role):
        return self.manifest.clips_of(self.folds[fold_id].speakers(role))


@pytest.fixture
def world(tmp_path, cfg):
    return SynthWorld(tmp_path, cfg)


@pytest.fixture(scope="session")
def array_cache():
    """write_array_cache 함수 (다른 테스트 모듈에서 합성 캐시를 쓸 때)."""
    return write_array_cache
