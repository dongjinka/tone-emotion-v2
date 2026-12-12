"""MELD test 보조 평가의 입력 (docs/design.md 8절). 평가 목록 읽기, 캐시 위치, 모델 입력 Dataset.

기준: docs/design.md 8절 (MELD test 보조 평가), 9절 (누수 방지).
CREMA-D에서 학습한 모델을 fine-tuning 없이 MELD test에 적용한다. MELD로는 학습하거나 무엇을 고르지 않는다.
MELD train과 dev는 이 모듈이 열지 않는다.

평가 목록: scripts/build_meld_list.py가 만들어 고정한 설정의 evaluation.meld_list (meta는 evaluation.meld_meta).
  목록 파일의 sha256이 meta의 outputs_sha256과 같아야 읽는다.
캐시: scripts/build_meld_cache.py가 CREMA-D와 같은 전처리 설정으로 만든 정규화 전 log-mel. 캐시 meta의 manifest_sha256
  자리에 평가 목록의 sha256이 들어 있다 (src.audio_features.LogMelCache가 대조한다).
정규화: 모델이 학습한 fold의 train 통계(NormStats)를 그대로 쓴다. MELD 자체의 통계는 계산하지 않는다.
  캐시 index의 clip별 값(build_cache가 늘 쓰는 감사용 값)도 읽지 않는다.
  설정의 normalization.level이 utterance_mean(E3-L)이면 학습과 같이 clip의 바닥값이 아닌 bin 평균을 먼저 뺀다
  (src/level_norm.py). RAVDESS(scripts/eval_ravdess.py)도 이 Dataset을 쓴다.
"""
import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.audio_features import CacheMismatchError
from src.config import repo_path, sha256_file
from src.dataset import make_input
from src.level_norm import input_transform

MELD_LIST_COLUMNS = ("clip_id", "wav_path", "dialogue_id", "utterance_id", "meld_speaker", "meld_emotion", "label_id",
                     "n_samples", "duration_sec")


def meld_cache_dir(cfg):
    """MELD 캐시 위치. 환경변수(evaluation.meld_cache_dir_env)가 있으면 그 값, 없으면 저장소 기준 evaluation.meld_cache_dir."""
    ev = cfg["evaluation"]
    env = os.environ.get(ev["meld_cache_dir_env"])
    return Path(env).resolve() if env else repo_path(ev["meld_cache_dir"]).resolve()


def check_meld_length(cfg):
    """evaluation.meld_max_seconds가 audio.max_samples와 같은 길이인지 (모델 입력 프레임 수가 CREMA-D와 같게). 샘플 수."""
    n = round(cfg["evaluation"]["meld_max_seconds"] * cfg["audio"]["sample_rate"])
    if n != cfg["audio"]["max_samples"]:
        raise ValueError(f"evaluation.meld_max_seconds({cfg['evaluation']['meld_max_seconds']}초 = {n} 샘플)가 "
                         f"audio.max_samples {cfg['audio']['max_samples']}와 다르다. 모델 입력 길이가 달라진다")
    return n


@dataclass(frozen=True)
class MeldList:
    path: Path
    sha256: str
    clip_ids: tuple
    wav_path: tuple
    label: tuple
    dialogue_id: tuple
    meld_speaker: tuple
    meta: dict

    def __len__(self):
        return len(self.clip_ids)


def load_meld_list(cfg, path=None, meta_path=None):
    """MELD test 평가 목록. 목록 sha256이 meta의 값과 다르거나 열, 개수, 라벨이 맞지 않으면 ValueError."""
    ev = cfg["evaluation"]
    path = Path(path) if path is not None else repo_path(ev["meld_list"])
    meta_path = Path(meta_path) if meta_path is not None else repo_path(ev["meld_meta"])
    sha = sha256_file(path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    want = meta.get("outputs_sha256", {}).get(path.name)
    if want != sha:
        raise ValueError(f"{path.name}: sha256 {sha}가 {meta_path.name}의 값 {want}와 다르다")
    with open(path, encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        if tuple(reader.fieldnames or ()) != MELD_LIST_COLUMNS:
            raise ValueError(f"{path.name}: 열 {reader.fieldnames}가 {list(MELD_LIST_COLUMNS)}와 다르다")
        rows = list(reader)
    ids = tuple(r["clip_id"] for r in rows)
    n_classes = cfg["labels"]["num_classes"]
    labels = tuple(int(r["label_id"]) for r in rows)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: clip_id가 비었거나 중복이 있다")
    if any(not 0 <= y < n_classes for y in labels):
        raise ValueError(f"{path.name}: label_id가 0~{n_classes - 1} 밖이다")
    if meta.get("counts", {}).get("final") != len(ids):
        raise ValueError(f"{path.name}: {len(ids)}행이 meta의 개수 {meta.get('counts', {}).get('final')}와 다르다")
    return MeldList(path=path, sha256=sha, clip_ids=ids, wav_path=tuple(r["wav_path"] for r in rows), label=labels,
                    dialogue_id=tuple(int(r["dialogue_id"]) for r in rows),
                    meld_speaker=tuple(r["meld_speaker"] for r in rows), meta=meta)


class MeldLogMelDataset(Dataset):
    """MELD 평가 목록 전체. 항목: x [1, n_mels, n_frames] float32, n_real, label (int64), clip_id. 화자 정보와 soft label은
    넣지 않는다.

    stats는 이 데이터를 예측할 모델이 학습한 fold(fold_id)의 train 통계다. fold가 다르거나, 전처리 설정이 캐시와 다르거나,
    train 일부로만 계산한 통계면 예외를 낸다. cache는 MELD 평가 목록의 sha256으로, 데이터 sha256을 확인하고 연 것이어야 한다.
    """

    def __init__(self, cfg, meld_list, cache, stats, fold_id):
        if stats.fold_id != fold_id:
            raise ValueError(f"통계의 fold {stats.fold_id}가 모델의 fold {fold_id}와 다르다")
        if not stats.complete:
            raise ValueError(f"fold {fold_id} 통계가 train clip 일부로만 계산되었다 (시험용 캐시)")
        if stats.feature_config_sha256 != cache.feature_config_sha256:
            raise CacheMismatchError("CREMA-D 통계와 MELD 캐시의 전처리 설정 해시가 다르다")
        if cache.manifest_sha256 != meld_list.sha256:
            raise CacheMismatchError("MELD 캐시가 이 평가 목록으로 만든 것이 아니다")
        if not cache.data_verified:
            raise CacheMismatchError("MELD 캐시 데이터 sha256을 확인하지 않았다. verify_data=True로 연 캐시만 쓴다")
        if tuple(cache.clip_ids) != meld_list.clip_ids:
            raise CacheMismatchError("MELD 캐시의 clip 목록이 평가 목록과 다르다")
        self.fold_id, self.cache, self.stats = fold_id, cache, stats
        self.clip_ids = list(meld_list.clip_ids)
        self.labels = list(meld_list.label)
        f, nz = cfg["features"], cfg["normalization"]
        self.n_frames, self.pad_value = f["n_frames"], nz["pad_value"]
        self.level = input_transform(cfg, stats)  # E3-L 발화 단위 음량 정규화 (src/level_norm.py). v2는 None

    def __len__(self):
        return len(self.clip_ids)

    def __getitem__(self, i):
        c = self.clip_ids[i]
        raw = self.cache.get(c)
        x = make_input(raw if self.level is None else self.level(raw), self.stats.mean, self.stats.std, self.n_frames,
                       self.pad_value)
        return {"x": x, "n_real": raw.shape[1], "label": torch.tensor(self.labels[i], dtype=torch.long), "clip_id": c}


__all__ = ["MELD_LIST_COLUMNS", "MeldList", "MeldLogMelDataset", "check_meld_length", "load_meld_list",
           "meld_cache_dir"]
