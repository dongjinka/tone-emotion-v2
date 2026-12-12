"""manifest와 fold 읽기, fold와 역할별 Dataset (docs/design.md 2절, 3절).

데이터는 manifests/의 manifest, fold 파일, soft label 파일만 읽는다. 폴더를 훑어 파일을 모으지 않는다.
hard 라벨은 manifest의 label_id(VoiceVote)만 쓴다. 파일명을 해석하지 않고, 필요 없는 열은 읽지 않는다 (MANIFEST_COLUMNS).
soft target은 manifests/soft_labels.csv에서 읽어 학습과 val에만 넘긴다 (test와 MELD Dataset에는 넘기지 않는다).
Speaker ID는 sampler와 SAC mask용으로 돌려줄 뿐 모델에는 넣지 않는다.

추가 실험 E1 (docs/design.md 13.1). 설정에 e1 절이 있을 때만 load_manifest가 sentence_code 열을 더 읽어 평가 문장의 clip을
held_out으로 표시한다. 학습과 선택이 clip을 고르는 곳은 모두 Manifest.clips_of를 거치므로 (train과 val Dataset, batch plan,
정규화 통계, val 진단 batch) 이 함수 하나가 평가 문장을 뺀다. clip_ids, 화자, 라벨은 manifest 전체 그대로 둔다 (soft label과
캐시, batch plan의 행 번호가 manifest 전체를 기준으로 한다). e1 절이 없으면 held_out은 비어 있고 동작은 v2와 같다.

Dataset의 입력 만들기 (design.md 3절)
  1. 캐시에서 정규화 전 log-mel의 실제 프레임 [n_mels, n_real]을 읽는다.
  2. 그 fold의 train 통계(전역 scalar 평균, 표준편차)로 정규화한다. val과 test에도 train 통계를 쓴다.
     설정의 normalization.level이 utterance_mean(E3-L)이면 그 전에 clip의 바닥값이 아닌 bin 평균을 뺀다 (src/level_norm.py).
  3. 정규화한 뒤 부족한 프레임을 오른쪽에 pad_value(0)로 채워 n_frames(451)로 만든다. 보간하지 않는다.
  4. 1채널 [1, n_mels, n_frames]로 낸다. 3채널로 바꾸는 일(복제나 어댑터)은 모델이 한다 (src/models.py).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.audio_features import CacheMismatchError, LeakageError
from src.config import repo_path, sha256_file
from src.level_norm import input_transform
from src.soft_labels import SoftLabelError

MANIFEST_COLUMNS = ("clip_id", "wav_path", "speaker_id", "label_id")  # 읽는 열은 이것뿐이다
E1_COLUMN = "sentence_code"  # 설정에 e1 절이 있을 때만 더 읽는다
ROLES = ("train", "val", "test")


class ManifestError(KeyError):
    """manifest 밖의 clip이거나 manifest, fold 파일이 규칙에 맞지 않는다."""


def _verify_against_meta(path, meta_path):
    """manifest_meta.json의 outputs_sha256과 파일 sha256을 대조한다. 같으면 sha256을 돌려준다."""
    base = Path(meta_path).resolve().parent
    if not Path(path).resolve().is_relative_to(base):
        raise ManifestError(f"{path}: manifest_meta.json이 있는 {base} 밖의 파일은 대조할 수 없다")
    rel = Path(path).resolve().relative_to(base).as_posix()
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    want = meta["outputs_sha256"].get(rel)
    got = sha256_file(path)
    if want != got:
        raise ManifestError(f"{rel}: sha256 {got}가 manifest_meta.json의 값 {want}와 다르다")
    return got


@dataclass(frozen=True)
class Manifest:
    path: Path
    sha256: str
    clip_ids: tuple
    wav_path: dict
    speaker: dict
    label: dict
    speakers: frozenset
    held_out: frozenset = frozenset()  # E1 평가 문장의 clip (학습과 선택에서 뺀다). e1 절이 없으면 비어 있다
    clip_filter: dict = None           # E1 평가 문장 규칙과 개수 (기록용). e1 절이 없으면 None

    def __contains__(self, clip_id):
        return clip_id in self.speaker

    def __len__(self):
        return len(self.clip_ids)

    def _check(self, clip_id):
        if clip_id not in self.speaker:
            raise ManifestError(f"manifest 밖의 clip: {clip_id}")

    def speaker_of(self, clip_id):
        self._check(clip_id)
        return self.speaker[clip_id]

    def label_of(self, clip_id):
        self._check(clip_id)
        return self.label[clip_id]

    def wav_of(self, clip_id):
        self._check(clip_id)
        return self.wav_path[clip_id]

    def clips_of(self, speakers):
        """화자 집합에 속한 clip_id (manifest 순). held_out(E1 평가 문장) clip은 뺀다."""
        s = set(speakers)
        return [c for c in self.clip_ids if self.speaker[c] in s and c not in self.held_out]

    def held_out_of(self, speakers):
        """화자 집합에 속한 held_out(E1 평가 문장) clip_id (manifest 순). 평가(scripts/eval_e1.py)만 쓴다."""
        s = set(speakers)
        return [c for c in self.clip_ids if self.speaker[c] in s and c in self.held_out]


def e1_held_out(cfg, clip_ids, sentence_codes):
    """설정의 e1 절과 sentence_code 열 -> (held_out clip frozenset, 기록 dict). 규칙과 개수가 설정과 다르면 ManifestError.

    평가 문장은 sentence_code를 알파벳 순으로 정렬한 위치 e1.sentence_positions(0부터)의 코드다.
    """
    e1 = cfg["e1"]
    if any(not c for c in sentence_codes):
        raise ManifestError(f"{E1_COLUMN} 열에 빈 값이 있다")
    codes = sorted(set(sentence_codes))
    pos = list(e1["sentence_positions"])
    if len(codes) != e1["n_sentence_codes"] or any(not 0 <= i < len(codes) for i in pos) or len(set(pos)) != len(pos):
        raise ManifestError(f"문장 코드 {len(codes)}개 (설정 e1.n_sentence_codes {e1['n_sentence_codes']}), 위치 {pos}")
    held_codes = [codes[i] for i in pos]
    if held_codes != list(e1["held_out_codes"]):
        raise ManifestError(f"위치 {pos}의 문장 코드 {held_codes}가 설정 e1.held_out_codes {e1['held_out_codes']}와 다르다")
    held = frozenset(c for c, code in zip(clip_ids, sentence_codes) if code in set(held_codes))
    if len(held) != e1["n_held_out_clips"] or len(clip_ids) - len(held) != e1["n_kept_clips"]:
        raise ManifestError(f"평가 문장 clip {len(held)}개, 나머지 {len(clip_ids) - len(held)}개가 설정 "
                            f"e1.n_held_out_clips {e1['n_held_out_clips']}, n_kept_clips {e1['n_kept_clips']}와 다르다")
    record = {"rule": "manifest의 sentence_code를 알파벳 순으로 정렬해 sentence_positions(0부터)의 코드를 평가 문장으로 "
                      "둔다. 평가 문장 clip은 학습, val, batch plan, 정규화 통계에 넣지 않는다 (docs/design.md 13.1)",
              "sentence_positions": pos, "held_out_codes": held_codes, "sentence_codes_sorted": codes,
              "n_held_out_clips": len(held), "n_kept_clips": len(clip_ids) - len(held)}
    return held, record


def load_manifest(cfg, path=None, verify_meta=True):
    """manifest csv를 읽는다. 기본 경로와 meta 대조는 설정의 data.manifest, data.manifest_meta."""
    path = Path(path) if path is not None else repo_path(cfg["data"]["manifest"])
    sha = _verify_against_meta(path, repo_path(cfg["data"]["manifest_meta"])) if verify_meta else sha256_file(path)
    e1 = cfg.get("e1") is not None
    cols = list(MANIFEST_COLUMNS) + ([E1_COLUMN] if e1 else [])
    df = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False)
    ids = df.clip_id.tolist()
    if not ids or len(ids) != len(set(ids)) or any(not c for c in ids):
        raise ManifestError(f"{path}: clip_id가 비었거나 중복이 있다")
    if any(not s for s in df.speaker_id):
        raise ManifestError(f"{path}: 빈 speaker_id가 있다")
    labels = [int(v) for v in df.label_id]
    n_cls = cfg["labels"]["num_classes"]
    if any(not 0 <= v < n_cls for v in labels):
        raise ManifestError(f"{path}: label_id가 0~{n_cls - 1} 밖에 있다")
    held, record = e1_held_out(cfg, ids, df[E1_COLUMN].tolist()) if e1 else (frozenset(), None)
    return Manifest(path=path, sha256=sha, clip_ids=tuple(ids), wav_path=dict(zip(ids, df.wav_path)),
                    speaker=dict(zip(ids, df.speaker_id)), label=dict(zip(ids, labels)),
                    speakers=frozenset(df.speaker_id), held_out=held, clip_filter=record)


@dataclass(frozen=True)
class Fold:
    fold_id: int
    train: frozenset
    val: frozenset
    test: frozenset
    sha256: str

    def speakers(self, role):
        if role not in ROLES:
            raise ValueError(f"역할은 {ROLES} 가운데 하나다: {role}")
        return getattr(self, role)

    def role_of(self, speaker):
        for r in ROLES:
            if speaker in getattr(self, r):
                return r
        return None


def load_fold(cfg, fold_id, manifest, folds_dir=None, verify_meta=True):
    """fold 파일 하나. train, val, test 화자가 서로 겹치지 않고 합치면 manifest의 화자 전체인지 확인한다."""
    d = Path(folds_dir) if folds_dir is not None else repo_path(cfg["data"]["folds_dir"])
    path = d / cfg["data"]["fold_file"].format(fold_id)
    sha = _verify_against_meta(path, repo_path(cfg["data"]["manifest_meta"])) if verify_meta else sha256_file(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if set(raw) != {"fold_id", *ROLES} or raw["fold_id"] != fold_id:
        raise ManifestError(f"{path}: 키나 fold_id가 규칙과 다르다")
    sets = {}
    for r in ROLES:
        lst = raw[r]
        if not lst or len(lst) != len(set(lst)) or not all(isinstance(s, str) and s for s in lst):
            raise ManifestError(f"{path}: {r} 화자 목록이 비었거나 중복, 형식 오류가 있다")
        sets[r] = frozenset(lst)
    tr, va, te = sets["train"], sets["val"], sets["test"]
    if tr & va or tr & te or va & te:
        raise LeakageError(f"{path}: train, val, test 화자가 겹친다")
    if tr | va | te != manifest.speakers:
        raise ManifestError(f"{path}: 세 역할의 화자 합이 manifest의 화자 {len(manifest.speakers)}명과 다르다")
    return Fold(fold_id=fold_id, train=tr, val=va, test=te, sha256=sha)


def load_folds(cfg, manifest, folds_dir=None, verify_meta=True):
    """fold 전체. 각 화자가 test에 정확히 한 번 들어가는지도 확인한다."""
    folds = [load_fold(cfg, f, manifest, folds_dir, verify_meta) for f in range(cfg["data"]["n_folds"])]
    seen = [s for f in folds for s in f.test]
    if len(seen) != len(set(seen)) or set(seen) != manifest.speakers:
        raise LeakageError("각 화자가 test에 정확히 한 번 들어가지 않는다")
    return folds


def make_input(raw, mean, std, n_frames, pad_value):
    """정규화 전 log-mel [n_mels, n_real] -> 모델 입력 [1, n_mels, n_frames] float32 tensor.

    실제 프레임만 (raw - mean) / std로 정규화한 뒤 오른쪽을 pad_value로 채운다.
    """
    n_mels, n_real = raw.shape
    if not 1 <= n_real <= n_frames:
        raise ValueError(f"실제 프레임 {n_real}가 1~{n_frames} 밖이다")
    out = np.full((n_mels, n_frames), pad_value, dtype=np.float32)
    out[:, :n_real] = ((raw.astype(np.float64) - mean) / std).astype(np.float32)
    return torch.from_numpy(out).unsqueeze(0)


class CremaLogMelDataset(Dataset):
    """fold 하나의 역할(train, val, test) 하나.

    항목: x [1, n_mels, n_frames] float32, n_real (실제 프레임 수), label (int64, VoiceVote), speaker_id (int64, sampler와
    SAC mask용. 모델에 넣지 않는다), clip_id (str). soft_labels(src.soft_labels.SoftLabels)를 주면 soft (float32 [6])도 낸다.
    soft label은 train과 val에만 준다 (test에 주면 LeakageError).
    stats는 compute_norm_stats가 만든 그 fold의 train 통계다. fold가 다르거나 다른 설정, manifest, 캐시 빌드에서 왔으면
    예외를 낸다. cache는 데이터 sha256을 확인하고 연 것(data_verified)이어야 한다.
    clip_ids를 주면 그 clip만 쓴다. manifest 밖이면 ManifestError, 이 역할의 화자가 아니거나 E1 평가 문장(manifest.held_out)
    clip이면 LeakageError. clip_ids가 없으면 manifest.clips_of(이 역할의 화자)이므로 평가 문장 clip은 들어가지 않는다.
    """

    def __init__(self, cfg, fold, role, manifest, cache, stats, clip_ids=None, allow_incomplete_stats=False,
                 soft_labels=None):
        if role not in ROLES:
            raise ValueError(f"역할은 {ROLES} 가운데 하나다: {role}")
        if stats.fold_id != fold.fold_id:
            raise ValueError(f"통계의 fold {stats.fold_id}가 데이터셋의 fold {fold.fold_id}와 다르다")
        if not (stats.feature_config_sha256 == cache.feature_config_sha256
                and stats.manifest_sha256 == cache.manifest_sha256 == manifest.sha256):
            raise CacheMismatchError("통계, 캐시, manifest의 전처리 설정 해시나 manifest sha256이 서로 다르다")
        if not cache.data_verified:
            raise CacheMismatchError("캐시 데이터 sha256을 확인하지 않았다. verify_data=True로 연 캐시만 쓴다")
        if stats.cache_data_sha256 != cache.data_sha256:
            raise CacheMismatchError(f"통계와 캐시가 서로 다른 캐시 빌드에서 왔다 (통계의 캐시 데이터 sha256 "
                                     f"{stats.cache_data_sha256}, 캐시 {cache.data_sha256})")
        if not stats.complete and not allow_incomplete_stats:
            raise ValueError(f"fold {fold.fold_id} 통계가 train clip 일부로만 계산되었다 (시험용 캐시)")
        role_clips = manifest.clips_of(fold.speakers(role))
        if clip_ids is None:
            ids = role_clips
        else:
            ids = list(clip_ids)
            role_set = set(role_clips)
            for c in ids:
                spk = manifest.speaker_of(c)  # manifest 밖이면 ManifestError
                if c in manifest.held_out:
                    raise LeakageError(f"{c}: E1 평가 문장 clip이다. 학습과 선택의 Dataset에 넣지 않는다")
                if c not in role_set:
                    raise LeakageError(f"{c}: 화자 {spk}는 fold {fold.fold_id}의 {fold.role_of(spk)}이지 {role}가 아니다")
        self.fold_id, self.role = fold.fold_id, role
        self.cache, self.stats = cache, stats
        self.clip_ids = list(ids)
        self.labels = [manifest.label_of(c) for c in self.clip_ids]
        self.speaker_ids = [int(manifest.speaker_of(c)) for c in self.clip_ids]
        self.soft = None
        if soft_labels is not None:
            if role == "test":
                raise LeakageError("soft label은 train과 val Dataset에만 준다 (test 화자의 응답 분포를 학습 경로에 넣지 않는다)")
            try:
                self.soft = [torch.from_numpy(soft_labels.of(c).copy()) for c in self.clip_ids]
            except KeyError as e:
                raise SoftLabelError(str(e)) from e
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
        out = {"x": x, "n_real": raw.shape[1], "label": torch.tensor(self.labels[i], dtype=torch.long),
               "speaker_id": torch.tensor(self.speaker_ids[i], dtype=torch.long), "clip_id": c}
        if self.soft is not None:
            out["soft"] = self.soft[i]
        return out
