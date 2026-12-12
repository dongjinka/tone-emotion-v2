"""E3-W 파형 입력 (docs/design.md 14.3절): 파형 캐시와 Dataset.

캐시 (scripts/build_wave_cache.py가 만든다. log-mel 캐시와 같은 원본 읽기 함수를 쓴다)
  wave.npy   int16 little endian 1차원 배열. clip마다 앞에서부터 audio.max_samples까지의 실제 샘플만 이어 붙인다 (패딩 없음).
  index.csv  clip_id, start, n_used, n_samples, truncated, wav_sha256. clip은 wave.npy의 [start, start + n_used)이다.
  meta.json  cache_format, audio 설정과 그 sha256, manifest_sha256(목록 파일의 sha256), data_sha256, index_sha256, selection 등.
  값은 log-mel 캐시가 읽은 float32 파형(int16 / audio.int16_scale)을 int16으로 되돌린 것이다. 되돌림이 정확한지 clip마다
  확인한다 (to_int16). 읽을 때 int16 / audio.int16_scale로 log-mel 캐시가 쓴 것과 같은 float32 파형을 만든다.
  같은 입력이면 세 파일이 바이트 단위로 같다. 이미 있으면 덮어쓰지 않는다.
Dataset 항목: x [audio.max_samples] float32 (실제 샘플 뒤를 input.pad_value(0)로 채움), n_real(실제 샘플 수), label, clip_id.
  CREMA-D는 speaker_id(sampler와 SAC mask용. 모델에 넣지 않는다)와 soft(train, val)도 낸다. 파형은 정규화하지 않는다
  (preprocessor do_normalize false). 모델은 x[:n_real]만 쓴다 (src/models_wavlm.py). 고정 길이로 채우는 것은 기본
  collate로 batch를 만들기 위해서이며 모델 계산에 들어가지 않는다.
정규화 통계는 없다. 누수 검사는 log-mel Dataset(src/dataset.py)과 같다.
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.audio_features import CacheMismatchError, LeakageError
from src.config import canonical_json, json_bytes, repo_path, sha256_bytes, sha256_file
from src.dataset import ROLES
from src.soft_labels import SoftLabelError

WAVE_CACHE_FORMAT = "waveform_int16_real_samples_v1"
DATA_FILE, INDEX_FILE, META_FILE = "wave.npy", "index.csv", "meta.json"
CACHE_FILES = (DATA_FILE, INDEX_FILE, META_FILE)
INDEX_COLUMNS = ("clip_id", "start", "n_used", "n_samples", "truncated", "wav_sha256")
INT16_MIN, INT16_MAX = -32768, 32767


def audio_config_hash(cfg):
    """파형 캐시 내용을 정하는 설정(audio 절)의 sha256."""
    return sha256_bytes(canonical_json(dict(cfg["audio"])))


def ravdess_wave_cache_dir(cfg):
    """RAVDESS 파형 캐시 위치. 환경변수(input.ravdess_cache_dir_env)가 있으면 그 값, 없으면 저장소 기준 input.ravdess_cache_dir."""
    inp = cfg["input"]
    env = os.environ.get(inp["ravdess_cache_dir_env"])
    return Path(env).resolve() if env else repo_path(inp["ravdess_cache_dir"]).resolve()


def to_int16(y, scale):
    """float32 파형(int16 / scale) -> int16. 정확히 되돌릴 수 없으면(범위 밖, 다시 나눈 값이 다름) ValueError."""
    y = np.asarray(y)
    if y.dtype != np.float32 or y.ndim != 1:
        raise ValueError(f"파형은 1차원 float32여야 한다: {y.dtype} {y.shape}")
    q = np.rint(y.astype(np.float64) * float(scale))
    if q.size and (q.min() < INT16_MIN or q.max() > INT16_MAX):
        raise ValueError("int16 범위를 넘는 값이 있다")
    out = q.astype("<i2")
    if not np.array_equal(out.astype(np.float32) / np.float32(scale), y):
        raise ValueError("int16 / scale로 정확히 되돌릴 수 없는 값이 있다")
    return out


def pad_wave(y, max_samples, pad_value):
    """float32 파형 [n] (1 <= n <= max_samples) -> [max_samples] float32 tensor (오른쪽을 pad_value로)."""
    n = len(y)
    if not 1 <= n <= max_samples:
        raise ValueError(f"실제 샘플 {n}가 1~{max_samples} 밖이다")
    out = np.full(max_samples, pad_value, dtype=np.float32)
    out[:n] = y
    return torch.from_numpy(out)


# ---------- 캐시 쓰기 ----------
class WaveCacheWriter:
    """clip을 순서대로 받아 wave.npy에 이어 쓴다. 임시 파일에 쓰고 finish에서 이름을 바꾼다. 있는 캐시는 덮어쓰지 않는다."""

    def __init__(self, out_dir, total_samples, scale):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        present = [n for n in CACHE_FILES if (self.out / n).exists()]
        if present:
            raise FileExistsError(f"{self.out}에 이미 캐시 파일이 있다 {present}. 덮어쓰지 않는다")
        self.total, self.scale = int(total_samples), float(scale)
        self.tmp = {n: self.out / (n + ".tmp") for n in CACHE_FILES}
        buf = io.BytesIO()
        np.lib.format.write_array_header_1_0(buf, {"descr": "<i2", "fortran_order": False, "shape": (self.total,)})
        self.header_len = len(buf.getvalue())
        self.fp = open(self.tmp[DATA_FILE], "xb")
        self.h = hashlib.sha256()
        self._write(buf.getvalue())
        self.rows, self.pos = [], 0

    def _write(self, b):
        self.fp.write(b)
        self.h.update(b)

    def add(self, clip_id, used, n_samples, truncated, wav_sha256):
        """used: 앞에서부터 자른 float32 파형 [n_used] (int16 / scale). int16으로 정확히 되돌려 쓴다."""
        q = to_int16(used, self.scale)
        n = len(q)
        if n < 1:
            raise ValueError(f"{clip_id}: 샘플이 없다")
        if self.pos + n > self.total:
            raise ValueError(f"{clip_id}: 예정한 전체 샘플 수 {self.total}를 넘는다")
        self._write(q.tobytes())
        self.rows.append([clip_id, self.pos, n, int(n_samples), int(bool(truncated)), wav_sha256])
        self.pos += n

    def abort(self):
        self.fp.close()
        for p in self.tmp.values():
            p.unlink(missing_ok=True)

    def finish(self, meta_fields):
        """파일을 닫고 sha256과 개수를 meta에 넣어 쓴 뒤 이름을 바꾼다. meta dict를 돌려준다."""
        self.fp.close()
        if self.pos != self.total:
            self.abort()
            raise RuntimeError(f"쓴 샘플 {self.pos}가 예정 {self.total}와 다르다")
        size = self.tmp[DATA_FILE].stat().st_size
        if size != self.header_len + 2 * self.total:
            self.abort()
            raise RuntimeError(f"{DATA_FILE} 크기 {size}가 예상과 다르다")
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(INDEX_COLUMNS)
        w.writerows(self.rows)
        index_bytes = buf.getvalue().encode("utf-8")
        self.tmp[INDEX_FILE].write_bytes(index_bytes)
        n_used = [r[2] for r in self.rows]
        meta = {
            "note": "파형 캐시 (실제 샘플만, int16). scripts/build_wave_cache.py가 만든다. 시각과 경로는 넣지 않는다",
            "cache_format": WAVE_CACHE_FORMAT,
            "layout": f"{DATA_FILE}: [전체 실제 샘플 수] int16 little endian. clip은 {INDEX_FILE}의 [start, start + n_used)"
                      "이며 float32 파형은 int16 / audio.int16_scale. 색인은 처리 순서(목록 순)",
            **meta_fields,
            "files": {"data": DATA_FILE, "index": INDEX_FILE},
            "data_sha256": self.h.hexdigest(),
            "index_sha256": sha256_bytes(index_bytes),
            "n_clips": len(self.rows),
            "n_samples_total": self.total,
            "n_truncated": sum(r[4] for r in self.rows),
            "n_used_max": max(n_used),
            "n_used_min": min(n_used),
        }
        self.tmp[META_FILE].write_bytes(json_bytes(meta))
        for n in CACHE_FILES:
            os.replace(self.tmp[n], self.out / n)
        return meta


# ---------- 캐시 읽기 ----------
class WaveRow(NamedTuple):
    clip_id: str
    start: int
    n_used: int
    n_samples: int
    truncated: bool
    wav_sha256: str


class WaveCache:
    """파형 캐시 읽기. get(clip_id) -> float32 [n_used] (int16 / audio.int16_scale, 복사본).

    audio 설정 sha256(feature_config_sha256 자리에도 같은 값), manifest(목록) sha256, 색인 sha256을 대조한다.
    data_verified는 verify_data=True로 열어 wave.npy의 sha256이 meta와 같았을 때만 True다.
    partial은 meta.selection.partial (--limit, --clips로 만든 시험용 캐시)이다.
    """

    def __init__(self, cache_dir, cfg, manifest_sha256, verify_data=True):
        self.dir = Path(cache_dir)
        meta_path = self.dir / META_FILE
        if not meta_path.is_file():
            raise FileNotFoundError(f"파형 캐시 meta가 없다: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        a = cfg["audio"]
        want = audio_config_hash(cfg)
        problems = []
        if self.meta.get("cache_format") != WAVE_CACHE_FORMAT:
            problems.append(f"cache_format {self.meta.get('cache_format')} != {WAVE_CACHE_FORMAT}")
        if self.meta.get("audio_config_sha256") != want:
            problems.append("audio 설정 해시가 현재 설정과 다르다")
        if self.meta.get("manifest_sha256") != manifest_sha256:
            problems.append("manifest(목록) sha256이 현재 목록과 다르다")
        if problems:
            raise CacheMismatchError(f"{self.dir}: " + "; ".join(problems) + ". 캐시를 다시 만들어야 한다")
        index_bytes = (self.dir / INDEX_FILE).read_bytes()
        if sha256_bytes(index_bytes) != self.meta["index_sha256"]:
            raise CacheMismatchError(f"{INDEX_FILE} sha256이 meta와 다르다")
        if verify_data and sha256_file(self.dir / DATA_FILE) != self.meta["data_sha256"]:
            raise CacheMismatchError(f"{DATA_FILE} sha256이 meta와 다르다")
        self.data_verified = bool(verify_data)
        self.audio_config_sha256 = self.feature_config_sha256 = want
        self.manifest_sha256 = manifest_sha256
        self.data_sha256 = self.meta["data_sha256"]
        self.partial = bool(self.meta.get("selection", {}).get("partial", False))
        self.max_samples, self.scale = int(a["max_samples"]), float(a["int16_scale"])
        self.rows = self._parse(index_bytes.decode("utf-8"))
        self.by_id = {r.clip_id: r for r in self.rows}
        if len(self.by_id) != len(self.rows) or len(self.rows) != self.meta["n_clips"]:
            raise CacheMismatchError("색인의 clip 수가 meta와 다르거나 clip_id가 겹친다")
        self._mm = None

    def _parse(self, text):
        rows = list(csv.reader(io.StringIO(text)))
        if not rows or tuple(rows[0]) != INDEX_COLUMNS:
            raise CacheMismatchError(f"{INDEX_FILE} 열이 {INDEX_COLUMNS}와 다르다")
        out, pos = [], 0
        for r in rows[1:]:
            cid, start, n, n_samples, trunc, digest = r[0], int(r[1]), int(r[2]), int(r[3]), r[4] == "1", r[5]
            if start != pos or not 1 <= n <= self.max_samples or n != min(n_samples, self.max_samples) \
                    or trunc != (n_samples > self.max_samples):
                raise CacheMismatchError(f"{cid}: 색인 행 위치나 샘플 수(앞에서부터 최대 max_samples)가 맞지 않는다")
            out.append(WaveRow(cid, start, n, n_samples, trunc, digest))
            pos += n
        if pos != self.meta["n_samples_total"]:
            raise CacheMismatchError("색인의 전체 샘플 수가 meta와 다르다")
        return out

    def __getstate__(self):  # DataLoader worker로 넘길 때 memmap을 복사하지 않는다
        d = dict(self.__dict__)
        d["_mm"] = None
        return d

    def _data(self):
        if self._mm is None:
            mm = np.load(self.dir / DATA_FILE, mmap_mode="r")
            if mm.dtype != np.dtype("<i2") or mm.shape != (self.meta["n_samples_total"],):
                raise CacheMismatchError(f"{DATA_FILE} 형식 {mm.dtype} {mm.shape}가 meta와 다르다")
            self._mm = mm
        return self._mm

    def __contains__(self, clip_id):
        return clip_id in self.by_id

    def __len__(self):
        return len(self.rows)

    @property
    def clip_ids(self):
        return [r.clip_id for r in self.rows]

    def row(self, clip_id):
        if clip_id not in self.by_id:
            raise KeyError(f"파형 캐시에 없는 clip: {clip_id}")
        return self.by_id[clip_id]

    def get_int16(self, clip_id):
        r = self.row(clip_id)
        return np.array(self._data()[r.start:r.start + r.n_used])

    def get(self, clip_id):
        """float32 파형 [n_used] = int16 / audio.int16_scale (src.audio_features.read_wav와 같은 변환)."""
        return self.get_int16(clip_id).astype(np.float32) / np.float32(self.scale)


# ---------- Dataset ----------
def _check_cache(cache, list_sha256, what):
    if cache.manifest_sha256 != list_sha256:
        raise CacheMismatchError(f"파형 캐시가 이 {what}으로 만든 것이 아니다")
    if not cache.data_verified:
        raise CacheMismatchError("파형 캐시 데이터 sha256을 확인하지 않았다. verify_data=True로 연 캐시만 쓴다")


class CremaWaveDataset(Dataset):
    """fold 하나의 역할(train, val, test) 하나. 항목: x [max_samples] float32, n_real (실제 샘플 수), label (int64,
    VoiceVote), speaker_id (int64, sampler와 SAC mask용. 모델에 넣지 않는다), clip_id, soft (soft_labels를 주면, float32 [6]).

    누수 검사는 src.dataset.CremaLogMelDataset과 같다: clip_ids가 manifest 밖이면 ManifestError, 이 역할의 화자가 아니거나
    E1 평가 문장(manifest.held_out) clip이면 LeakageError, test에 soft label을 주면 LeakageError.
    캐시가 시험용(partial)이거나 이 역할의 clip이 캐시에 다 있지 않으면 CacheMismatchError다. allow_partial_cache=True는
    smoke 전용이다 (src/train.py가 --smoke-steps일 때만 준다). 정규화 통계는 쓰지 않는다.
    """

    def __init__(self, cfg, fold, role, manifest, cache, clip_ids=None, soft_labels=None, allow_partial_cache=False):
        if role not in ROLES:
            raise ValueError(f"역할은 {ROLES} 가운데 하나다: {role}")
        _check_cache(cache, manifest.sha256, "manifest")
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
        missing = [c for c in ids if c not in cache]
        if (cache.partial or missing) and not allow_partial_cache:
            raise CacheMismatchError(f"파형 캐시가 시험용(partial {cache.partial})이거나 {role} clip {len(missing)}개가 "
                                     "캐시에 없다. 전체 캐시로만 학습하고 평가한다")
        self.fold_id, self.role = fold.fold_id, role
        self.cache = cache
        self.manifest_sha256 = manifest.sha256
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
        self.max_samples, self.pad_value = cfg["audio"]["max_samples"], cfg["input"]["pad_value"]

    def __len__(self):
        return len(self.clip_ids)

    def __getitem__(self, i):
        c = self.clip_ids[i]
        y = self.cache.get(c)
        out = {"x": pad_wave(y, self.max_samples, self.pad_value), "n_real": len(y),
               "label": torch.tensor(self.labels[i], dtype=torch.long),
               "speaker_id": torch.tensor(self.speaker_ids[i], dtype=torch.long), "clip_id": c}
        if self.soft is not None:
            out["soft"] = self.soft[i]
        return out


class MeldWaveDataset(Dataset):
    """평가 목록(MELD test 또는 RAVDESS) 전체. 항목: x [max_samples] float32, n_real, label (int64), clip_id. 화자 정보와
    soft label은 넣지 않는다. 캐시는 그 목록의 sha256으로, 데이터 sha256을 확인하고 연 것이고 clip 목록이 목록과 같아야
    한다 (시험용 캐시는 받지 않는다)."""

    def __init__(self, cfg, eval_list, cache):
        _check_cache(cache, eval_list.sha256, "평가 목록")
        if tuple(cache.clip_ids) != tuple(eval_list.clip_ids):
            raise CacheMismatchError("파형 캐시의 clip 목록이 평가 목록과 다르다")
        self.cache = cache
        self.clip_ids = list(eval_list.clip_ids)
        self.labels = list(eval_list.label)
        self.max_samples, self.pad_value = cfg["audio"]["max_samples"], cfg["input"]["pad_value"]

    def __len__(self):
        return len(self.clip_ids)

    def __getitem__(self, i):
        c = self.clip_ids[i]
        y = self.cache.get(c)
        return {"x": pad_wave(y, self.max_samples, self.pad_value), "n_real": len(y),
                "label": torch.tensor(self.labels[i], dtype=torch.long), "clip_id": c}


__all__ = ["CACHE_FILES", "CremaWaveDataset", "INDEX_COLUMNS", "MeldWaveDataset", "WAVE_CACHE_FORMAT", "WaveCache",
           "WaveCacheWriter", "WaveRow", "audio_config_hash", "pad_wave", "ravdess_wave_cache_dir", "to_int16"]
