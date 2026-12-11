"""D. 고정 fold와 manifest의 누수 검사, fold별 통계의 독립성, src 코드가 읽는 파일.

manifest와 fold 파일은 저장소에 있으므로 오디오 없이 항상 돈다.
"""
import builtins
import csv
import io
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from src.audio_features import LeakageError, LogMelCache, compute_norm_stats
from src.config import REPO, repo_path
from src.dataset import MANIFEST_COLUMNS, CremaLogMelDataset, ManifestError, load_fold, load_folds, load_manifest

# docs/plan.md 3.2절 표: fold별 (train 화자, clip), (val 화자, clip), (test 화자, clip)
FOLD_TABLE = {
    0: ((63, 4687), (10, 740), (18, 1356)),
    1: ((63, 4687), (10, 745), (18, 1351)),
    2: ((63, 4705), (9, 671), (19, 1407)),
    3: ((63, 4703), (10, 740), (18, 1340)),
    4: ((63, 4717), (10, 737), (18, 1329)),
}


@pytest.fixture(scope="module")
def folds(cfg, real_manifest):
    return load_folds(cfg, real_manifest)


def test_folds_disjoint_union_and_test_once(cfg, real_manifest, folds):
    assert len(real_manifest.speakers) == cfg["data"]["n_speakers"] == 91
    for f in folds:
        tr, va, te = f.train, f.val, f.test
        assert not (tr & va) and not (tr & te) and not (va & te)
        assert tr | va | te == real_manifest.speakers and len(tr | va | te) == 91
    n_test = Counter(s for f in folds for s in f.test)
    assert set(n_test) == real_manifest.speakers and set(n_test.values()) == {1}


def test_fold_sizes_match_plan(real_manifest, folds):
    for f in folds:
        got = tuple((len(f.speakers(r)), len(real_manifest.clips_of(f.speakers(r)))) for r in ("train", "val", "test"))
        assert got == FOLD_TABLE[f.fold_id], f.fold_id
        assert sum(n for _, n in got) == len(real_manifest) == 6783


def test_manifest_unique_and_not_excluded(cfg, real_manifest):
    ids = real_manifest.clip_ids
    assert len(ids) == len(set(ids)) == cfg["data"]["n_clips"]
    sha = {ln.split("  ")[1][:-4]: ln.split("  ")[0]
           for ln in repo_path("splits/cremad_sha256.txt").read_text().splitlines()}
    hs = [sha[c] for c in ids]
    assert len(set(hs)) == len(hs)  # 같은 오디오가 두 번 들어 있지 않다
    with open(repo_path("splits/exclusions_cremad.csv"), newline="") as fp:
        excl = {r["file"][:-4] for r in csv.DictReader(fp)}
    assert len(excl) == 17 and not excl & set(ids)
    assert set(real_manifest.label.values()) == set(range(6))


def test_manifest_loader_reads_only_needed_columns(real_manifest):
    assert set(MANIFEST_COLUMNS) == {"clip_id", "wav_path", "speaker_id", "label_id"}
    for name in ("intended_emotion_code", "agreement", "voice_vote", "sentence_code"):
        assert not hasattr(real_manifest, name)


def test_tampered_fold_files_rejected(cfg, real_manifest, tmp_path):
    src = repo_path(cfg["data"]["folds_dir"]) / "fold_0.json"
    d = json.loads(src.read_text())
    moved = dict(d, train=d["train"] + d["test"][:1])  # test 화자가 train에도 있다
    (tmp_path / "fold_0.json").write_text(json.dumps(moved))
    with pytest.raises(LeakageError):
        load_fold(cfg, 0, real_manifest, folds_dir=tmp_path, verify_meta=False)
    dropped = dict(d, test=d["test"][1:])  # 화자 하나가 빠졌다
    (tmp_path / "fold_0.json").write_text(json.dumps(dropped))
    with pytest.raises(ManifestError):
        load_fold(cfg, 0, real_manifest, folds_dir=tmp_path, verify_meta=False)
    shutil.copy(src, tmp_path / "fold_0.json")
    with pytest.raises(ManifestError):  # 고정 파일 밖의 사본은 manifest_meta.json과 대조할 수 없다
        load_fold(cfg, 0, real_manifest, folds_dir=tmp_path, verify_meta=True)


# ---------- fold별 통계의 독립성 ----------
@pytest.fixture(scope="module")
def real_id_cache(cfg, real_manifest, array_cache, tmp_path_factory):
    """실제 manifest의 clip_id로 만든 작은 합성 캐시 (clip마다 1~4 프레임, 화자마다 다른 분포)."""
    rng = np.random.default_rng(11)
    spk_mu = {s: rng.uniform(-60, -10) for s in sorted(real_manifest.speakers)}
    arrays = {}
    for c in real_manifest.clip_ids:
        n = int(rng.integers(1, 5))
        arrays[c] = rng.normal(spk_mu[real_manifest.speaker_of(c)], 12.0, size=(128, n)).astype(np.float32)
    d = tmp_path_factory.mktemp("realid") / "cache"
    array_cache(d, cfg, real_manifest.sha256, [(c, arrays[c]) for c in real_manifest.clip_ids])
    return d, arrays


def test_fold_stats_independent(cfg, real_manifest, folds, real_id_cache):
    d, arrays = real_id_cache
    cache = LogMelCache(d, cfg, real_manifest.sha256)
    means = []
    for f in folds:
        st = compute_norm_stats(cache, f, real_manifest)
        train = real_manifest.clips_of(f.train)
        v = np.concatenate([arrays[c].ravel() for c in train]).astype(np.float64)
        assert st.mean == pytest.approx(v.mean(), rel=1e-9) and st.std == pytest.approx(v.std(), rel=1e-9)
        assert st.n_clips == len(train) and st.complete
        for g in folds:  # 다른 fold의 train 목록으로 계산한 값과 다르다
            if g.fold_id != f.fold_id:
                w = np.concatenate([arrays[c].ravel() for c in real_manifest.clips_of(g.train)]).astype(np.float64)
                assert st.mean != pytest.approx(w.mean(), rel=1e-9)
        means.append(st.mean)
    assert len(set(means)) == len(folds)
    for f, g in ((folds[0], folds[1]), (folds[3], folds[2])):
        with pytest.raises(LeakageError):  # 다른 fold의 train 목록에는 이 fold의 val이나 test 화자가 있다
            compute_norm_stats(cache, f, real_manifest, real_manifest.clips_of(g.train))


def test_src_reads_only_manifests_and_cache(cfg, real_id_cache, monkeypatch):
    """manifest, fold, 캐시, Dataset을 쓰는 동안 src 코드가 여는 파일은 manifests/와 캐시뿐이다."""
    d, _ = real_id_cache
    opened = []
    real_open = builtins.open

    def track(file, *a, **k):
        if isinstance(file, (str, Path)):
            opened.append(Path(file).resolve())
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", track)
    monkeypatch.setattr(io, "open", track)
    manifest = load_manifest(cfg)
    folds = load_folds(cfg, manifest)
    cache = LogMelCache(d, cfg, manifest.sha256)
    st = compute_norm_stats(cache, folds[2], manifest)
    for role in ("train", "val", "test"):
        ds = CremaLogMelDataset(cfg, folds[2], role, manifest, cache, st)
        _ = ds[0], ds[len(ds) - 1]
    allowed = (repo_path("manifests").resolve(), Path(d).resolve())
    assert opened, "열린 파일을 기록하지 못했다"
    bad = [p for p in opened if not any(p.is_relative_to(a) for a in allowed)]
    assert not bad, bad
    assert not any(p.is_relative_to((REPO / "splits").resolve()) or "outputs/audit" in p.as_posix() for p in opened)
