"""soft label 만들기와 읽기 (docs/design.md 2절, src/soft_labels.py, scripts/build_soft_labels.py).

작은 합성 원본(finishedResponses 형식)으로 규칙을 확인하고, 저장소의 고정 파일은 meta와 manifest에 대조한다.
원본 데이터가 있으면 scripts/build_soft_labels.py의 검증 모드로 고정 파일을 다시 계산해 바이트 대조한다 (읽기만 한다).
"""
import csv
import importlib.util
import json

import numpy as np
import pytest
import torch

from src.config import REPO, data_root, repo_path, sha256_bytes, sha256_file
from src.dataset import CremaLogMelDataset, LeakageError, load_manifest
from src.soft_labels import SOURCE_REL, SoftLabelError, build, load_soft_labels

CODES = ["A", "D", "F", "H", "N", "S"]


def write_world(tmp_path, responses, voice_votes):
    """원본, manifest, manifest_meta.json을 쓴다. responses: [(clipName, queryType, respEmo)]."""
    src = tmp_path / "finishedResponses.csv"
    with open(src, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["", "localid", "sessionNums", "queryType", "questNum", "frameRate", "clipNum", "clipName",
                    "respEmo", "respLevel", "dispEmo", "dispVal", "dispLevel", "ttr"])
        for i, (clip, q, emo) in enumerate(responses):
            w.writerow([i, f"r{i}", 1, q, 1, 30, i, clip, emo, 50, emo, 0, 50, 1000])
    man = tmp_path / "manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["clip_id", "wav_path", "speaker_id", "voice_vote", "agreement", "label_id", "duration_sec",
                    "sentence_code", "intended_emotion_code"])
        for cid, vv in voice_votes.items():
            w.writerow([cid, f"x/{cid}.wav", cid[:4], vv, "0.5", CODES.index(vv), "1.0", "SYN", "XXX"])
    meta = tmp_path / "manifest_meta.json"
    meta.write_text(json.dumps({"inputs_sha256": {SOURCE_REL: sha256_file(src)},
                                "outputs_sha256": {"manifest.csv": sha256_file(man)}}), encoding="utf-8")
    return src, man, meta


RESPONSES = (
    [("1001_A", "1", "A")] * 6 + [("1001_A", "1", "N")] * 4 + [("1001_A", "2", "H")] * 5  # 얼굴 단독 행은 빼고
    + [("1002_B", "1", "N")] * 3 + [("1002_B", "1", "S")] * 3 + [("1002_B", "3", "S")] * 2  # 동률 N, S
    + [("1003_C", "1", "H")] * 2 + [("1003_C", "1", "H")] + [("1003_C", "1", "D")]  # 반복 응답도 센다
    + [("9999_X", "1", "F")] * 4  # manifest 밖 clip
)
VOTES = {"1001_A": "A", "1002_B": "S", "1003_C": "D"}


def test_build_counts_and_rules(tmp_path):
    src, man, meta = write_world(tmp_path, RESPONSES, VOTES)
    csv_bytes, meta_bytes, m = build(src, man, meta, CODES)
    rows = list(csv.reader(csv_bytes.decode("utf-8").splitlines()))
    assert rows[0] == ["clip_id", "n_votes", *(f"p_{c}" for c in CODES)]
    got = {r[0]: (int(r[1]), [float(v) for v in r[2:]]) for r in rows[1:]}
    assert [r[0] for r in rows[1:]] == list(VOTES)  # manifest 순서
    assert got["1001_A"] == (10, [0.6, 0, 0, 0, 0.4, 0])
    assert got["1002_B"] == (6, [0, 0, 0, 0, 0.5, 0.5])
    assert got["1003_C"] == (4, [0, 0.25, 0, 0.75, 0, 0])
    assert rows[1][2] == "0.6000000000"  # 소수점 아래 10자리 고정
    c = m["counts"]
    assert c["n_clips"] == 3 and c["n_source_rows"] == len(RESPONSES)
    assert c["n_voice_rows"] == 10 + 6 + 4 + 4 and c["n_voice_rows_used"] == 20 and c["n_voice_rows_other_clips"] == 4
    # argmax: 1001 A(같음), 1002 동률 N, S -> 앞의 N (voice_vote S와 다름), 1003 H (voice_vote D와 다름)
    assert c["n_clips_argmax_differs_from_voice_vote"] == 2
    assert c["n_clips_voice_vote_not_in_plurality"] == 1  # 1003만 (1002의 S는 동률 최다에 든다)
    assert c["n_clips_tied_plurality"] == 1
    assert (c["votes_min"], c["votes_max"], c["votes_median"]) == (4, 10, 6.0)
    assert m["outputs_sha256"]["soft_labels.csv"] == sha256_bytes(csv_bytes)
    assert json.loads(meta_bytes) == m
    assert build(src, man, meta, CODES)[:2] == (csv_bytes, meta_bytes)  # 같은 입력이면 바이트가 같다


@pytest.mark.parametrize("case", ["missing_clip", "bad_emotion", "source_sha", "manifest_sha", "missing_column"])
def test_build_rejects(tmp_path, case):
    responses, votes = list(RESPONSES), dict(VOTES)
    if case == "missing_clip":
        votes["1004_D"] = "N"
    if case == "bad_emotion":
        responses.append(("1001_A", "1", "X"))
    src, man, meta = write_world(tmp_path, responses, votes)
    if case == "source_sha":
        src.write_text(src.read_text(encoding="utf-8") + "99,r,1,2,1,30,1,1001_A,A,50,A,0,50,1\n", encoding="utf-8")
    if case == "manifest_sha":
        man.write_text(man.read_text(encoding="utf-8").replace("0.5", "0.6", 1), encoding="utf-8")
    if case == "missing_column":
        src.write_text(src.read_text(encoding="utf-8").replace("respEmo", "emo", 1), encoding="utf-8")
        meta.write_text(json.dumps({"inputs_sha256": {SOURCE_REL: sha256_file(src)},
                                    "outputs_sha256": {"manifest.csv": sha256_file(man)}}), encoding="utf-8")
    with pytest.raises(SoftLabelError):
        build(src, man, meta, CODES)


def test_fixed_files_match_meta_and_manifest(cfg):
    """고정 soft label 파일이 meta, manifest와 맞고 행마다 합이 1이다 (학습이 읽는 검사 그대로)."""
    man = load_manifest(cfg)
    soft = load_soft_labels(cfg, man)
    meta = json.loads(repo_path(cfg["data"]["soft_labels_meta"]).read_text(encoding="utf-8"))
    assert soft.sha256 == meta["outputs_sha256"]["soft_labels.csv"] == sha256_file(repo_path(cfg["data"]["soft_labels"]))
    assert meta["manifest"]["sha256"] == man.sha256 and meta["codes"] == CODES
    c = meta["counts"]
    assert c["n_clips"] == len(man) == 6783 and soft.probs.shape == (6783, 6)
    assert np.allclose(soft.probs.sum(1), 1.0, atol=1e-6) and (soft.n_votes >= 1).all()
    assert int(soft.n_votes.sum()) == c["n_voice_rows_used"]
    assert c["n_voice_rows_used"] + c["n_voice_rows_other_clips"] == c["n_voice_rows"]
    assert np.allclose(soft.probs.mean(0), [meta["counts"]["mean_soft_label"][k] for k in CODES], atol=1e-6)


def test_fixed_files_recomputed_from_source(cfg):
    """원본이 있으면 build_soft_labels.py 검증 모드로 다시 계산해 바이트 대조한다 (쓰지 않는다)."""
    if not (data_root(cfg) / SOURCE_REL).is_file():
        pytest.skip("원본 finishedResponses.csv가 없다")
    spec = importlib.util.spec_from_file_location("build_soft_labels", REPO / "scripts" / "build_soft_labels.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main([]) == 0


def test_load_rejects_bad_files(cfg, world, tmp_path):
    good = world.soft_labels_path.read_text(encoding="utf-8").splitlines()
    load_soft_labels(cfg, world.manifest, world.soft_labels_path, verify_meta=False)
    bad_rows = {
        "sum": good[:1] + [good[1].rsplit(",", 1)[0] + ",0.5000000000"] + good[2:],
        "order": good[:1] + [good[2], good[1]] + good[3:],
        "negative": good[:1] + [good[1].replace(",0.7000000000", ",-0.700000000", 1)] + good[2:],
        "header": ["clip_id,n_votes,p_A,p_B,p_C,p_D,p_E,p_F"] + good[1:],
        "zero_votes": good[:1] + [good[1].split(",", 2)[0] + ",0," + good[1].split(",", 2)[2]] + good[2:],
    }
    for name, lines in bad_rows.items():
        p = tmp_path / f"{name}.csv"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(SoftLabelError):
            load_soft_labels(cfg, world.manifest, p, verify_meta=False)
    with pytest.raises(SoftLabelError):  # meta 대조: 합성 파일은 저장소 meta의 sha256과 다르다
        load_soft_labels(cfg, world.manifest, world.soft_labels_path, verify_meta=True)


def test_dataset_gives_soft_only_to_train_and_val(cfg, world):
    from src.audio_features import LogMelCache, compute_norm_stats

    soft = load_soft_labels(cfg, world.manifest, world.soft_labels_path, verify_meta=False)
    cache = LogMelCache(world.cache_dir, cfg, world.manifest.sha256, True)
    stats = compute_norm_stats(cache, world.folds[0], world.manifest)
    for role in ("train", "val"):
        ds = CremaLogMelDataset(cfg, world.folds[0], role, world.manifest, cache, stats, soft_labels=soft)
        for i in range(len(ds)):
            item = ds[i]
            assert item["soft"].dtype == torch.float32 and item["soft"].shape == (6,)
            assert torch.equal(item["soft"], torch.from_numpy(soft.of(item["clip_id"])))
            assert int(item["soft"].argmax()) == int(item["label"])  # 합성 soft label의 다수 표는 label_id
            assert item["x"].shape == (1, 128, 451) and 1 <= item["n_real"] <= 451
    with pytest.raises(LeakageError):
        CremaLogMelDataset(cfg, world.folds[0], "test", world.manifest, cache, stats, soft_labels=soft)
    assert "soft" not in CremaLogMelDataset(cfg, world.folds[0], "test", world.manifest, cache, stats)[0]
