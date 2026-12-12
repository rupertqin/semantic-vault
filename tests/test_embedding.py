"""CLAP 中间产物导出契约: 归一化/顺序/版本/维度校验(不加载模型)。"""
import json
import os

import numpy as np
import pytest

from semantic_vault import embedding
from semantic_vault.db import Database
from semantic_vault.models import (
    KIND_AUDIO, AssetInfo, MediaUnit, UnitFeatures, UnitResult, UnitTags,
)

MODEL = "laion/clap-htsat-unfused"


def _add_unit(db, path, vec, version="4.46.0", role="music"):
    info = AssetInfo(
        path=str(path), name=os.path.basename(str(path)), kind=KIND_AUDIO,
        duration=10.0, sample_rate=44100, channels=2,
    )
    aid = db.upsert_asset(info)
    res = UnitResult(
        unit=MediaUnit(index=0, start_time=0.0, end_time=10.0),
        tags=UnitTags(), features=UnitFeatures(loudness_db=-20.0),
    )
    uid = db.replace_units(aid, [res])[0]
    db.add_unit_tags(uid, ["温馨"], source="clap", score=0.5, sync=True)
    db.set_unit_role(uid, role, score=0.5, margin=0.2, second="sfx",
                     scores={role: 0.5}, source="clap")
    arr = np.asarray(vec, dtype=np.float32)
    db.upsert_embedding(uid, MODEL, version, arr.size, arr.tobytes())
    return uid


def _unit_vec(dim=4, idx=0):
    vec = np.zeros(dim, dtype=np.float32)
    vec[idx % dim] = 1.0
    return vec


# ---- 纯函数 ----

def test_l2_normalize_keeps_zero_rows_stable():
    mat = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    out = embedding.l2_normalize(mat)
    assert np.allclose(out[0], [0.6, 0.8])
    assert np.all(out[1] == 0) and not np.isnan(out).any()


def test_cosine_is_dot_product_and_clipped():
    assert embedding.cosine(np.array([2.0, 0.0]), np.array([[1.0, 0.0]]))[0] == pytest.approx(1.0)
    assert embedding.cosine(np.array([1.0, 0.0]), np.array([[0.0, 1.0]]))[0] == pytest.approx(0.0)


def test_cosine_rejects_dim_mismatch():
    with pytest.raises(ValueError):
        embedding.cosine(np.ones(3), np.ones((2, 4)))


def test_text_payload_schema_and_alignment():
    texts = ["雨夜推开门", "主角奔跑"]
    vecs = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    payload = embedding.text_payload(texts, vecs, MODEL, "4.46.0")
    assert payload["schema"] == embedding.TEXT_SCHEMA
    assert payload["count"] == 2 and payload["dim"] == 2
    assert payload["normalized"] is True and payload["metric"] == "cosine"
    assert [v["text"] for v in payload["vectors"]] == texts
    assert np.linalg.norm(payload["vectors"][1]["vector"]) == pytest.approx(1.0)


def test_text_payload_rejects_length_mismatch():
    with pytest.raises(ValueError):
        embedding.text_payload(["a", "b"], np.ones((1, 4), dtype=np.float32), MODEL, "1")


# ---- 从库里组装 ----

def test_build_bundle_orders_rows_and_keeps_meta(tmp_path):
    db = Database(tmp_path / "t.db")
    uid_a = _add_unit(db, tmp_path / "a.mp3", _unit_vec(4, 0), role="music")
    uid_b = _add_unit(db, tmp_path / "b.mp3", _unit_vec(4, 1), role="sfx")
    bundle = embedding.build_bundle(db, MODEL)
    db.close()

    assert bundle.unit_ids == sorted([uid_a, uid_b])
    assert bundle.dim == 4 and bundle.count == 2
    assert bundle.model_version == "4.46.0"
    assert [u["file"] for u in bundle.units] == ["a.mp3", "b.mp3"]
    assert bundle.units[0]["role_label"] == "配乐"
    assert bundle.units[1]["tags"][0]["name"] == "温馨"
    assert [u["unit_id"] for u in bundle.units] == bundle.unit_ids
    assert np.linalg.norm(bundle.vectors, axis=1) == pytest.approx([1.0, 1.0])


def test_build_bundle_skips_dim_conflicts(tmp_path):
    db = Database(tmp_path / "t.db")
    _add_unit(db, tmp_path / "a.mp3", _unit_vec(4, 0))
    _add_unit(db, tmp_path / "b.mp3", _unit_vec(5, 0))     # 维度不同 -> 跳过
    bundle = embedding.build_bundle(db, MODEL)
    db.close()
    assert bundle.count == 1
    assert bundle.skipped and "维度" in bundle.skipped[0]["reason"]


def test_build_bundle_renormalizes_stored_vectors(tmp_path):
    db = Database(tmp_path / "t.db")
    _add_unit(db, tmp_path / "a.mp3", np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32))
    bundle = embedding.build_bundle(db, MODEL)
    db.close()
    assert bundle.renormalized == 1
    assert np.linalg.norm(bundle.vectors[0]) == pytest.approx(1.0)


def test_build_bundle_flags_mixed_model_versions(tmp_path):
    db = Database(tmp_path / "t.db")
    _add_unit(db, tmp_path / "a.mp3", _unit_vec(4, 0), version="4.44.0")
    _add_unit(db, tmp_path / "b.mp3", _unit_vec(4, 1), version="4.46.0")
    bundle = embedding.build_bundle(db, MODEL)
    db.close()
    assert bundle.model_version in ("4.44.0", "4.46.0")
    assert any("model_version" in s["reason"] for s in bundle.skipped)


def test_build_bundle_empty_library(tmp_path):
    db = Database(tmp_path / "t.db")
    bundle = embedding.build_bundle(db, MODEL)
    db.close()
    assert bundle.count == 0 and bundle.vectors.shape == (0, 0)
    assert "0 条" in embedding.summarize(bundle)


# ---- 落盘契约 ----

def test_write_and_read_npz_roundtrip(tmp_path):
    db = Database(tmp_path / "t.db")
    uid = _add_unit(db, tmp_path / "a.mp3", _unit_vec(4, 2))
    bundle = embedding.build_bundle(db, MODEL)
    db.close()

    npz_path, manifest_path = embedding.write_bundle(bundle, str(tmp_path / "out" / "emb"))
    assert os.path.exists(npz_path) and npz_path.endswith(".npz")
    ids, vectors, meta = embedding.read_npz(npz_path)
    assert ids.tolist() == [uid]
    assert vectors.shape == (1, 4)
    assert meta["schema"] == embedding.EMBEDDING_SCHEMA
    assert meta["model"] == MODEL and meta["model_version"] == "4.46.0"
    assert meta["dim"] == 4

    manifest = json.loads(open(manifest_path, encoding="utf-8").read())
    assert manifest["normalized"] is True and manifest["metric"] == "cosine"
    assert manifest["count"] == 1 and manifest["units"][0]["unit_id"] == uid
    assert manifest["npz"]["keys"] == list(embedding.NPZ_KEYS)
    assert "vec @ q" in manifest["usage"]


def test_read_npz_rejects_unnormalized(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, unit_ids=np.array([1]), vectors=np.array([[3.0, 4.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        embedding.read_npz(str(path))


def test_read_npz_rejects_row_mismatch(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, unit_ids=np.array([1, 2]),
             vectors=np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        embedding.read_npz(str(path))


def test_find_vector_by_unit_id(tmp_path):
    db = Database(tmp_path / "t.db")
    uid = _add_unit(db, tmp_path / "a.mp3", _unit_vec(4, 1))
    bundle = embedding.build_bundle(db, MODEL)
    db.close()
    assert embedding.find_vector(bundle, uid) is not None
    assert embedding.find_vector(bundle, 999999) is None
