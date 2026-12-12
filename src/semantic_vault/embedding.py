"""把 CLAP 的中间产物(音频向量 + 标签 + 模型版本)导出成下游可直接消费的契约。

背景: 下游需要「用故事文本找配乐」, 但**不该再装一套 CLAP** —— 重复下载权重、
重复推理, 而且两边各自升级必然漂移。所以这里把已经算好的东西开放出来:

- ``audio-embed``: 音频向量 + 单元元信息(路径/用途/时长/标签) + 模型标识;
- ``audio-encode``: 用同一模型的文本塔编码任意文本(下游的故事段落)。

三条硬约定(写进 manifest, 下游据此校验, 不靠口头):

1. **向量已 L2 归一化**(``normalized: true``, float32), 余弦相似度 = 点积,
   取值范围 ``[-1, 1]``; 拿到未归一化的向量说明契约没被遵守。
2. **``model`` + ``model_version`` 是唯一兼容键**: 两者都一致才能比较。
   换了权重但两者都没变, 向量空间可能已经漂移 —— 必须同时换 ``model`` 或版本号。
3. **文本塔必须是同一个 CLAP**: 普通句向量(sentence-transformers/OpenAI 等)
   不在这个空间里, 混用会得到毫无意义的相似度。

标签是向量的**有损投影**(离散化后只剩几个词), 所以两份产物要一起给:
标签供人筛选, 向量供机器匹配。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Sequence

import numpy as np

from . import role as rolemod

EMBEDDING_SCHEMA = "semantic-vault/audio-embeddings@1"
TEXT_SCHEMA = "semantic-vault/text-embeddings@1"
NPZ_KEYS = ("unit_ids", "vectors")
_EPS = 1e-10
_UNIT_TOL = 1e-3        # 判断"是否已归一化"的容差


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    """按行 L2 归一化; 零向量保持零(不产生 NaN, 也不会被下游当成"完美匹配")。"""
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norm = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norm, _EPS)).astype(np.float32)


def cosine(query: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """余弦相似度(= 归一化后的点积)。

    两边都先单位化: 即使调用方传进来的不是单位向量, 结果也不会超过 1,
    避免把"向量长度"误读成"相似度"。
    """
    q = l2_normalize(np.asarray(query, dtype=np.float32).reshape(-1))[0]
    mat = l2_normalize(np.asarray(vectors, dtype=np.float32))
    if mat.shape[1] != q.size:
        raise ValueError(f"维度不匹配: 查询 {q.size} vs 向量库 {mat.shape[1]}")
    return np.clip(mat @ q, -1.0, 1.0)


@dataclass
class EmbeddingBundle:
    """一批音频向量 + 它们的单元元信息(顺序对齐: ``units[i]`` 对应 ``vectors[i]``)。"""

    model: str
    model_version: str
    dim: int
    unit_ids: list[int] = field(default_factory=list)
    vectors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float32))
    units: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)   # [{unit_id, reason}]
    renormalized: int = 0                                         # 库里向量不是单位长度的行数

    @property
    def count(self) -> int:
        return len(self.unit_ids)

    def manifest(self) -> dict[str, Any]:
        """给下游的说明书; ``units`` 与 npz 里的行一一对应。"""
        return {
            "schema": EMBEDDING_SCHEMA,
            "generated_at": _now(),
            "model": self.model,
            "model_version": self.model_version,
            "dim": self.dim,
            "normalized": True,
            "dtype": "float32",
            "metric": "cosine",
            "count": self.count,
            "renormalized": self.renormalized,
            "skipped": self.skipped,
            "npz": {"keys": list(NPZ_KEYS), "order": "units[i] 对应 unit_ids[i] / vectors[i]"},
            "usage": (
                "vec = npz['vectors']; q = 文本向量(由 audio-encode 生成); "
                "scores = vec @ q  # 两者都已归一化, 点积即余弦"
            ),
            "units": self.units,
        }


def _meta_for(unit: dict[str, Any], tags: list[dict[str, Any]]) -> dict[str, Any]:
    role_name = unit.get("audio_role") or rolemod.UNKNOWN_ROLE
    return {
        "unit_id": int(unit["id"]),
        "asset_id": int(unit["asset_id"]),
        "path": unit.get("asset_path"),
        "file": unit.get("asset_name"),
        "role": role_name,
        "role_label": rolemod.role_label(role_name),
        "role_source": unit.get("role_source"),
        "duration": None if unit.get("duration") is None else round(float(unit["duration"]), 3),
        "tags": [
            {"name": t["name"], "source": t["source"],
             "score": None if t.get("score") is None else round(float(t["score"]), 4)}
            for t in tags
        ],
    }


def build_bundle(db: Any, model: str) -> EmbeddingBundle:
    """从库里读向量与元信息; 维度不一致/单元缺失的条目跳过并记录原因。

    不加载模型、不解码音频 —— 97 条向量是纯内存搬运, 毫秒级。
    """
    rows = db.iter_embeddings_detail(model)
    units_by_id = {int(u["id"]): u for u in db.audio_units()}
    tags_by_unit = db.unit_tags_detail([int(r["unit_id"]) for r in rows])

    ids: list[int] = []
    vecs: list[np.ndarray] = []
    units_meta: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    dim = 0
    version_counts: dict[str, int] = {}

    for row in rows:
        unit_id = int(row["unit_id"])
        unit = units_by_id.get(unit_id)
        if unit is None:
            skipped.append({"unit_id": unit_id, "reason": "单元已不存在(库内残留向量)"})
            continue
        arr = np.frombuffer(row["vector"], dtype=np.float32)
        if arr.size == 0 or arr.size != int(row["dim"]):
            skipped.append({"unit_id": unit_id, "reason": f"向量长度 {arr.size} 与记录维度 {row['dim']} 不一致"})
            continue
        if dim and arr.size != dim:
            skipped.append({"unit_id": unit_id, "reason": f"维度 {arr.size} 与首批 {dim} 不一致(不同模型混在库里?)"})
            continue
        dim = dim or arr.size
        ids.append(unit_id)
        vecs.append(arr)
        units_meta.append(_meta_for(unit, tags_by_unit.get(unit_id, [])))
        version = str(row.get("model_version") or "")
        if version:
            version_counts[version] = version_counts.get(version, 0) + 1

    # 版本取众数(通常唯一); 混版本时仍导出, 但 manifest 里写明, 让下游自己决定要不要用
    model_version = max(version_counts.items(), key=lambda kv: kv[1])[0] if version_counts else ""
    mat = np.vstack(vecs).astype(np.float32) if vecs else np.zeros((0, dim or 0), dtype=np.float32)
    renormalized = 0
    if mat.size:
        norms = np.linalg.norm(mat, axis=1)
        renormalized = int(np.count_nonzero(np.abs(norms - 1.0) > _UNIT_TOL))
        if renormalized:
            mat = l2_normalize(mat)

    bundle = EmbeddingBundle(
        model=model, model_version=model_version, dim=int(dim or mat.shape[-1]),
        unit_ids=ids, vectors=mat, units=units_meta, skipped=skipped,
        renormalized=renormalized,
    )
    if len(version_counts) > 1:
        bundle.skipped.append({
            "unit_id": 0,
            "reason": "库内存在多个 model_version: " + ", ".join(sorted(version_counts))
                      + f"; 已按众数 {model_version} 标注, 混版本不可直接比较",
        })
    return bundle


def write_bundle(bundle: EmbeddingBundle, out_path: str) -> tuple[str, str]:
    """写 ``.npz``(数组) + 同名 ``.json``(说明书); 返回两个路径。"""
    npz_path = out_path if out_path.lower().endswith(".npz") else out_path + ".npz"
    manifest_path = os.path.splitext(npz_path)[0] + ".json"
    for path in (npz_path, manifest_path):
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)

    np.savez(
        npz_path,
        unit_ids=np.asarray(bundle.unit_ids, dtype=np.int64),
        vectors=np.asarray(bundle.vectors, dtype=np.float32),
        model=np.array(bundle.model),
        model_version=np.array(bundle.model_version),
        schema=np.array(EMBEDDING_SCHEMA),
    )
    # 先写 npz 再写 json: 下游以 json 存在为"导出完成"的信号
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(bundle.manifest(), fh, ensure_ascii=False, indent=2)
    return npz_path, manifest_path


def read_npz(npz_path: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """读回 ``(unit_ids, vectors, meta)``; 校验 schema 与归一化, 供测试与下游 Python 端复用。"""
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in NPZ_KEYS if k not in data]
        if missing:
            raise ValueError(f"{npz_path} 缺少数组: {missing}")
        ids = np.asarray(data["unit_ids"], dtype=np.int64)
        vectors = np.asarray(data["vectors"], dtype=np.float32)
        meta = {
            "schema": str(data["schema"]) if "schema" in data else "",
            "model": str(data["model"]) if "model" in data else "",
            "model_version": str(data["model_version"]) if "model_version" in data else "",
        }
    if ids.size != vectors.shape[0]:
        raise ValueError(f"unit_ids({ids.size}) 与 vectors({vectors.shape[0]}) 行数不一致")
    if vectors.size:
        norms = np.linalg.norm(vectors, axis=1)
        if np.count_nonzero(np.abs(norms - 1.0) > _UNIT_TOL):
            raise ValueError("vectors 不是单位向量(契约要求 L2 归一化)")
    meta["dim"] = int(vectors.shape[1]) if vectors.ndim == 2 else 0
    return ids, vectors, meta


def text_payload(
    texts: Sequence[str], vectors: np.ndarray, model: str, model_version: str,
) -> dict[str, Any]:
    """文本向量的 JSON 契约(``audio-encode`` 的输出)。"""
    if len(texts) != len(vectors):
        raise ValueError(f"文本数 {len(texts)} 与向量数 {len(vectors)} 不一致")
    mat = l2_normalize(np.asarray(vectors, dtype=np.float32))
    return {
        "schema": TEXT_SCHEMA,
        "generated_at": _now(),
        "model": model,
        "model_version": model_version,
        "dim": int(mat.shape[1]) if mat.ndim == 2 else 0,
        "normalized": True,
        "dtype": "float32",
        "metric": "cosine",
        "count": len(texts),
        "vectors": [
            {"text": text, "vector": [round(float(v), 6) for v in row]}
            for text, row in zip(texts, mat)
        ],
    }


def summarize(bundle: EmbeddingBundle) -> str:
    """终端摘要: 条数/维度/模型版本, 以及跳过了多少条。"""
    parts = [
        f"{bundle.count} 条 x {bundle.dim} 维",
        f"model={bundle.model}",
        f"version={bundle.model_version or '未知'}",
    ]
    if bundle.renormalized:
        parts.append(f"重新归一化 {bundle.renormalized} 条")
    if bundle.skipped:
        parts.append(f"跳过 {len(bundle.skipped)} 条")
    return ", ".join(parts)


def find_vector(bundle: EmbeddingBundle, unit_id: int) -> Optional[np.ndarray]:
    """按 unit_id 取向量(测试与调试用; 下游走 npz 即可)。"""
    try:
        idx = bundle.unit_ids.index(int(unit_id))
    except ValueError:
        return None
    return bundle.vectors[idx]
