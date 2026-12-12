"""CLAP 零样本音频标签与音文向量检索(可选依赖)。

- 用 ``transformers`` 的 ``ClapModel``(默认 ``laion/clap-htsat-unfused``);
- 未安装 torch/transformers 时 :func:`load_model` 返回 None, 调用方自动降级为纯 DSP;
- 候选标签来自 ``config.audio.clap.labels``, **按维度独立排名**
  (见 :func:`semantic_vault.config.clap_dimensions`): 维度之间不抢 ``top_k`` 名额,
  每个维度有自己的 ``top_k / min_score / min_margin``, 维度名写进 ``tags.category``;
- 音频向量存 ``embeddings``(float32 BLOB), 用于「文字找音频」的全量余弦检索。

为什么必须分维度: 所有候选挤在一个池子里做 ``argsort`` 时, ``top_k`` 会被最泛化的
提示词占满(实测「2 秒玻璃提示音」被判成「汽车驶过 0.24 / 钢琴 0.20」)—— 加标签
不会增加信息, 只会增加竞争。分维度之后, 「来源 / 事件 / 乐器 / 风格」各自出结果,
才能组合检索。

注意: CLAP 输出的是相似度(**不是校准概率**), 所以写入 ``score`` 而不是
margin/confidence; ``uncertain`` 只是"前两名太近"的标记, 不是概率。

"分差太小"的命中会被进一步求证, 三条旁证都不新增模型:
- **措辞一致性**(本模块): 维度内所有英文措辞是否都指向同一个标签;
- **DSP 结构事实**(:mod:`semantic_vault.evidence`): 实测淡入/淡出/静音能否决
  物理上不成立的结构候选;
- **多窗口投票**(本模块): 长素材切多窗分别打标, 全局维度要求多数窗口都出现,
  局部维度(事件/结构)只要求出现一次。三条旁证都只做"确认/否决", 不产生标签。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import numpy as np

from . import audio
from .config import ClapConfig, ClapDimension, clap_dimensions, embedding_key

log = logging.getLogger(__name__)

_SAMPLE_RATE = 48000          # CLAP 的特征提取器按 48kHz 训练
_EPS = 1e-10


@dataclass(frozen=True)
class LabelHit:
    """一条维度内命中的标签(带维度名、可靠性状态与次名)。

    ``status`` 三态:
    - ``detected``: 分差够大, 直接采用;
    - ``confirmed``: 分差小于 ``min_margin``, 但维度内所有措辞都指向它 / 或已被
      DSP 结构事实裁决 —— 采信, 但保留"曾经不确定"的痕迹便于审计;
    - ``uncertain``: 分差小且没有旁证, 交人工核对。
    """

    name: str
    score: float
    dimension: str
    status: str = "detected"      # detected | confirmed | uncertain
    runner_up: str = ""           # 同维度次名(人工核对的另一半信息)
    runner_up_score: float = 0.0


@dataclass(frozen=True)
class _DimRows:
    """一个维度在 ``text_features`` 里占的行范围, 以及每行属于哪个标签。"""

    dim: ClapDimension
    start: int
    stop: int
    tag_of_row: np.ndarray        # 行 -> 标签下标
    tag_names: tuple[str, ...]
    offs: np.ndarray              # 行 -> 该标签内的第几条措辞(0/1/…), 用于措辞一致性


@dataclass
class ClapPack:
    """已加载的 CLAP 模型与文本候选向量(进程内复用)。"""

    model: Any
    processor: Any
    device: str
    dims: tuple[ClapDimension, ...]
    rows: tuple[_DimRows, ...]
    text_features: Optional[np.ndarray] = None
    meta: dict[str, Any] = field(default_factory=dict)


_MODEL_CACHE: dict[tuple, "ClapPack"] = {}


def model_version() -> str:
    """CLAP 权重无关的库版本(写入标签/向量的 model_version)。"""
    try:
        import transformers

        return str(transformers.__version__)
    except ImportError:
        return ""


def _pick_device(cfg: ClapConfig) -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if cfg.device and cfg.device != "auto":
        return cfg.device
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except AttributeError:  # pragma: no cover - 老版本 torch
        pass
    return "cpu"


def _normalize(mat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norm, _EPS)


def _cache_key(cfg: ClapConfig, dims: tuple[ClapDimension, ...]) -> tuple:
    """缓存键: 模型 + 维度结构 + 阈值。

    阈值也进来是因为打分参数冻结在 ``ClapPack`` 里 —— 同一进程内改了
    ``min_score`` 却复用旧包, 会静默沿用旧门槛。
    """
    spec = tuple(
        (d.name, d.top_k, d.min_score, d.min_margin, tuple(d.tags.items()))
        for d in dims
    )
    return (cfg.model, spec)


def _build_rows(dims: tuple[ClapDimension, ...]) -> tuple[list[str], list[_DimRows]]:
    """把维度摊平成文本列表 + 每维度的行范围(行顺序 = 编码顺序)。"""
    texts: list[str] = []
    rows: list[_DimRows] = []
    for dim in dims:
        start = len(texts)
        tag_of_row: list[int] = []
        offs: list[int] = []
        tag_names: list[str] = []
        for tag_i, (name, prompts) in enumerate(dim.tags.items()):
            tag_names.append(name)
            for i, prompt in enumerate(prompts):
                texts.append(prompt)
                tag_of_row.append(tag_i)
                offs.append(i)
        rows.append(
            _DimRows(
                dim=dim, start=start, stop=len(texts),
                tag_of_row=np.asarray(tag_of_row, dtype=np.intp),
                tag_names=tuple(tag_names),
                offs=np.asarray(offs, dtype=np.intp),
            )
        )
    return texts, rows


def load_model(cfg: ClapConfig) -> Optional[ClapPack]:
    """加载 CLAP 并缓存; 依赖缺失/加载失败/配置为空返回 None。"""
    if not cfg.enabled:
        return None
    dims = tuple(clap_dimensions(cfg))
    if not dims:
        log.warning("CLAP 标签候选为空(audio.clap.labels), 跳过音频语义")
        return None
    key = _cache_key(cfg, dims)
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        import torch  # noqa: F401
        from transformers import ClapModel, ClapProcessor
    except ImportError:
        log.info(
            '未安装 torch/transformers, 跳过 CLAP 语义标签'
            '(需要时 pip install -e ".[audio]")'
        )
        return None

    device = _pick_device(cfg)
    try:
        log.info("加载 CLAP 模型 %s(%s)…", cfg.model, device)
        model = ClapModel.from_pretrained(cfg.model)
        processor = ClapProcessor.from_pretrained(cfg.model)
        model.eval().to(device)
    except Exception as exc:  # 下载失败/设备不支持等
        log.warning("CLAP 加载失败, 跳过音频语义: %s", exc)
        return None

    texts, rows = _build_rows(dims)
    pack = ClapPack(
        model=model, processor=processor, device=device,
        dims=dims, rows=tuple(rows),
    )
    try:
        pack.text_features = _encode_text(pack, texts)
    except Exception as exc:  # pragma: no cover - 依赖 torch 行为
        log.warning("CLAP 文本编码失败, 跳过音频语义: %s", exc)
        return None
    log.info(
        "CLAP 就绪(%d 维度 / %d 个标签 / %d 条英文提示词)",
        len(dims), sum(len(d.tags) for d in dims), len(texts),
    )
    _MODEL_CACHE[key] = pack
    return pack


def _encode_text(pack: ClapPack, texts: list[str]) -> np.ndarray:
    import torch

    processor = pack.processor
    model = pack.model
    device = pack.device
    inputs = processor(text=texts, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    with torch.no_grad():
        feats = model.get_text_features(**inputs)
    return _normalize(feats.detach().cpu().numpy().astype(np.float32))


def _encode_audio(pack: ClapPack, waveform: np.ndarray) -> np.ndarray:
    import torch

    processor = pack.processor
    model = pack.model
    device = pack.device
    # transformers 新旧版本对音频入参的命名不同(audio / audios), 两种都试
    try:
        inputs = processor(audio=[waveform], sampling_rate=_SAMPLE_RATE, return_tensors="pt")
    except TypeError:
        inputs = processor(audios=[waveform], sampling_rate=_SAMPLE_RATE, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items() if hasattr(v, "to")}
    with torch.no_grad():
        feats = model.get_audio_features(**inputs)
    return _normalize(feats.detach().cpu().numpy().astype(np.float32))[0]


def _run_audio(pack: ClapPack, waveform: np.ndarray) -> np.ndarray:
    """编码音频; MPS 不支持时回退 CPU 并记住设备。"""
    try:
        return _encode_audio(pack, waveform)
    except Exception as exc:  # pragma: no cover - 设备/算子兼容性
        if pack.device == "cpu":
            raise
        log.warning("CLAP 在 %s 上失败, 回退 CPU: %s", pack.device, exc)
        pack.device = "cpu"
        pack.model.to("cpu")
        return _encode_audio(pack, waveform)


def _blocked_mask(rows: _DimRows, block: Any) -> Optional[np.ndarray]:
    """跑一遍否决规则, 返回被否掉的标签掩码(没有任何否决时返回 None)。

    否决只来自**可测量的事实**(见 :mod:`semantic_vault.evidence`), 用于剔掉物理上
    不成立的候选(例如实测淡入 0.06s 却说"渐入"), 不参与产生标签。
    """
    if block is None:
        return None
    mask = np.array([bool(block(rows.dim.name, name)) for name in rows.tag_names], dtype=bool)
    return mask if bool(mask.any()) else None


def _prompts_agree(rows: _DimRows, sims: np.ndarray, mask: Optional[np.ndarray], top_idx: int) -> bool:
    """维度内每条措辞各自排名, 是否都指向同一个标签(措辞一致性)。

    这是"分差太小"时的旁证: 分数取 max 会掩盖两条措辞意见相左的情况
    (实测「钢琴 vs 合成器」「提示音 vs 振铃」都是这么来的)。只有一条措辞时无从交叉验证。
    """
    if rows.offs.size == 0:
        return False
    max_off = int(rows.offs.max())
    if max_off < 1:
        return False
    for off in range(max_off + 1):
        part = rows.offs == off
        per_tag = np.full(len(rows.tag_names), -np.inf, dtype=np.float32)
        np.maximum.at(per_tag, rows.tag_of_row[part], sims[part])
        if mask is not None:
            per_tag[mask] = -np.inf
        if int(np.argmax(per_tag)) != top_idx:
            return False
    return True


def _score_rows(
    rows: _DimRows,
    sims: np.ndarray,
    block: Any = None,
    prompt_confirm: bool = True,
) -> list[LabelHit]:
    """单个维度内排名: 措辞取最大值 -> 否决 -> 取 top_k -> 分数/margin 闸门。"""
    dim = rows.dim
    per_tag = np.full(len(rows.tag_names), -np.inf, dtype=np.float32)
    np.maximum.at(per_tag, rows.tag_of_row, sims.astype(np.float32))
    mask = _blocked_mask(rows, block)
    if mask is not None:
        per_tag[mask] = -np.inf
    # stable: 分数打平时按配置里的书写顺序取, 保证同一批素材结果可复现
    order = np.argsort(-per_tag, kind="stable")
    top_idx = int(order[0])
    top_score = float(per_tag[top_idx])
    if not np.isfinite(top_score) or top_score < dim.min_score:
        return []
    picked: list[tuple[int, float]] = []
    for idx in order[: max(1, int(dim.top_k))]:
        score = float(per_tag[idx])
        if score < dim.min_score:
            break
        picked.append((int(idx), score))
    second_idx = int(order[1]) if order.size > 1 else None
    second = float(per_tag[second_idx]) if second_idx is not None else float("-inf")
    thin = dim.min_margin > 0 and (top_score - second) < dim.min_margin
    if not thin:
        status = "detected"
    elif prompt_confirm and _prompts_agree(rows, sims, mask, top_idx):
        status = "confirmed"
    else:
        status = "uncertain"
    out: list[LabelHit] = []
    for pos, (idx, score) in enumerate(picked):
        # 次名指的是"跟它打平/紧咬的那个": 第一名看第二名, 第二名看第一名(自己看自己没意义)
        if pos == 0:
            rival = second_idx
        else:
            rival = top_idx
        if rival is None or rival == idx:
            rival = None
        rival_score = float(per_tag[rival]) if rival is not None else 0.0
        out.append(
            LabelHit(
                name=rows.tag_names[idx], score=round(score, 4), dimension=dim.name,
                status=status,
                runner_up=rows.tag_names[rival] if rival is not None else "",
                runner_up_score=round(rival_score, 4) if rival is not None else 0.0,
            )
        )
    return out


def tag_labels(
    pack: ClapPack,
    vec: Optional[np.ndarray],
    block: Any = None,
    prompt_confirm: bool = True,
) -> list[LabelHit]:
    """用已有音频向量按维度打标(不重新解码音频)。

    与 :func:`analyze` 的区别: 后者是"解码 + 打分"耦合的新素材路径; 这里只做打分,
    供「改标签词库/收紧阈值后重算已入库素材」用 —— 向量已在库里, 纯 numpy 点积。

    ``block``: ``(维度, 标签) -> bool`` 的否决函数(实测事实剔除物理上不成立的候选)。
    """
    feats = pack.text_features
    if feats is None or vec is None:
        return []
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.size != feats.shape[1]:
        return []
    out: list[LabelHit] = []
    for rows in pack.rows:
        out.extend(_score_rows(rows, feats[rows.start:rows.stop] @ vec, block, prompt_confirm))
    return out


def encode_texts(pack: ClapPack, texts: list[str]) -> np.ndarray:
    """批量编码任意文本(用途提示词等), 返回与音频向量同空间的矩阵。"""
    return _encode_text(pack, [t for t in texts if t])


def window_ranges(
    duration: float, window: float = 30.0, max_windows: int = 4
) -> list[tuple[float, float]]:
    """把一段音频切成若干窗口(相对偏移), 首/中/尾均匀铺开。

    短素材只有一个窗口(= 改造前的行为); 长素材保证尾段一定被看到 —— 只看前 30 秒时
    97 秒曲子的 drop/outro 完全不可见, 这是"解析力度"最大的一个盲区。
    """
    duration = max(0.0, float(duration))
    window = max(1.0, float(window))
    if duration <= window:
        return [(0.0, duration)]
    count = min(max(1, int(max_windows)), max(2, int(math.ceil(duration / window))))
    if count <= 1:
        return [(0.0, window)]
    step = (duration - window) / (count - 1)
    return [(i * step, i * step + window) for i in range(count)]


def _pool(vecs: list[np.ndarray]) -> Optional[np.ndarray]:
    """多窗口聚合: 均值再 L2 归一化(保持 ADR 0004 的"余弦 = 点积"约定)。"""
    if not vecs:
        return None
    if len(vecs) == 1:
        return vecs[0]
    mean = np.mean(np.stack(vecs), axis=0, keepdims=True)
    return _normalize(mean)[0].astype(np.float32)


def encode_windows(
    path: str, start: float, end: float, pack: ClapPack, cfg: ClapConfig
) -> tuple[list[np.ndarray], Optional[np.ndarray]]:
    """逐窗口编码并聚合; 返回 ``(窗口向量, 单元向量)``。"""
    vecs: list[np.ndarray] = []
    for win_start, win_end in window_ranges(end - start, cfg.max_seconds, cfg.max_windows):
        waveform = audio.decode_pcm_array(
            path, _SAMPLE_RATE, max_seconds=win_end - win_start, start=start + win_start,
        )
        if waveform is None or waveform.size < _SAMPLE_RATE // 10:
            continue
        vecs.append(_run_audio(pack, waveform))
    return vecs, _pool(vecs)


def apply_votes(
    hits: list[LabelHit],
    window_hits: list[list[LabelHit]],
    local_dimensions: Any = (),
) -> list[LabelHit]:
    """多窗口投票: 用"每个窗口各自怎么判"给聚合结果补证据或打回。

    - **全局维度**(来源/乐器/风格/情绪/质感/节奏): 必须多数窗口都出现, 只在个别段
      出现的降级为 ``uncertain`` —— 一段 97 秒铺底的曲子, 不能因为前 8 秒有鼓就标"鼓点"。
    - **局部维度**(事件/结构): 至少出现在 1 个窗口; 出现在 0 个窗口说明它是均值造成的
      假象, 同样降级。
    - 本来就是 ``uncertain`` 但多数窗口都给出的, 升为 ``confirmed``。
    只有一个窗口时无从投票, 原样返回。
    """
    if len(window_hits) < 2:
        return hits
    votes: dict[tuple[str, str], int] = {}
    for per_window in window_hits:
        for dim, name in {(h.dimension, h.name) for h in per_window}:
            votes[(dim, name)] = votes.get((dim, name), 0) + 1
    need = (len(window_hits) + 1) // 2
    local = set(local_dimensions or ())
    out: list[LabelHit] = []
    for hit in hits:
        seen = votes.get((hit.dimension, hit.name), 0)
        if hit.dimension in local:
            if seen < 1:
                out.append(replace(hit, status="uncertain"))
            else:
                out.append(hit)
        elif seen < need:
            out.append(replace(hit, status="uncertain"))
        elif hit.status == "uncertain":
            out.append(replace(hit, status="confirmed"))
        else:
            out.append(hit)
    return out


def tag_unit(
    path: str,
    start: float,
    end: float,
    pack: ClapPack,
    cfg: ClapConfig,
    block: Any = None,
    vec: Optional[np.ndarray] = None,
) -> tuple[list[LabelHit], Optional[np.ndarray]]:
    """给一个单元打标(投票取决于窗口数); 返回 ``[LabelHit]`` 与单元向量。

    - ``vec`` 为 None: 完整路径(编码 + 聚合 + 投票), 常规解析用;
    - ``vec`` 给定: 短素材直接用库里向量打分(不重解码); 长素材仍逐窗编码,
      否则拿不到投票证据 —— 这正是"重算标签"路径也要走同一套规则的原因。
    """
    need_windows = (end - start) > cfg.max_seconds and cfg.max_windows > 1
    if vec is None or need_windows:
        vecs, pooled = encode_windows(path, start, end, pack, cfg)
        if pooled is None:
            return [], vec
        window_hits = [tag_labels(pack, v, block, cfg.prompt_confirm) for v in vecs]
        hits = tag_labels(pack, pooled, block, cfg.prompt_confirm)
        return apply_votes(hits, window_hits, cfg.local_dimensions), pooled
    return tag_labels(pack, vec, block, cfg.prompt_confirm), vec


def analyze(
    path: str,
    start: float,
    end: float,
    pack: ClapPack,
    cfg: ClapConfig,
    block: Any = None,
) -> tuple[list[LabelHit], Optional[np.ndarray]]:
    """对一段音频做零样本标签(常规解析入口, 等价于不带向量的 :func:`tag_unit`)。"""
    return tag_unit(path, start, end, pack, cfg, block)


def text_embedding(pack: ClapPack, text: str) -> Optional[np.ndarray]:
    """把查询文本编码成向量(与音频向量同空间)。"""
    if not text.strip():
        return None
    try:
        return _encode_text(pack, [text])[0]
    except Exception as exc:  # pragma: no cover
        log.warning("CLAP 文本编码失败: %s", exc)
        return None


def search_units(
    db: Any, query: str, pack: ClapPack, cfg: ClapConfig, limit: int = 20
) -> list[dict[str, Any]]:
    """用自然语言找音频单元(全量余弦; 万级单元只需几 MB 内存)。"""
    vec = text_embedding(pack, query)
    if vec is None:
        return []
    rows = db.iter_embeddings(embedding_key(cfg))
    if not rows:
        log.warning(
            "库里没有口径 %s 的音频向量: 换过窗口策略后需要重算"
            "(semantic-vault retag --refresh-embeddings)",
            embedding_key(cfg),
        )
        return []
    ids: list[int] = []
    scores: list[float] = []
    for unit_id, dim, blob in rows:
        if dim != vec.size:
            continue
        arr = np.frombuffer(blob, dtype=np.float32)
        if arr.size != vec.size:
            continue
        ids.append(unit_id)
        scores.append(float(arr @ vec))
    if not ids:
        return []
    order = np.argsort(-np.asarray(scores))[: max(1, int(limit))]
    picked = [(ids[i], scores[i]) for i in order if scores[i] >= cfg.min_score]
    if not picked:
        return []
    rows_by_id = {int(r["id"]): r for r in db.get_units_by_ids([i for i, _ in picked])}
    out: list[dict[str, Any]] = []
    for unit_id, score in picked:
        row = rows_by_id.get(unit_id)
        if row is None:
            continue
        row = dict(row)
        row["semantic_score"] = round(score, 4)
        out.append(row)
    return out
