"""切片语义: 用 Qwen2.5-VL(mlx-vlm) 一次生成 描述 + 情绪 + 景别 + 内容。

未安装 mlx-vlm 或加载失败时 ``load_model`` 返回 None, pipeline 自动跳过,
只保留经典 CV 标签(字幕/光线/色调/运镜/动态)。
mlx-vlm 走 Apple Silicon 原生 MLX 加速, 在 M 系列芯片上比 transformers + MPS 快。
"""
from __future__ import annotations

import logging
import os
import re
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional, TypeVar

import cv2
import numpy as np

from .config import (
    AROUSAL_LABELS, AROUSAL_VALUES, CAPTION_FIELDS, CROWD_LABELS, DESCRIPTION_FIELDS,
    ERA_LABELS, MOOD_LABELS, OBJECT_LABELS, SHOT_SCALE_LABELS, USE_LABELS,
    VALENCE_LABELS, VALENCE_VALUES, CaptionConfig, build_caption_prompt,
)
from .features import _read_at
from .models import MediaUnit

log = logging.getLogger(__name__)

_T = TypeVar("_T")

# 词表唯一来源在 config.py(prompt / 解析 / 标签字典共用), 这里只做形状转换。
# 情绪保持声明顺序: 子串匹配命中多个时按顺序取前 2 个(与初版行为一致)。
SHOT_SCALES = set(SHOT_SCALE_LABELS)
MOOD_ORDERED = list(MOOD_LABELS)
MOOD_TAGS = set(MOOD_ORDERED)
# 内容主体规范类别 + 常见同义词归一(保证内容标签可检索、不碎片化)
CONTENT_CANONICAL = {
    "人物", "动物", "建筑", "风景", "车辆", "物品", "文字",
    "静物", "美食", "城市", "天空", "大海", "雪景", "夜景",
}
CONTENT_SYNONYMS = {
    "人": "人物", "男子": "人物", "男人": "人物", "女人": "人物",
    "女孩": "人物", "男孩": "人物", "老人": "人物", "小孩": "人物",
    "孩子": "人物", "农夫": "人物", "农民": "人物", "囚犯": "人物",
    "马": "动物", "牛": "动物", "狗": "动物", "猫": "动物", "鸟": "动物",
    "房子": "建筑", "房屋": "建筑", "谷仓": "建筑", "农舍": "建筑", "雕像": "建筑",
    "车": "车辆", "马车": "车辆", "汽车": "车辆",
    "船": "车辆", "船只": "车辆", "飞机": "车辆", "火车": "车辆", "自行车": "车辆",
    "树": "风景", "山": "风景", "田野": "风景", "草地": "风景",
    # balanced 变体爱说具体主体(A/B 实测内容字段 29/200 因这些词被丢)
    "自然": "风景", "自然物": "风景", "天空": "风景", "海": "风景", "雪": "风景",
    "家具": "物品", "食物": "物品", "餐具": "物品", "手机": "物品",
    "电脑": "物品", "书": "物品", "画": "物品", "衣服": "物品",
}

# 物件: prompt 的物件词表是粗类目(家具/食物/电子设备…), 模型却爱说具体名词
# (手机/床单/酒杯/帽子)。不做归一, 整个物件字段会被丢掉 —— A/B 实测 balanced 变体
# 57/200 因此丢物件, base 也有 21/200。这里只做"具体名词 -> 类目"的映射,
# 不改词表(不新增标签, 维度键与唯一约束都不动), 未列出的词仍然丢弃。
OBJECT_SYNONYMS = {
    "手机": "电子设备", "电脑": "电子设备", "电视": "电子设备", "相机": "电子设备",
    "耳机": "电子设备", "屏幕": "电子设备", "平板": "电子设备", "键盘": "电子设备",
    "笔记本": "电子设备", "显示器": "电子设备", "电话": "电子设备",
    "船": "交通工具", "船只": "交通工具", "火车": "交通工具", "飞机": "交通工具",
    "自行车": "交通工具", "摩托": "交通工具", "马车": "交通工具",
    "床": "家具", "床单": "家具", "被子": "家具", "枕头": "家具", "沙发": "家具",
    "桌子": "家具", "椅子": "家具", "书架": "家具", "柜子": "家具", "门窗": "家具",
    "水果": "食物", "面包": "食物", "菜": "食物", "肉": "食物", "蛋糕": "食物",
    "咖啡": "食物", "酒杯": "食物", "酒瓶": "食物", "碗": "食物", "盘子": "食物",
    "树": "自然物", "花": "自然物", "山": "自然物", "海": "自然物", "天空": "自然物",
    "雪": "自然物", "石头": "自然物",
    "枪": "武器", "刀": "武器", "剑": "武器", "弓箭": "武器",
    "帽子": "其他物件", "衣服": "其他物件", "鞋": "其他物件", "烟斗": "其他物件",
    "雕像": "其他物件", "画": "其他物件", "书": "其他物件", "钥匙": "其他物件",
    "伞": "其他物件", "玩具": "其他物件",
}

# 效价的解析别名: 模型偶尔把「中性」缩写成「中」(与唤醒档位同字, 只认精确值)。
# 40 单元实测: balanced 变体有 45% 写成「效价：中」, 不加别名会被当成"没判出来"。
VALENCE_ALIASES: dict[str, str] = {"中": "中性"}

# 单值维度: (CaptionResult 字段名, 中文维度名)。中文名用于 support 的键("景别:全景")。
SINGLE_VALUE_FIELDS: tuple[tuple[str, str], ...] = (
    ("shot_scale", "景别"), ("content", "内容"), ("crowd", "人群"),
    ("era", "时代"), ("usage", "用途"), ("objects", "物件"),
)


@dataclass
class CaptionResult:
    """Qwen 单场景输出: 描述 + 离散语义维度 + 情绪双轴 + 多帧证据。

    ``valence`` / ``arousal`` 是 ADR 0009 的连续坐标(由档位映射而来, 不是概率);
    ``support`` / ``frame_count`` 是多帧投票的证据: 前者是「哪个取值被几帧支持」,
    后者是成功解析的帧数。3/3 只代表多帧一致, 不等于人工确认。
    """

    description: str = ""
    mood: list[str] = field(default_factory=list)   # 情绪标签(1~2 个)
    shot_scale: str = ""                             # 景别
    content: str = ""                                # 内容主体类别
    crowd: str = ""                                  # 人群规模(无人/单人/双人/多人/人群)
    era: str = ""                                    # 时代感
    usage: str = ""                                  # 这段镜头适合怎么用
    objects: str = ""                                # 画面里的主要物件类别
    valence: Optional[float] = None                  # 效价 -1/0/1(负面/中性/正面)
    arousal: Optional[float] = None                  # 唤醒 0/1/2(低/中/高)
    support: dict[str, int] = field(default_factory=dict)  # "情绪:紧张" -> 支持帧数
    frame_count: int = 0                             # 成功解析的帧数(丢弃的帧不计)
    # 原始输出(逐帧拼接)与是否撞上 max_tokens —— --dump 与质量排查用
    raw: str = ""
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """结构化字段(不含 raw/support)。

        ``caption --dump`` 与 A/B 的 ``raw.jsonl`` 共用这份 schema, 下游脚本只写一套解析。
        """
        return {
            "description": self.description,
            "mood": list(self.mood),
            "valence": self.valence,
            "arousal": self.arousal,
            "shot_scale": self.shot_scale,
            "content": self.content,
            "crowd": self.crowd,
            "era": self.era,
            "usage": self.usage,
            "objects": self.objects,
        }


def model_version() -> str:
    """mlx-vlm 的库版本(写入标签/描述的 model_version, 便于追溯批次)。"""
    try:
        from importlib.metadata import version

        return str(version("mlx-vlm"))
    except Exception:
        return ""


def load_model(mcfg: CaptionConfig) -> Optional[dict[str, Any]]:
    """加载 Qwen2.5-VL 模型; 未安装 mlx-vlm 或失败时返回 None。"""
    try:
        from mlx_vlm import load
    except ImportError:
        log.warning("未安装 mlx-vlm, 跳过切片语义 (pip install mlx-vlm)")
        return None
    started = time.time()
    log.info("加载语义模型 %s(首次会下载权重, 请稍候)…", mcfg.model)
    try:
        model, processor = load(mcfg.model)
    except Exception as exc:  # 模型名错误 / 下载失败等
        log.warning("加载语义模型失败: %s", exc)
        return None
    log.info("语义模型就绪(%.1fs)", time.time() - started)
    return {"model": model, "processor": processor}


def _generate(
    model_pack: dict[str, Any],
    image_path: str,
    mcfg: CaptionConfig,
    *,
    temperature: float = 0.0,
    repetition_penalty: Optional[float] = None,
) -> tuple[str, bool]:
    """对单帧图片生成原始文本; 返回 ``(文本, 是否撞上 max_tokens)``。

    截断必须能被上层看到: 输出逼近上限时, **按行序写在最后面的字段最先丢**,
    只看文本内容发现不了。

    ``temperature`` / ``repetition_penalty`` 只在重试时传: 首次仍走模型的贪心
    解码(与历史输出一致), 重试才换采样参数打破复读死锁。
    """
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template

    model = model_pack["model"]
    processor = model_pack["processor"]
    prompt_text = mcfg.prompt or build_caption_prompt(mcfg.prompt_variant)
    prompt = apply_chat_template(
        processor, config=model.config, prompt=prompt_text, num_images=1
    )
    sampling: dict[str, Any] = {}
    if temperature:
        sampling["temperature"] = float(temperature)
    if repetition_penalty:
        # 只惩罚最近生成段: 全量 context 会连 prompt 里的「场景/人物」字段名一起压,
        # 反而让模型不敢按格式输出。
        sampling["repetition_penalty"] = float(repetition_penalty)
        sampling["repetition_context_size"] = 64
    started = time.time()
    try:
        result = generate(
            model, processor, prompt, image=image_path,
            max_tokens=mcfg.max_tokens, **sampling,
        )
    except TypeError as exc:   # 老版本 mlx-vlm 不认这些采样参数
        if not sampling:
            raise
        log.debug("当前 mlx-vlm 不支持采样参数(%s), 回退默认解码", exc)
        result = generate(
            model, processor, prompt, image=image_path, max_tokens=mcfg.max_tokens
        )
    text = (result.text or "").strip()
    gen_tokens = int(getattr(result, "generation_tokens", 0) or 0)
    truncated = bool(mcfg.max_tokens) and gen_tokens >= int(mcfg.max_tokens)
    if truncated:
        log.warning(
            "VLM 输出撞上 max_tokens=%d(%d tok), 末尾字段可能已被截断: %s",
            mcfg.max_tokens, gen_tokens, image_path,
        )
    # 关键指标: 生成 token 数与速度。若生成 token 数贴着 max_tokens 上限, 说明模型
    # 在字段之后继续编造, 调小 caption.max_tokens 能直接省时间。
    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            "VLM %.1fs: 提示 %s tok(%s tok/s) + 生成 %s tok(%s tok/s), 上限 %d",
            time.time() - started,
            getattr(result, "prompt_tokens", "?"),
            f"{getattr(result, 'prompt_tps', 0):.1f}",
            getattr(result, "generation_tokens", "?"),
            f"{getattr(result, 'generation_tps', 0):.1f}",
            mcfg.max_tokens,
        )
    return text, truncated


def _is_degenerate(text: str) -> bool:
    """识别模型的退化输出(刷屏同一字符 / 整句复读)。

    这类输出不一定撞 max_tokens(模型也可能刷一小段就 EOS), 只看 truncated 会漏,
    所以内容上再兜一层。判据刻意保守, 只抓「明显不是描述」的形态:
    单一字符占一半以上, 或某片段连续重复 >=3 次且覆盖六成文本。
    """
    compact = "".join((text or "").split())
    if len(compact) < 20:
        return False
    if max(Counter(compact).values()) / len(compact) >= 0.5:
        return True
    # 整句复读: 按句号/换行切句后, 某一句反复出现且占据大半文本
    parts = [p.strip() for p in re.split(r"[。！？!?\n]+", text or "") if p.strip()]
    total = sum(len(p) for p in parts)
    if not parts or total < 20:
        return False
    sent, count = Counter(parts).most_common(1)[0]
    return count >= 3 and len(sent) >= 6 and count * len(sent) / total >= 0.6


def _generate_with_retry(
    model_pack: dict[str, Any], image_path: str, mcfg: CaptionConfig
) -> tuple[str, bool]:
    """生成一帧; 撞上限或退化就换采样参数**当场**重试(不留给事后批量重跑)。

    贪心解码(temperature=0)下同参数重跑必然复现同一串坏输出, 所以重试逐级加
    temperature / repetition_penalty —— 实测这一步能让复读的帧立刻回到正常七字段。
    """
    text, truncated = _generate(model_pack, image_path, mcfg)
    attempts = max(0, int(mcfg.retry_truncated))
    for i in range(attempts):
        if not truncated and not _is_degenerate(text):
            break
        log.warning(
            "语义输出%s, 当场重试 %d/%d(温度 %.2f%s)",
            "撞上 max_tokens" if truncated else "疑似退化",
            i + 1, attempts, mcfg.retry_temperature,
            f", 重复惩罚 {mcfg.retry_repetition_penalty:.2f}" if i else "",
        )
        # 第 1 次只加温度(最接近原分布), 第 2 次再叠重复惩罚压复读
        text2, truncated2 = _generate(
            model_pack, image_path, mcfg,
            temperature=mcfg.retry_temperature,
            repetition_penalty=mcfg.retry_repetition_penalty if i else None,
        )
        if text2:
            text, truncated = text2, truncated2
        if text and not truncated and not _is_degenerate(text):
            return text, False
    return text, truncated


def _clean(v: str) -> str:
    """去掉值末尾的句号/逗号等标点与空白。"""
    return v.strip().strip("。．.；;，,、/ ")


def _object_label(text: str) -> str:
    """物件: 先按词表(容忍修饰), 再按「具体名词 -> 粗类目」同义词归一, 都不中则丢弃。"""
    exact = _pick(text, OBJECT_LABELS)
    if exact:
        return exact
    raw = _clean(text)
    for word, label in OBJECT_SYNONYMS.items():
        if word in raw:
            return label
    return ""


def _parse(text: str) -> CaptionResult:
    """把 Qwen 的分行输出解析为结构化结果(容忍行序/标点/多余内容)。

    字段全集来自 :data:`config.CAPTION_FIELDS`(唯一来源); 描述只保留
    场景/人物/动作/叙事 四行 —— 这是与下游 genVideo 的稳定契约。
    """
    fields: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        for key in CAPTION_FIELDS:
            m = re.match(rf"{key}\s*[:：]\s*(.+)$", line)
            if m:
                fields[key] = _clean(m.group(1))
                break

    res = CaptionResult()
    # 描述 = 场景/人物/动作/叙事 四行拼接(缺失字段跳过)
    desc_parts = [f"{k}：{fields[k]}" for k in DESCRIPTION_FIELDS if fields.get(k)]
    res.description = "\n".join(desc_parts) or text.strip()

    # 情绪: 在整个情绪串里按合法标签子串匹配(容忍"略带孤独"这类修饰)
    mood_raw = fields.get("情绪", "")
    res.mood = [tag for tag in MOOD_ORDERED if tag in mood_raw][:2]

    if fields.get("景别") in SHOT_SCALES:
        res.shot_scale = fields["景别"]
    if fields.get("内容"):
        raw = fields["内容"].split("/")[0].strip()[:16]  # 取第一个主体
        if raw in CONTENT_CANONICAL:
            res.content = raw
        elif raw in CONTENT_SYNONYMS:
            res.content = CONTENT_SYNONYMS[raw]
        # 其余未知词丢弃, 保持标签字典干净

    # 附加维度: 只认词表内的值(模型偶尔会自造词), 缺字段/未知词一律留空
    res.crowd = _pick(fields.get("人群"), CROWD_LABELS)
    res.era = _pick(fields.get("时代"), ERA_LABELS)
    res.usage = _pick(fields.get("用途"), USE_LABELS)
    res.objects = _object_label(fields.get("物件", ""))

    # 情绪双轴: 档位 -> 数值; 词表外的回答留 None(不猜中间值)
    valence = _pick(fields.get("效价"), VALENCE_LABELS) or VALENCE_ALIASES.get(
        fields.get("效价", "").strip(), ""
    )
    if valence:
        res.valence = VALENCE_VALUES[valence]
    arousal = _pick(fields.get("唤醒"), AROUSAL_LABELS)
    if arousal:
        res.arousal = AROUSAL_VALUES[arousal]
    return res


def _pick(value: Optional[str], allowed: tuple[str, ...]) -> str:
    """受限词表取值: 先整体包含匹配, 再容忍模型把「无物件/无人」简写成「无」。"""
    raw = (value or "").strip()
    if not raw:
        return ""
    for item in allowed:
        if item in raw:
            return item
    if raw in ("无", "没有", "none", "None"):
        for item in allowed:
            if item.startswith("无"):
                return item
    return ""


def _nearest_sample(
    samples: list[tuple[float, np.ndarray]], t: float, max_gap: float
) -> Optional[np.ndarray]:
    """取离目标时刻最近的已采样帧; 偏差超过 max_gap 返回 None(调用方回退精确 seek)。"""
    if not samples:
        return None
    ts, frame = min(samples, key=lambda s: abs(s[0] - t))
    if max_gap is not None and abs(ts - t) > max_gap:
        return None
    return frame


def _resize_for_model(frame: np.ndarray, image_size: int) -> np.ndarray:
    """降采样再送模型: 全分辨率会拖慢视觉编码, 768 长边对语义已足够。"""
    h, w = frame.shape[:2]
    scale = min(1.0, image_size / max(1, max(h, w)))
    if scale < 1.0:
        return cv2.resize(frame, (max(1, int(w * scale)), max(1, int(h * scale))))
    return frame


def _completeness(r: CaptionResult) -> int:
    """一帧解析出多少个字段(描述四行 + 情绪 + 单值维度 + 双轴)。"""
    score = len([ln for ln in r.description.splitlines() if ln.strip()])
    score += len(r.mood)
    score += sum(1 for name, _ in SINGLE_VALUE_FIELDS if getattr(r, name))
    score += int(r.valence is not None) + int(r.arousal is not None)
    return score


def _most_complete(results: list[CaptionResult]) -> CaptionResult:
    """字段最完整的那一帧; 并列取靠前帧(``max`` 返回第一个最大值, 结果确定)。"""
    return max(results, key=_completeness)


def _vote(values: list[Optional[_T]], best_value: Optional[_T]) -> Optional[_T]:
    """多帧多数投票(文本与数值共用)。

    并列时取**最完整那一帧**的取值(它有画面位置, 不是随机挑); 全空返回 None。
    """
    kept = [v for v in values if v is not None and v != ""]
    if not kept:
        return None
    counts = Counter(kept)
    top = max(counts.values())
    winners = [v for v in counts if counts[v] == top]
    if len(winners) == 1:
        return winners[0]
    return best_value if best_value in winners else winners[0]


def _merge_frames(
    parsed: list[CaptionResult], *, vote_scope: str = "all",
) -> CaptionResult:
    """把多帧解析结果合并成一条(纯函数, 单测直接喂 ``_parse`` 的结果)。

    ``vote_scope="mood"``: **只有情绪**按多帧投票, 描述/单值维度/双轴取最完整那一帧。
    实测情绪逐帧一致率约 1/3, 景别/内容 84–88% —— 其余维度多帧几乎不改变结果,
    却要多付 3 倍推理, 所以生产默认只给情绪投票(见 ``CaptionConfig.vote_scope``)。
    这种模式下只有情绪标签带 ``support``, 其余维度不写证据(不伪造"1/3 支持")。
    """
    merged = CaptionResult()
    if not parsed:
        return merged
    best = _most_complete(parsed)
    merged.frame_count = len(parsed)
    merged.description = best.description
    mood_only = str(vote_scope or "all").lower() == "mood" and len(parsed) >= 2
    merged.valence = best.valence if mood_only else _vote(
        [r.valence for r in parsed], best.valence
    )
    merged.arousal = best.arousal if mood_only else _vote(
        [r.arousal for r in parsed], best.arousal
    )

    support: dict[str, int] = {}
    for name, label in SINGLE_VALUE_FIELDS:
        if mood_only:
            value = getattr(best, name) or ""
        else:
            value = _vote([getattr(r, name) for r in parsed], getattr(best, name)) or ""
        if not value:
            continue
        setattr(merged, name, value)
        if not mood_only:
            support[f"{label}:{value}"] = sum(
                1 for r in parsed if getattr(r, name) == value
            )

    mood_counts = Counter(m for r in parsed for m in r.mood)
    if merged.frame_count == 1:
        merged.mood = [m for m in MOOD_ORDERED if m in mood_counts][:2]
    else:
        # 多帧: 至少 2 帧支持才算达成一致(2 帧时即要求两帧都同意), 最多保留 2 个
        keep = [m for m in MOOD_ORDERED if mood_counts[m] >= 2]
        keep.sort(key=lambda m: (-mood_counts[m], MOOD_ORDERED.index(m)))
        merged.mood = keep[:2]
    for m in merged.mood:
        support[f"情绪:{m}"] = mood_counts[m]
    merged.support = support
    return merged


def _describe_frames(
    frames: list[np.ndarray], model_pack: dict[str, Any], mcfg: CaptionConfig
) -> CaptionResult:
    """对若干帧逐帧生成语义, 再按**多数投票**合并(ADR 0009)。

    与旧行为(情绪取并集 / 单值先到先得 / 描述 " / " 拼接)的区别:

    - 单值维度(景别/内容/人群/时代/用途/物件)取多数, 并列时取字段最完整那一帧的值;
    - 情绪只保留被 ≥2 帧支持的取值(1 帧时按解析结果直接取), 并列按 ``MOOD_ORDERED``
      顺序, 保证同一次运行结果确定;
    - 效价/唤醒取数值多数(独立观察画面得出, 不由情绪标签查表);
    - 描述取字段最完整的那一帧 —— 多段拼接会污染 FTS 与下游 genVideo 的分段契约。

    每帧已当场重试过(见 ``_generate_with_retry``); 仍截断/退化的输出**丢弃**且
    **不计入 frame_count**: 证据只数真正解析成功的帧, 3/3 才有"多帧一致"的含义。
    """
    raws: list[str] = []
    parsed: list[CaptionResult] = []
    dropped = 0
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as fh:
            tmp_path = fh.name
        for frame in frames:
            frame = _resize_for_model(frame, mcfg.image_size)
            if not cv2.imwrite(tmp_path, frame):
                continue
            txt, truncated = _generate_with_retry(model_pack, tmp_path, mcfg)
            if not txt:
                continue
            raws.append(txt)          # 坏输出也留在 raw 里, --dump 才能复核
            if truncated or _is_degenerate(txt):
                dropped += 1
                log.warning(
                    "丢弃截断/退化的语义输出(重试 %d 次仍失败), 该帧不计入证据",
                    int(mcfg.retry_truncated),
                )
                continue
            parsed.append(_parse(txt))
    finally:
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    merged = _merge_frames(parsed, vote_scope=str(mcfg.vote_scope or "all"))
    merged.raw = "\n---\n".join(raws)
    if not merged.frame_count:
        # 只有「一帧可用都没有」才算截断失败; 多帧里坏一帧不该让整条结果被丢弃
        merged.truncated = bool(dropped)
    return merged


def scene_description(
    cap: Any,
    scene: MediaUnit,
    fps: float,
    model_pack: dict[str, Any],
    mcfg: CaptionConfig,
    frames: Optional[list[tuple[float, np.ndarray]]] = None,
) -> CaptionResult:
    """对单个单元抽帧并生成结构化语义; 多帧时按多数投票合并(见 ``_describe_frames``)。

    取帧时刻: 1 帧取中点; 3 帧取 20%/50%/80%(不贴首尾, 避开转场边缘的混合帧)。

    ``frames`` 是特征阶段已采好的 ``[(时刻, 帧)]``; 传入时优先复用最近的一帧,
    省掉一次随机 seek(4K 上约 0.45s)。偏差超过 ``mcfg.reuse_max_gap`` 才回退 seek。
    """
    n = max(1, int(mcfg.max_frames))
    start = scene.start_time or 0.0
    end = scene.end_time if scene.end_time is not None else start
    duration = scene.duration or 0.0
    # 时长门槛: 多帧推理是 3 倍成本, 短切/空镜的画面几乎不变, 给它多帧是浪费。
    min_dur = float(mcfg.multi_frame_min_duration or 0.0)
    if n > 1 and min_dur > 0 and duration < min_dur:
        n = 1
    if n == 1:
        times = [start + duration / 2.0]
    else:
        lo = start + duration * 0.2
        hi = end - duration * 0.2
        times = list(np.linspace(lo, hi, n))

    picked: list[np.ndarray] = []
    for t in times:
        frame = _nearest_sample(frames, t, mcfg.reuse_max_gap) if frames else None
        if frame is None:
            frame = _read_at(cap, t, fps, scene)
        if frame is not None:
            picked.append(frame)
    res = _describe_frames(picked, model_pack, mcfg)

    # 兜底换帧: 个别画面会让这个 4bit 模型稳定输出 "!!!!"(换温度/重复惩罚都无效,
    # 但同一场景换个时刻就正常)。此时重抽 20%/80% 处的帧, 画面仍具代表性。
    if res.truncated and int(mcfg.retry_truncated) > 0 and duration > 0:
        for frac in (0.2, 0.8):
            alt = _read_at(cap, start + duration * frac, fps, scene)
            if alt is None:
                continue
            res2 = _describe_frames([alt], model_pack, mcfg)
            if res2.description:
                log.info("原帧触发模型退化, 换到场景 %.0f%% 处重抽后取到语义", frac * 100)
                return res2
    return res


def describe_image(
    path: str, model_pack: dict[str, Any], mcfg: CaptionConfig
) -> CaptionResult:
    """对一张图片直接生成结构化语义(图片没有时间轴, 不需要 seek)。"""
    from .media import read_image

    frame = read_image(path)   # 按 EXIF Orientation 摆正
    if frame is None:
        log.warning("读不到图片, 跳过语义: %s", path)
        return CaptionResult()
    return _describe_frames([frame], model_pack, mcfg)
