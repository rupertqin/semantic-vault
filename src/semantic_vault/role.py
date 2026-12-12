"""音频用途(role)判定: 纯向量运算, 与文件名无关。

用途分类**完全由音频内容驱动**: 未来素材可能叫 ``48K_1874446514.m4a`` 这种
无意义名字, 所以不能用文件名关键词。做法是把每个用途展开成一组英文提示词
(CLAP 的训练语料是英文), 用已入库的音频向量与提示词向量做余弦, 取该类
**最大**相似度作为该类分数 —— 同一用途的不同措辞得分差异很大, 最大值比
均值对召回更友好。

CLAP 是对比检索模型, 不是"听音理解"模型, 能力边界要诚实:

- 配乐 vs 音效: 通常可分;
- 音效 vs 转场: 最弱的一对(都是短促、冲击类), margin 经常很小;
- 纯和弦/纯氛围: 可能所有候选都低于阈值。

因此结果带 ``margin``(第一名与第二名之差), 低分或低 margin 一律标
``needs_review`` 交人工核对, 而不是硬判。见 ``docs/adr/0003``。

本模块只做 "向量 -> 用途", 不加载模型、不读写库、不碰文件, 便于单测。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np

# 用途 -> 英文提示词(CLAP 语料为英文, 中文提示词相似度会整体偏低)。
# 每类**保持 6 条**: 分数取类内最大值, 提示词多的类会白白占便宜(实测 4~7 条时
# 「掌声/人群」被拉进 transition), 数量对齐能去掉这个系统性偏差。
# 具体音效词(applause/telephone ring/page turn)必须写在 sfx 里, 否则宽带噪声类
# 音效会被 whoosh/riser 抢走。
ROLE_PROMPTS: dict[str, tuple[str, ...]] = {
    "music": (
        "background music",
        "instrumental music",
        "cinematic soundtrack",
        "melodic piano music",
        "orchestral score",
        "upbeat corporate music",
    ),
    "sfx": (
        "sound effect",
        "foley sound",
        "applause and clapping",
        "telephone ring",
        "page turn sound",
        "footsteps on leaves",
    ),
    "ambience": (
        "ambient background noise",
        "forest ambience birds",
        "rain and wind ambience",
        "ocean waves ambience",
        "crowd chatter ambience",
        "continuous nature soundscape",
    ),
    "transition": (
        "transition whoosh",
        "riser sound effect",
        "swoosh transition",
        "cinematic braam impact",
        "dramatic sting",
        "glitch transition sweep",
    ),
    "speech": (
        "human speech",
        "narration voice over",
        "people talking",
        "person speaking",
        "podcast host speaking",
        "voice announcement",
    ),
}

# 用途 -> 文件夹名(英文)。这些路径会进 catalog/manifest/下游 ffmpeg 命令,
# 非 ASCII 中文在 shell 引号、脚本、容器里是长期坑; 中文只作展示名(ROLE_LABELS)。
ROLE_DIRS: dict[str, str] = {
    "music": "music",
    "sfx": "sfx",
    "ambience": "ambience",
    "transition": "transition",
    "speech": "speech",
}

# 用途 -> 中文展示名(终端报告与 catalog 的 role_label)
ROLE_LABELS: dict[str, str] = {
    "music": "配乐",
    "sfx": "音效",
    "ambience": "环境音",
    "transition": "转场",
    "speech": "人声",
}

# 判定不可靠时进这个目录, 由人工听完再改判
REVIEW_DIR = "review"
UNKNOWN_ROLE = "unknown"

# 用途 -> ``units.audio`` 分类(沿用既有枚举; 转场在检索里归入音效, 细类看 role 列)
ROLE_AUDIO_CLASS: dict[str, str] = {
    "music": "music",
    "sfx": "sfx",
    "ambience": "ambience",
    "speech": "speech",
    "transition": "sfx",
}

# 用途 -> 建议用途文案(写入 units.suggested_use)
ROLE_USE: dict[str, str] = {
    "music": "背景音乐素材",
    "sfx": "音效素材",
    "ambience": "环境音素材",
    "speech": "人声素材",
    "transition": "转场音效素材",
}


class RoleError(RuntimeError):
    """用途判定不可用(提示词为空、维度不匹配等)。"""


@dataclass(frozen=True)
class RoleVerdict:
    """一条音频的用途判定结果(可审计: 保留四类分数与第二候选)。"""

    role: str
    score: float
    margin: float
    second: str
    scores: dict[str, float]
    needs_review: bool


def flatten_prompts(
    prompts: Mapping[str, Sequence[str]],
) -> tuple[list[str], list[str]]:
    """把 ``{用途: [提示词]}`` 摊平成 (文本列表, 对应用途列表)。

    返回的两个列表等长且顺序一致, 直接喂给 CLAP 的文本编码器。
    """
    texts: list[str] = []
    owners: list[str] = []
    for role, items in prompts.items():
        for text in items:
            text = (text or "").strip()
            if not text:
                continue
            texts.append(text)
            owners.append(role)
    if not texts:
        raise RoleError("用途提示词为空")
    return texts, owners


def score_vector(
    vec: np.ndarray, text_features: np.ndarray, owners: Sequence[str]
) -> dict[str, float]:
    """算每个用途的分数(该用途下所有提示词相似度的最大值)。"""
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    feats = np.asarray(text_features, dtype=np.float32)
    if feats.ndim != 2 or feats.shape[1] != vec.size:
        raise RoleError(
            f"向量维度不匹配: 音频 {vec.size} vs 提示词 {feats.shape}"
        )
    if feats.shape[0] != len(owners):
        raise RoleError(
            f"提示词向量数 {feats.shape[0]} 与用途标注数 {len(owners)} 不一致"
        )
    sims = feats @ vec
    scores: dict[str, float] = {}
    for role, sim in zip(owners, sims):
        value = float(sim)
        if value > scores.get(role, -np.inf):
            scores[role] = value
    return scores


def is_reliable(
    score: Optional[float],
    margin: Optional[float],
    min_score: float,
    min_margin: float,
) -> bool:
    """分数/margin 是否足够可信(唯一闸门实现, classify 与 organize 共用)。

    ``min_score`` 与 ``min_margin`` 都是"不可靠闸门", 不是概率阈值 ——
    CLAP 的相似度没有校准, 只能靠实测分布来定, 默认值仅为起点。
    """
    if score is None or margin is None:
        return False
    return float(score) >= min_score and float(margin) >= min_margin


def classify(
    vec: Optional[np.ndarray],
    text_features: Optional[np.ndarray],
    owners: Sequence[str],
    min_score: float = 0.15,
    min_margin: float = 0.03,
) -> RoleVerdict:
    """判定用途; 向量缺失/分数过低/前两名太近 -> ``needs_review``。"""
    if vec is None or text_features is None:
        return RoleVerdict(
            role=UNKNOWN_ROLE, score=0.0, margin=0.0, second=UNKNOWN_ROLE,
            scores={}, needs_review=True,
        )
    scores = score_vector(vec, text_features, owners)
    if not scores:
        return RoleVerdict(
            role=UNKNOWN_ROLE, score=0.0, margin=0.0, second=UNKNOWN_ROLE,
            scores={}, needs_review=True,
        )
    order = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    top_role, top_score = order[0]
    second_role, second_score = order[1] if len(order) > 1 else (UNKNOWN_ROLE, 0.0)
    margin = top_score - second_score
    return RoleVerdict(
        role=top_role,
        score=round(top_score, 4),
        margin=round(margin, 4),
        second=second_role,
        scores={k: round(v, 4) for k, v in scores.items()},
        needs_review=not is_reliable(top_score, margin, min_score, min_margin),
    )


def dir_for(
    role_name: str,
    needs_review: bool,
    dirs: Optional[Mapping[str, str]] = None,
) -> str:
    """用途 + 可靠性 -> 目标文件夹名(唯一映射, 避免多处各写一份)。

    ``dirs`` 允许配置覆盖(``audio.role.dirs``); 不可靠的一律进「待核对」,
    不受目录映射影响。
    """
    if needs_review or not role_name or role_name == UNKNOWN_ROLE:
        return REVIEW_DIR
    return (dirs or ROLE_DIRS).get(role_name, REVIEW_DIR)


def target_dir(verdict: RoleVerdict, role_override: str = "") -> str:
    """用途 -> 目标文件夹名; 需人工核对的一律进「待核对」。"""
    if role_override:
        return ROLE_DIRS.get(role_override, REVIEW_DIR)
    return dir_for(verdict.role, verdict.needs_review)


def suggested_use(verdict: RoleVerdict) -> str:
    """用途 -> ``units.suggested_use``; 不可靠的加「待核对：」前缀。

    分类照写(检索仍能按 audio 类型过滤), 但用前缀表明这只是候选,
    避免把不确定的判定当成结论(ADR 0002 的精神)。
    """
    use = ROLE_USE.get(verdict.role, "")
    if not use:
        return ""
    return f"待核对：{use}" if verdict.needs_review else use


def role_label(role: str) -> str:
    """用途的展示名(未知/空值显示为「未判定」)。"""
    if not role or role == UNKNOWN_ROLE:
        return "未判定"
    return ROLE_LABELS.get(role, role)
