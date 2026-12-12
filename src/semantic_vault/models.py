"""数据模型: 媒体资产、语义单元、技术特征与语义标签。

命名约定(见 GLOSSARY.md):
- **Asset**: 一个原始媒体文件(视频/音频/图片), 按路径唯一, 永不移动/复制。
- **Media Unit**: 参与语义分析与检索的对象(视频镜头 / 音频整首或切段 / 图片),
  只记录源文件上的时间范围, 不落盘。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

# 媒体类型
KIND_VIDEO = "video"
KIND_AUDIO = "audio"
KIND_IMAGE = "image"
KINDS = (KIND_VIDEO, KIND_AUDIO, KIND_IMAGE)
KIND_LABELS = {KIND_VIDEO: "视频", KIND_AUDIO: "音频", KIND_IMAGE: "图片"}


@dataclass
class AssetInfo:
    """原始媒体文件的静态信息(只读, 不移动文件)。"""

    path: str
    name: str
    kind: str = KIND_VIDEO
    width: int = 0
    height: int = 0
    fps: float = 0.0
    total_frames: int = 0
    duration: Optional[float] = None
    has_audio: bool = False
    mime: str = ""
    size_bytes: int = 0
    bitrate: Optional[int] = None
    sample_rate: Optional[int] = None
    channels: Optional[int] = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MediaUnit:
    """一个语义单元。

    视频/音频切片用 ``[start_time, end_time)`` 表达, 单位秒;
    图片没有时间轴, 两个字段都是 ``None``(不用 0 伪装)。
    """

    index: int
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    frame_start: int = 0
    frame_end: int = 0

    @property
    def duration(self) -> Optional[float]:
        if self.start_time is None or self.end_time is None:
            return None
        return self.end_time - self.start_time


@dataclass
class UnitTags:
    """单元的分类标签(机器可读分类)。"""

    shot_type: str = "unknown"      # static | smooth | dynamic
    content: str = "unknown"        # talking_head | title_card | text_overlay | b_roll
    audio: str = "unknown"          # speech | music | sfx | ambience | silence | mixed | no_audio
    pace: str = "unknown"           # fast_cut | normal | slow | long_take
    suggested_use: str = "一般素材"   # 面向剪辑师的使用建议

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class UnitFeatures:
    """单元的技术特征(可测量、可验证; 检索/标签判定用)。

    视觉特征对图片同样适用(图片按单帧计算, 运动/光流为 0)。
    音频特征来自 :mod:`semantic_vault.audio` 的 DSP。
    ``extra`` 存放类型相关的补充数值(写入 ``features_json``)。
    """

    brightness: Optional[float] = None
    saturation: Optional[float] = None
    is_bw: bool = False            # 采样帧平均饱和度低于阈值 -> 黑白片
    sharpness: Optional[float] = None
    motion: Optional[float] = None
    face_ratio: Optional[float] = None
    flow_mag: Optional[float] = None           # 光流平均幅值(运镜)
    flow_coherence: Optional[float] = None     # 光流方向一致性 0~1(摇移 vs 手持)
    flow_radial: Optional[float] = None        # 光流径向分量(-1~1, 推/拉)
    text_score: Optional[float] = None
    lower_text_score: Optional[float] = None   # 画面底部 1/3 的边缘密度(字幕)
    mean_r: Optional[float] = None
    mean_g: Optional[float] = None
    mean_b: Optional[float] = None
    # 音频 DSP
    rms: Optional[float] = None
    zcr: Optional[float] = None
    speech_ratio: Optional[float] = None
    music_ratio: Optional[float] = None
    silence_ratio: Optional[float] = None
    bpm: Optional[float] = None
    loudness_db: Optional[float] = None
    peak_db: Optional[float] = None
    spectral_centroid: Optional[float] = None
    spectral_flatness: Optional[float] = None
    spectral_rolloff: Optional[float] = None
    onset_rate: Optional[float] = None
    fade_in: Optional[float] = None
    fade_out: Optional[float] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in asdict(self).items():
            if key == "extra":
                continue
            out[key] = round(value, 4) if isinstance(value, float) else value
        out.update(self.extra)
        return out


@dataclass
class TagHit:
    """一条标签命中: 名称 + 来源 + 模型分数(不是概率)。"""

    name: str
    source: str = "auto"          # user | vlm | clap | dsp | ocr | cv | auto
    score: Optional[float] = None      # 模型原始分数(CLAP 余弦等)
    confidence: Optional[float] = None  # 0~1 判定置信度(事件判定用)
    model_name: str = ""
    model_version: str = ""
    status: str = "detected"           # detected | uncertain(命中但前两名太近)
    # 标签类别: 空 = 交给 db 归到「其他」。CLAP 分维度打标时写维度名(来源/乐器/情绪…)
    category: str = ""
    # 显式维度键(ADR 0008)。留空时由 db 按 category + 素材类型推导, 一般不用手写。
    dimension_key: str = ""
    # 多帧证据(视觉标签用): 支持帧数 / 实际成功分析帧数。3/3 只代表多帧一致,
    # 不等于人工确认, 也不是校准后的概率。
    support_count: Optional[int] = None
    frame_count: Optional[int] = None


def tag_hits(names: list[str], source: str = "auto", **kwargs: Any) -> list[TagHit]:
    """把标签名列表转成 ``TagHit`` 列表(同一来源/模型)。"""
    return [TagHit(name=n, source=source, **kwargs) for n in names if n]


@dataclass
class UnitResult:
    """一个单元的完整结果: 范围 + 分类标签 + 技术特征 + 标签命中 + 描述 + OCR。"""

    unit: MediaUnit
    tags: UnitTags
    features: UnitFeatures
    hits: list[TagHit] = field(default_factory=list)
    clip_path: Optional[str] = None
    description: str = ""            # 结构化描述(VLM / CLAP+DSP 模板, 可选)
    description_source: str = ""     # dsp | clap | vlm | user
    description_model: str = ""      # 生成描述用的模型名
    ocr_text: str = ""               # 图中文字(图片/关键帧), 与描述分开存
    # ---- 情绪双轴(ADR 0009) ----
    # 离散情绪标签(unit_tags)负责精确检索, 这两个连续值负责「相近情绪」的排序。
    # 值来自模型对档位的判断(-1/0/1 与 0/1/2), 不是校准后的概率; None = 没判出来。
    valence: Optional[float] = None
    arousal: Optional[float] = None
    emotion_model: str = ""          # 写入这两个值的模型名(追溯批次)
    emotion_version: str = ""        # 模型库版本(mlx-vlm 版本)
    # ---- 画面文字事实(分析侧算一次, 生成侧只读) ----
    # None/空 = 没算过; 0 = 算过且没有文字
    text_lines: int = 0              # 采样帧里最多的 OCR 行数(演职员表这类满屏文字靠它)
    ocr_frames: str = ""             # 逐帧 OCR 行框 JSON(见 textfacts.py)
    # ---- 画面判定(见 screen.py; screen_version 为 0 表示没判过) ----
    is_ad: bool = False
    ad_hits: str = ""                # 「娱乐城、百家乐」; 空 = 无命中
    text_card: bool = False          # 演职员表 / 标题卡
    text_level: str = ""             # none | sparse | dense; 空 = 没判过
    has_subtitle: bool = False
    subtitle_band: float = 0.0       # 贴底字幕要裁掉的比例(has_subtitle 为假时恒为 0)
    screen_version: int = 0

    @property
    def content_tags(self) -> list[str]:
        return [h.name for h in self.hits]

    @property
    def tag_sources(self) -> dict[str, str]:
        return {h.name: h.source for h in self.hits}

    def to_dict(self) -> dict[str, Any]:
        d = self.unit
        return {
            "index": d.index,
            "start": round(d.start_time, 3) if d.start_time is not None else None,
            "end": round(d.end_time, 3) if d.end_time is not None else None,
            "duration": round(d.duration, 3) if d.duration is not None else None,
            "frame_start": d.frame_start,
            "frame_end": d.frame_end,
            "tags": self.tags.to_dict(),
            "content_tags": self.content_tags,
            "features": self.features.to_dict(),
            "clip": self.clip_path,
            "description": self.description,
            "description_source": self.description_source,
            "description_model": self.description_model,
            "ocr_text": self.ocr_text,
        }
