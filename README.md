# semantic-video

本地**多模态媒体语义化**工具：把视频、音频、图片登记为「资产」，切成参与检索的「语义单元」，打上可溯源标签并写入 SQLite。视频切成镜头、音频按需切成片段、图片单张成单元，统一用标签、关键词、时长和媒体类型检索，供剪辑找素材。

> **核心约定**：源文件**保持原位、绝不移动/复制进本项目**。本工具只读源文件，把处理结果（时间范围、描述、标签、OCR）写入数据库；只有 `extract` 才会按需生成副本。
>
> **唯一例外**：`organize --apply` 会按音频用途把源文件整理到子目录（用户显式发起，用于逐条试听核对）。它同盘移动、先写 manifest、逐条同步库内路径、失败回滚，移动前备份数据库；详见 `docs/adr/0003`。

## 数据模型

```
assets ──< units ──< unit_tags >── tags
                    │
                    └──< embeddings (CLAP 向量)
```

| 表 | 说明 | 关键字段 |
|---|---|---|
| `assets` | 原始媒体文件 | `path`(唯一), `kind`(video/audio/image), `width/height`, `fps`, `duration`, `sample_rate`, `channels`, `meta_json` |
| `units` | 参与检索的语义单元 | `asset_id`, `idx`, `start_time/end_time`(图片为 **NULL**), 分类标签, 数值特征, `description*`, `ocr_text`, `valence/arousal`(情绪双轴), 画面文字事实与判定(`text_lines`/`ocr_frames`/`is_ad`/`text_card`/`text_level`/`has_subtitle`/`subtitle_band`/`screen_version`), `thumbnail_path`, `features_json` |
| `tags` | 标签字典 | `name`, `category`(中文显示名), `dimension_key`(`{video,audio,image}.{dimension}`, `UNIQUE(dimension_key, name)` — 同名标签在不同维度是两行, 见 `docs/adr/0008`) |
| `unit_tags` | 单元↔标签(多对多) | `source`(user/vlm/clap/dsp/ocr/cv/rule/auto), `score`(模型原始分数), `confidence`, `model_name/version`, `status`, `support_count/frame_count`(多帧证据, 单帧为 NULL) |
| `embeddings` | CLAP 音文向量 | `unit_id`, `model_name`, `dim`, `vector`(float32 BLOB) |
| `units_fts` | 全文索引(FTS5) | `unit_id`, `description_tokens`, `tags_text`, `ocr_tokens` |
| `events` / `event_units` / `event_evidence` | 广告事件 | `asset_id`, `start/end`, `status`, `status_source`(auto/user), 证据 |

对应关系：

| 媒体 | Asset | Media Unit |
|---|---|---|
| 视频 | 一个视频文件 | 多个镜头（含子镜头切分） |
| 音频 | 一个音频文件 | 整首 1 个，或按静音切成多个片段 |
| 图片 | 一张图片 | 1 个单元（无时间轴，`start_time/end_time` 为 NULL） |

`units_fts` 由应用层在写入/更新后同步，`reindex-search` 可全量重建；FTS5 不可用时自动降级 `LIKE`。

`is_ad` 有两处来源，用途不同：`events` 是**广告检测器生成的区间**（`scan-ads`，带 status/证据，人工可驳回）；
`units.is_ad` 是**画面判定**（`screen.py` 在分析时按 OCR 文本命中广告词表，见下节）。
两者不互相覆盖，检索/导出里「排除广告」用的是事件口径。

**切片是派生数据**：音频切段只写 `start_time/end_time`，源文件从不切割；重新切段不需要重新导入。

### 旧库自动迁移

打开含 `videos/scenes` 的旧库时，会自动备份为 `<db>.bak-<时间戳>`，在单事务里把表/列改名为新模型（`videos→assets`、`scenes→units`、`scene_tags→unit_tags`、`event_clips→event_units`、`video_id→asset_id`、`start/end→start_time/end_time`），**保留全部主键**，再重建索引与 FTS。迁移失败整体回滚，按提示用 `.bak` 恢复即可。

标签维度（`docs/adr/0008`）也在打开库时幂等迁移：备份为 `<db>.tagdim-<时间戳>.bak`，按现有标注的实际用法把跨媒体同名标签拆成 `video.*` / `audio.*` 两行（原 id 留给用量最大的维度，标注不丢），再重建 `UNIQUE(dimension_key, name)` 与多帧证据约束；迁移后自检「无空维度键、维度前缀与素材类型一致」，不通过则回滚。

## 三类媒体的处理

### 视频（沿用原链路）

镜头检测（PySceneDetect，黑白片自动切 luma 模式）→ 子镜头内容切分 → 逐镜头：视觉/音频特征 + 经典 CV 标签 + 可选 Qwen2.5-VL 描述。重跑按 `(asset_id, idx)` 就地更新，时间重叠的旧单元**主键不变**。

### 音频：DSP 只测信号，语义交给 CLAP

| 层 | 工具 | 产出 |
|---|---|---|
| 信号 | FFmpeg + numpy（不依赖 librosa） | 响度/峰值、BPM、谱质心/平坦度/滚降、过零率、静音占比、淡入淡出 |
| 语义（可选） | CLAP（`transformers`，`laion/clap-htsat-unfused`） | 10 个维度的零样本标签（用途/来源/事件/乐器/风格/质感/节奏/结构/情绪/人声特征）、音文向量 |

- DSP **不根据阈值硬造语义**：频谱质心高不等于「情绪明亮」，所以 DSP 只写数值与事实性描述（`时长 / BPM / 响度 / 静音占比 / 淡入淡出`），语义标签的来源记为 `clap`。
- CLAP 的 `score` 是**余弦相似度，不是概率**；`min_score` 需按自己的素材实测。
- 标签**按维度独立排名**：维度之间不抢 `top_k` 名额，每个维度有自己的门槛，维度名写进 `tags.category`。所有候选挤在一个池子里时，`top_k` 会被最泛化的词占满（实测「2 秒玻璃提示音」被判成「汽车驶过 / 钢琴」）——所以扩词之前必须先分维度，见 `docs/adr/0005`。
- 「分差太小」的命中靠三条旁证裁决，都不新增模型：**措辞一致性**（维度内所有英文措辞指向同一标签 → `confirmed`）、**DSP 结构事实**（实测淡入/淡出/静音否决物理上不成立的 渐入/渐出/循环；只否决、不产生标签，见 `docs/adr/0006`）、**多窗口投票**（长素材切最多 4 窗、首中尾铺开，全局维度要求多数窗口都出现，一次性的「事件」只要求出现一次，见 `docs/adr/0007`）。`unit_tags.status` 因此有三态：`detected / confirmed / uncertain`，`retag --review` 按分差升序列出待人工核对的候选对。
- 音频向量 = 各窗口向量的均值再 L2 归一化；向量口径键含窗口策略（`模型@window30x4`），**换 `max_seconds` / `max_windows` 后必须跑一次 `retag --refresh-embeddings` 重算**，否则 `retag` 会直接报错（防止"没有向量→没有标签→覆盖旧标签"把库清空）。
- 音频默认整首一个单元；`audio.segmentation.enabled: true` 后按静音切段（音效合集适用）。
- 未装 `[audio]` 依赖时自动降级为纯 DSP，不报错。

#### 音频用途（Role）与素材清单

素材进编排前缺的是**用途**：一条 2 秒提示音和一段 3 分钟铺底都能命中「欢快」，但只有后者能铺满一个场景。用途分 `music/sfx/ambience/transition/speech`，落在 `units.audio_role` 等列，**由音频内容判定、不看文件名**（素材名常是 `48K_1874446514.m4a`）：

```bash
# 解析入口只有 analyze 一个: 新素材 analyze 从文件全量解析; 已入库素材重算语义用 retag
semantic-video analyze <路径/目录/库内id>   # 全量解析(DSP + 语义 + 向量 + 入库)
semantic-video retag                    # 从库内向量重算标签 + 判定用途(不解码短素材, 秒级)
semantic-video retag --dry-run          # 只看分布，不写库
semantic-video retag --review           # 只列待人工核对的候选对(不写库)
semantic-video retag --set 12=music     # 人工改判(role_source='user', 机器重跑不覆盖)
semantic-video retag --refresh-embeddings  # 换窗口口径后重算向量
semantic-video catalog                 # 全库素材清单 JSON(用途/响度/usable/loopable/tags)
semantic-video catalog --format csv    # 同样内容的人读一览
semantic-video organize                 # 出整理计划(dry-run)
semantic-video organize --apply         # 按用途移动源文件 + 同步库内路径(可 --rollback)
```

`analyze` 与 `retag` 的分工是**文件 vs 库**：analyze 会重新解码/DSP/入库（对已入库素材是原地更新，人工标签、人工用途、人工描述都不会被覆盖）；retag 只重跑「向量 → 标签/用途/描述」，换词库、调阈值、核对 `uncertain` 时用它。旧命令 `audio-role`（→ `retag`）与 `audio-tag`（→ `analyze <id>`）仍可用，会提示改名。

判定带闸门：分数低或前两名差距小的进 `review/` 目录，人工听完再 `--set` 改判。CLAP 是对比检索模型而非听音理解模型，`音效 vs 转场` 是最弱的一对，所以闸门不是可选项；升级门槛写在 `docs/adr/0003`。

`catalog` 输出的 `usable` 是去掉淡入/淡出后的可用区间，`loopable` 是启发式结论（判据随值一起输出，`loopable_rule`），两者都只由已入库的 DSP 数值推导，不再解码音频。

#### 对外契约：把 CLAP 中间产物交给下游

下游要用「故事文本找配乐」时，**不需要再装一套 CLAP**（重复下载权重、重复推理、两边升级必然漂移）。已算好的东西直接开放出来：

```bash
semantic-video audio-embed                                  # -> output/audio-embeddings.{npz,json}
semantic-video audio-encode --text "rainy night, thunder"    # 文本向量，直接打到 stdout
semantic-video audio-encode --texts-file story.txt --out t.json
```

三份产物构成契约：

| 文件 | 内容 |
|---|---|
| `catalog.json` | 每条素材的用途/时长/响度/`usable`/`loopable`/标签（人筛选） |
| `audio-embeddings.npz` | `unit_ids`(N×int64) + `vectors`(N×512 float32，已 L2 归一化)（机器匹配） |
| `audio-embeddings.json` | `model` / `model_version` / `dim` / `normalized` + `units[i]` 逐条元信息（路径/用途/标签） |

三条硬约定（写进 manifest，下游据此校验）：

1. **向量已 L2 归一化**（`normalized: true`，float32），余弦相似度 = 点积，范围 `[-1, 1]`；
2. **`model` + `model_version` 是唯一兼容键**，两者都一致才能比较；混版本时 manifest 的 `skipped` 会写明；
3. **文本塔必须是同一个 CLAP** —— 普通句向量（sentence-transformers / OpenAI embedding）不在这个空间里，混用得到的相似度没有意义。

下游消费只需要（不需要 torch）：

```python
import json, numpy as np
npz = np.load("audio-embeddings.npz")
ids, vec = npz["unit_ids"], npz["vectors"]          # (97, 512) 已归一化
q = np.array(json.load(open("text-embeddings.json"))["vectors"][0]["vector"], dtype=np.float32)
rank = np.argsort(-(vec @ q))[:10]                   # 点积即余弦
```

**语言很关键（实测）**：CLAP 的文本塔是英文语料训练的。同一个查询「雨夜雷声」用中文写成 `雨夜，主角推开门，雷声滚过`，top1 命中 `nokia-resurrection`（0.45）；写成 `rainy night, thunder and wind` 则正确命中 `mixkit-light-rain-loop`（0.49）。所以故事文本请**翻成英文再编码**（或用英文关键词），中文直接查会明显退化。这也是拒绝「让下游用通用文本 embedding 代替」的实证理由，见 `docs/adr/0004`。

### 图片：VLM 语义 + OCR 双通道

- 语义：Qwen2.5-VL 生成描述/情绪/景别/内容（与视频同一套 prompt 与字段）。
- OCR：macOS Vision 识别图中文字，存 `ocr_text`（**与描述分开**）并进全文检索，适合海报/截图/表格图。
- CV 特征：亮度/饱和度/文字密度/色调，给出 `明亮/昏暗/夜晚/黄昏`、`暖调/冷调`、`文字` 等标签。
- 读取时按 EXIF Orientation 摆正（手机竖拍不会躺倒）。

## 标签体系

| 维度 | 标签 | 来源 |
|---|---|---|
| 字幕 | `有字幕` / `无字幕` | 经典 CV（视频） |
| 景别 | `特写/近景/中景/全景/空镜` | Qwen2.5-VL（视频/图片） |
| 内容 | `人物/动物/建筑/风景/车辆/物品/文字` | Qwen2.5-VL + 图片 CV |
| 光线 | `明亮/昏暗/夜晚/黄昏` | 经典 CV |
| 色调 | `暖调` / `冷调` | 经典 CV |
| 运镜 | `固定/推/拉/摇移/手持` | 经典 CV（视频光流） |
| 动态 | `打斗/运动/静止` | 经典 CV（视频帧差） |
| 情绪 | `温馨/紧张/悲伤/欢快/压抑/神秘/浪漫/宁静/热闹/孤独/恐怖/冷峻` | Qwen2.5-VL（视频/图片）/ CLAP（音频） |
| 情绪·效价 | `负面/中性/正面` → `units.valence`（-1/0/1，连续坐标，不写标签） | Qwen2.5-VL（视频/图片，ADR 0009） |
| 情绪·唤醒 | `低/中/高` → `units.arousal`（0/1/2，同上） | Qwen2.5-VL（视频/图片，ADR 0009） |
| 人群 | `无人/单人/双人/多人/人群` | Qwen2.5-VL（视频/图片） |
| 时代 | `当代/近代/古代/未来/年代不明` | Qwen2.5-VL（视频/图片） |
| 用途 | `氛围空镜/人物素材/叙事镜头/转场素材/细节特写` | Qwen2.5-VL（与下面的「规则用途」分开：一个模型判定，一个规则建议） |
| 物件 | `无物件/交通工具/家具/食物/电子设备/武器/自然物/其他物件` | Qwen2.5-VL（具体名词经 `OBJECT_SYNONYMS` 归到类目） |
| 文字量 | `无字/少量字/满屏文字` | `screen.py`（行数 + 文字像素占比；没判过不产标签） |
| 规则用途 | `一般素材/空镜素材/配乐空镜/带字幕镜头/静音片段/标题卡/快切转场/其他建议` | `units.suggested_use`（`tag-rules`，与 VLM 用途分开） |
| 声音类型 | `有配乐/混合声/有人声/音效/环境声/静音/无音轨` | `units.audio`（`tag-rules`，只表示有没有声音） |
| 音频·用途 | `背景音乐/音效/环境音/人声/旁白` | CLAP（零样本，同时驱动 `units.audio`） |
| 音频·来源 | `雨声/风声/雷声/海浪/鸟鸣/城市噪音/机械声/火焰声/人群` | CLAP |
| 音频·事件 | `撞击/爆炸/脚步声/呼啸/滴水/摩擦/振铃/按键/翻页/掌声/关门声/提示音/汽车驶过` | CLAP |
| 音频·乐器 | `钢琴/吉他/弦乐/铜管/鼓点/贝斯/合成器/合唱` | CLAP |
| 音频·风格 | `影视配乐/电子乐/古典/爵士/摇滚/氛围` | CLAP |
| 音频·质感 | `金属感/空灵/厚重/尖锐/失真/颗粒感` | CLAP |
| 音频·节奏 | `快节奏/慢速/规律脉冲/稀疏/强烈` | CLAP（BPM 只作为数值特征与描述，不单独造标签） |
| 音频·结构 | `循环/渐入/渐出/爆发/衰减` | CLAP |
| 音频·人声特征 | `对话/歌唱/耳语/喊叫/笑声` | CLAP |
| 事件 | `广告/博彩广告` | `scan-ads` 派生 |

每个标签都记录来源与模型版本（`source/score/confidence/model_name/model_version`），人工标签（`source='user'`）不会被机器重跑覆盖。
`tags` 表预置常用标签，未知标签自动注册到 `{素材类型}.other` 维度（拿到明确类别后会搬回正确维度）；
标签一律按 `(dimension_key, name)` 定位，禁止按名称全局查找（`docs/adr/0008`）。

## 安装

需要 Python ≥ 3.9 与系统 `ffmpeg`（音频分析/切片/4K 检测硬解；缺失时检测回退 OpenCV，音频相关能力跳过）。

```bash
cd semantic-video
python -m venv .venv && source .venv/bin/activate
pip install -e .              # 核心依赖(numpy/opencv/scenedetect/PyYAML)
pip install -e ".[dev]"       # 测试
pip install -e ".[caption]"   # 视频/图片语义(mlx-vlm + Qwen2.5-VL ~2GB, 需 torch/torchvision, Apple Silicon)
pip install -e ".[audio]"     # CLAP 音频标签/向量检索(torch + transformers, 可选)
```

## 快速开始

```bash
# 入库: 自动按扩展名分派(视频/音频/图片), 可传文件或目录
semantic-video analyze /path/to/media/
semantic-video /path/to/photo.jpg
semantic-video analyze bgm.mp3 --no-caption        # 音频本来就不需要 VLM
# 断点续跑: 每 50 个单元落一次库并写 output/.analyze_state/<片名>-<配置指纹>.jsonl,
# 中断后加 --resume 会复用已算完的单元; 成功跑完自动删除, 换配置/模型指纹变化即失效。
semantic-video analyze /path/to/film.mp4 --resume

# 查询
semantic-video list                      # 资产列表(类型/单元数/时长/规格)
semantic-video list --kind audio
semantic-video units 1                   # 某资产的单元(时间/分类/标签)
semantic-video units bgm.mp3 --tag 背景音乐
semantic-video tags                      # 标签字典(含使用次数)

# 检索(词汇检索: 重叠双字 + FTS5 + 同义词 + 单字 LIKE 兜底)
semantic-video search 孤独 夜晚
semantic-video search 森林 --kind video
semantic-video search --kind image --tag 文字
semantic-video search 夜上海                    # OCR 文本也参与检索
semantic-video search --audio-text "悬疑 低频"   # CLAP 音文向量检索(需 [audio] + 已存向量)
semantic-video search 城市 --format json --out 城市.json

# 增量补语义(可中断续跑; 图片直接读文件, 视频按时间取帧)
semantic-video caption --limit 100
# 重跑已有机器描述(换 prompt/词表后重建): 整体替换 vlm 标签, 人工描述不动
semantic-video caption --redo --sample 100 --dump output/caption_probe.jsonl
# 只重跑候选池里的单元(增量实验, 不必全库)
semantic-video caption --redo --ids-file candidates.txt --dump output/caption_pool.jsonl
# 三帧多数投票(20%/50%/80%; 证据写 unit_tags.support_count/frame_count, 单帧不写)
# 默认 vote_scope=mood: 只有情绪投票, 其余维度取最完整那一帧; multi_frame_min_duration
# 让多帧只花在长单元上。换生产 prompt 用 config.yaml 的 caption.prompt_variant。
semantic-video caption --redo --frames 3 --limit 100
# 实验阶段只读库: 不跑迁移、不写标注, 结果只经 --dump 拿到
semantic-video caption --redo --sample 30 --no-write --dump output/caption_probe.jsonl

# 提示词 A/B(ADR 0009; 只读库, 产物在 docs/reports/caption-ab/)
semantic-video caption-ab --limit 200 --seed 0        # 两层抽样 200 单元 × 3 变体
semantic-video caption-ab --score docs/reports/caption-ab/scores.csv \
                          --key docs/reports/caption-ab/blind-key.csv
# 规则字段 -> 独立维度(先审计后映射; 不加 --commit 全程只读)
semantic-video tag-audit                 # suggested_use / units.audio 分布与空镜交集
semantic-video tag-rules --commit        # 写 video.edit_use / video.soundscape(source=rule)
semantic-video retag                      # 音频: 从库内向量重算标签/用途(不重解码)
semantic-video analyze bgm.mp3            # 音频: 从文件全量重解析(也可 analyze <库内id>)

# 画面判定(广告/字卡/文字量/字幕带): 分析时自动产出, 老库或缺判定的单元用这个命令补
semantic-video ocr-facts                  # 全库补(断点续跑; 有行框的只重判, 零 OCR)
semantic-video ocr-facts -j 6             # 并发数(不给就用 screen.backfill_jobs; 外接盘随机读是瓶颈)
                                          # 任务按 screen.backfill_chunk 条一块切, 同一部片可分给多个进程
semantic-video ocr-facts 9 --limit 20     # 只补某部片的前 20 个单元(资产 id/路径/文件名)
semantic-video ocr-facts --force          # 换采样帧数/OCR 分辨率后重新抽帧重算

# 浏览
semantic-video thumbs                     # 视频中点帧 / 图片缩放 / 音频真实波形
semantic-video gallery                    # 静态素材页 output/gallery.html

# 导出/切片
semantic-video export 1 --format json
semantic-video export 1 --tag 人物 --out 人物素材.csv
semantic-video extract 1                  # 视频/音频按单元切段, 图片复制一份
semantic-video delete /Volumes/T9/Movies --dry-run
```

`units` 的旧命令名 `scenes` 保留为别名。`units/export/extract` 的参数可以是 `id`、路径或文件名。
`search` 多词之间是 **AND**，无结果自动降级 **OR**；单字查询走 `LIKE` 兜底。

### 画面事实与判定（给下游省掉抽帧 OCR）

「这一镜是不是广告 / 是不是字卡 / 字多不多 / 底部有没有烧进画面的硬字幕」原本要在出片时
逐片段抽帧 + OCR + 各自判一遍（一条片段约 1 秒）。现在事实与判定都只在这里做一次、写进库，
下游只读结论：

| 列 | 含义 |
|---|---|
| `units.text_lines` | 采样帧里最多的 OCR 行数（演职员表这类「字多但笔画细」只有行数拦得住） |
| `units.ocr_frames` | 逐帧行框 JSON：`{"v":1,"frames":[{"t":绝对秒,"lines":[{text,x,y,w,h}]}]}`，坐标按画面宽高归一化、y 从上往下；重判用，下游不读 |
| `units.is_ad` / `ad_hits` | 是否广告 / 命中的词（`、` 分隔） |
| `units.text_card` | 演职员表 / 标题卡（行都短、都靠中线、过半帧命中；`content='title_card'` 只作弱证据且要求 `text_lines>0`，见 `screen.version=2`） |
| `units.text_level` | `none` / `sparse` / `dense`（满屏文字）；「文字量」标签也由它派生 |
| `units.has_subtitle` / `subtitle_band` | 是否有贴底字幕 / 要裁掉多少（0~0.25，按段落意图决定用不用） |
| `units.screen_version` | 判定规则版本；`NULL` = 没判过，下游跳过该切片 |

- **阈值与词表只有一份**：词表在 `ads.py`（`STRONG_WORDS` / `WEAK_WORDS` + 网址/联系方式模式），阈值在 `config.yaml` 的 `screen` 段。改完把 `screen.version` +1，旧结论自动过期。
- 采样帧数看 `ocr.video_frames`（默认 6），OCR 前缩放边 `ocr.video_max_side`（默认 1280；低于 960 会掉行并乱码）。
- 老库用 `ocr-facts` 补：有行框的单元只重判（毫秒级、不碰视频），缺行框的才抽帧 OCR；下游读到 `screen_version` 为空的切片会跳过并打印覆盖率。

## Web 后台（Astro 直连 SQLite）

`web/` 是一个独立的 Astro 应用（SSR / Node adapter），给库里 9000+ 单元做浏览与人工标注：

- **检索**：关键词（描述/OCR/标签，中文重叠双字 + 同义词，FTS 召回、单字 LIKE 兜底）、标签多选（AND）、类型、时长区间、所属资产、排除广告单元；条件全在 URL 里，可刷新可分享。分页器给出筛选**总条数与总页数**（同 WHERE 的 COUNT），页码可跳首末页，超出末页的地址会跳回最后一页。
- **浏览**：资产网格 → 资产详情（元信息 + clips 网格：缩略图、时间区间、描述、按类别着色的标签）。
- **预览**：图片看原图；视频 clip 由 ffmpeg 裁成独立 mp4（H.264/AAC，默认缩到 1280 宽）缓存后播放——播放器里只有当前片段，起播不用 seek 整片，播完即停；音频单元与视频 clip 都能试听（视频 clip 的音轨单独抽出缓存）。
- **人工标注**：抽屉里加标签（写 `source=user`）、删人工标签、改描述（写 `description_source=user`）。机器标签只读，人工内容不会被机器重跑覆盖。
- **入库与任务**：任务中心把 CLI 操作搬到界面（入库 / 补描述 / 画面回填 / 缩略图 / 导出 / 切段 / 删除），同一时间只跑一个，进度与日志实时回传，入库与删除可撤销。入库除了手填路径，还有内置文件选择器：服务端 `/api/fs` 列「子目录 + 媒体文件」，多选后把绝对路径追加进输入框（浏览器原生 `<input type="file">` 拿不到绝对路径，而 `analyze` 需要）。

数据**不经任何 Python HTTP 服务**：Astro 的服务端用 Node 内置 `node:sqlite` 直接读同一个库文件；Python 仍只负责分析、切分与缩略图生成（「生成缺失缩略图」按钮就是调一次 `semantic-video thumbs <id>`）。

```bash
cd web
npm install                 # 首次；registry 已是 npmmirror，无需代理
npm run dev                 # http://127.0.0.1:4321（HMR）

npm run build && npm start  # 生产：node dist/server/entry.mjs
npm test                    # node --test（分词/查询/写入/Range）
```

要求 Node ≥ 22.23.4（`node:sqlite` 从 22.5 起可用，推荐 24）。环境变量见 `web/.env.example`：

| 变量 | 作用 |
|---|---|
| `SEMANTIC_VIDEO_DB` | SQLite 路径；默认从当前目录向上找 `output/semantic_video.db` |
| `SEMANTIC_VIDEO_OUTPUT` | 产物目录（缩略图 / `clipcache/` 音轨缓存） |
| `SEMANTIC_VIDEO_BIN` | 「补缩略图」调用的 Python CLI，默认 `semantic-video` |
| `SEMANTIC_VIDEO_FFMPEG` | 视频 clip 裁剪/抽音轨用的 ffmpeg，默认 PATH 里的 `ffmpeg` |
| `SEMANTIC_VIDEO_CLIP_WIDTH` | 预览片段最大宽度，默认 `1280`；`0` 保持源分辨率 |
| `HOST` / `PORT` | 默认 `127.0.0.1:4321` |

边界与注意：

- 本地工具，**无鉴权**，默认只监听回环地址；要对外暴露请自己加反向代理与认证。
- Python 侧重跑（`analyze`/`retag`）与网页写库可能同时发生：网页写操作用 `BEGIN IMMEDIATE` + `busy_timeout=5000`，被锁时提示稍后重试，不会写坏库。
- 网页侧的分词/同义词/`units_fts` 同步是 `search.py` 与 `db.py` 的镜像实现，`tests/test_web_synonyms.py` 会比对词表，改词表请同时改 `web/src/lib/synonyms.ts`。
- 源文件保持原位：媒体路由只读库里记录的路径，`realpath` 校验，不做任何复制或移动。

## 配置

所有配置项见仓库里的 `config.yaml`（含注释）：

```yaml
audio:
  enabled: true
  dsp: {sample_rate: 16000, n_fft: 2048, hop: 512, silence_db: -40, fade_seconds: 1.5}
  segmentation:
    enabled: false            # 默认整首; 音效合集可开启静音切段
    min_duration: 1.0
    min_silence_duration: 0.5
    silence_threshold_db: -40
  clap:
    enabled: true             # 未装 [audio] 时自动跳过
    model: laion/clap-htsat-unfused
    device: auto              # mps 可用则 mps, 否则 cpu
    store_embeddings: true
    # 标签按维度独立排名(维度名即 tags.category); 每维度自己的 top_k / 门槛
    dimensions:
      来源: {top_k: 2, min_score: 0.24, min_margin: 0.02}
      乐器: {top_k: 2, min_score: 0.28, min_margin: 0.04}
      情绪: {top_k: 2, min_score: 0.30, min_margin: 0.06}
      # 全部维度与默认词库见 config.py 的 DEFAULT_CLAP_LABELS

image:
  ocr: true
  ocr_max_side: 1600
```

## 项目结构

```
semantic-video/
├── pyproject.toml              # 元数据 + 依赖 + 入口脚本
├── config.yaml                 # 配置示例(含注释)
├── GLOSSARY.md                 # 领域术语(asset / unit / 派生切片 / 特征 vs 语义)
├── docs/adr/                   # 架构决策记录
├── src/semantic_video/
│   ├── cli.py                  # 命令行(analyze/list/units/search/caption/...)
│   ├── models.py               # AssetInfo / MediaUnit / UnitResult / TagHit
│   ├── db.py                   # SQLite 分表 + 非破坏性更新 + FTS/向量
│   ├── migrate.py              # 旧库(videos/scenes)自动迁移
│   ├── media.py                # 类型分派 + ffprobe 元数据 + EXIF 图片读取
│   ├── pipeline.py             # 三个入口: process_video/process_audio/process_image
│   ├── audio.py                # 音频 DSP(流式解码/谱特征/BPM/静音切段/波形)
│   ├── clap.py                 # CLAP 零样本标签 + 音文向量检索(可选)
│   ├── role.py                 # 音频用途判定(CLAP 向量驱动, 不依赖文件名)
│   ├── catalog.py              # 素材清单导出(用途/usable/loopable/标签)
│   ├── embedding.py            # CLAP 中间产物导出契约(音频向量/文本向量/模型版本)
│   ├── organize.py             # 按用途整理源文件(同盘/manifest/回滚)
│   ├── caption.py              # Qwen2.5-VL 视频/图片语义(可选)
│   ├── caption_ab.py           # 提示词 A/B 实验(只读库, 产物落 docs/reports)
│   ├── textfacts.py            # 画面文字事实(行数/逐帧行框, 下游免抽帧)
│   ├── screen.py               # 画面判定(广告/字卡/文字量/字幕带, 阈值唯一来源)
│   ├── backfill.py             # 老库补事实+重判(ocr-facts 的实现)
│   ├── tagmigrate.py           # 标签维度命名空间迁移(ADR 0008, 打开库时幂等执行)
│   ├── ruletags.py             # suggested_use/audio -> 独立维度标签(tag-rules)
│   ├── ocr.py                  # macOS Vision OCR(包装 swift 源码)
│   ├── events.py / ads.py      # 广告事件
│   ├── gallery.py              # 缩略图/波形 + 静态素材页
│   └── output.py               # 切片 + CSV/JSON 导出
└── tests/
```

## 工作原理

1. `media` 按扩展名判断类型并读元数据；视频打开 OpenCV，音频/图片用 `ffprobe`，缺失时降级。
2. 视频：`detection` 镜头检测 → `subshot` 内容切分 → `features` 视觉/音频特征 → `semantic`/`tags` 分类 → 可选 `caption`（描述 + 语义维度）→ 画面事实与判定（`textfacts`：行数/逐帧行框 → `screen`：广告/字卡/文字量/字幕带）。
3. 音频：FFmpeg 流式解码 → `audio` 逐帧特征（RMS/谱特征/谱通量起音）→ 自相关估 BPM（起音太少则不猜）→ 按配置切段 → 可选 CLAP 标签与向量。
4. 图片：单帧 CV 特征 → 可选 `caption.describe_image` → 可选 OCR → 一个无时间轴单元。
5. `db.replace_units` 非破坏性更新：重叠单元保主键、人工标签/描述保留、机器标签重建、FTS 同步。
6. `thumbs/gallery` 按类型出图（视频帧 / 图片缩放 / 音频波形），素材页统一展示音频试听、图片预览、视频跳转。

## 说明与局限

- **语义与特征分离**：数值特征（亮度/BPM/响度…）可验证；语义描述只由 VLM/CLAP 产生。CLAP 分数是相似度，阈值要实测。
- **中文检索是词汇匹配**，不是语义检索；CLAP 向量检索只覆盖音频（`search --audio-text`），不做跨模态图片/视频向量检索。
- **音频用途是 CLAP 零样本判定的**，不是听音理解：`配乐 vs 音效` 通常可靠，`音效 vs 转场` 最弱。所以低分/低 margin 一律进 `review/`，以人工 `--set` 为准；要真正"听懂"需引入音频理解模型，但那与 ADR 0002 冲突，须先写 ADR 论证。
- **音频 DSP 不含好用的节拍跟踪**：没有用 librosa，BPM 基于起音包络自相关；纯环境声/持续音不输出 BPM。自相关在半速/倍速处天然等强，用 `audio.dsp.tempo_prior_bpm`（默认 120）的对数正态先验做倍频取舍，先验只挑峰、不改测量周期。
- **CLAP 需要额外依赖**（`[audio]`，约 1~2GB 权重），未安装时音频只有 DSP 特征与时长/响度描述。
- 视频语义依赖 Qwen2.5-VL（mlx-vlm），很暗/高颗粒帧可能误判；OCR 依赖 macOS `swiftc`，缺失时图片只有语义描述。
- 缩略图/波形为一次性成本，之后只补缺；4K 视频中点抽帧约 0.7s/单元。
- 切片默认 `-c copy` 流拷贝，切点对齐关键帧，可能微小偏移；音频切段的边界同理。
- 迁移后旧库结构与新库并存会被拒绝启动（提示用 `.bak` 恢复），避免半迁移状态下丢数据。

## 测试

```bash
pip install -e ".[dev]"
python -m pytest
```

测试默认离线运行：音频测试用合成 WAV（谱特征/BPM 接受与拒绝/静音切段/波形）；CLAP/模型相关能力在依赖缺失时自动跳过。

音频相关用例集中在 `tests/test_audio_dsp.py`（特征与 BPM）与 `tests/test_audio_segment.py`（切段：段数、`max_units` 合并、源文件字节不变）。
