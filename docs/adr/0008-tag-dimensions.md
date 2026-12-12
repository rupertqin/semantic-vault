# ADR 0008：标签维度命名空间、媒体作用域与多帧证据

- 状态：Accepted
- 日期：2026-12-05
- 影响：`tags` / `unit_tags` 表结构、`db.py` 标签写入路径、Web 标签统计与筛选

## 背景

`tags` 原来只有 `name UNIQUE` + 单个 `category`。视频「用途」与音频「用途」两套完全不同的词表
因此必须共用一行标签记录，靠「后写覆盖类别」勉强共存；同名标签（温馨/人群/事件/节奏）只能二选一。
同时 `unit_tags` 没有任何多帧证据字段，模型在多帧上的一致程度无法记录。

## 决策

### 1. 维度命名空间

`tags` 增加 `dimension_key TEXT NOT NULL`，格式 `{media_scope}.{dimension}`：

| dimension_key | category（显示名） | 说明 |
|---|---|---|
| `video.emotion` | 情绪 | Qwen2.5-VL 情绪 |
| `video.visual_use` | 用途 | Qwen2.5-VL 用途（氛围空镜/叙事镜头…） |
| `video.content` / `video.shot_scale` / `video.lighting` / `video.color_tone` | 内容/景别/光线/色调 | 视觉语义与 CV |
| `video.camera_move` / `video.motion` / `video.subtitle` / `video.text_density` / `video.transition` | 运镜/动态/字幕/文字量/镜头 | 只对视频成立 |
| `video.event` | 事件 | 广告检测派生 |
| `image.*` | 同上（不含 camera_move / motion / transition / event） | 图片复用语汇，但独立维度 |
| `audio.role` | 用途 | CLAP 音频用途（背景音乐/音效…） |
| `audio.instrument` / `audio.style` / `audio.texture` / `audio.rhythm` / `audio.structure` / `audio.emotion` / `audio.source` / `audio.event` / `audio.voice` | 乐器/风格/质感/节奏/结构/情绪/来源/事件/人声特征 | CLAP 与 DSP |

`media_scope` 不单独存字段，由 `dimension_key` 前缀推导（`dimension_key.split(".", 1)[0]`），
避免两个字段不一致。

`category` 保留为**中文显示名**，仅供旧接口兼容与展示；新代码不得用 `category` 做分类依据。
显示名统一由 `config.DIMENSION_LABELS`（Python）与 Web 端同名映射提供，不各写一份。

### 2. 唯一约束

`UNIQUE(name)` → `UNIQUE(dimension_key, name)`。

- 允许不同维度存在同名标签（`video.emotion:温馨` 与 `audio.emotion:温馨`）。
- 同一维度内名称仍唯一。
- 标签定位一律用 `(dimension_key, name)`；禁止 `WHERE name = ?` 的全局查找。
  维度由「素材类型 + 中文类别」推导（`config.dimension_key(category, kind)`），
  调用方没给类别时按预置词表反查，仍未知才落 `{kind}.other`。

### 3. unit_tags 数据语义

保持 `PRIMARY KEY (unit_id, tag_id)`。

- `unit_tags` 表示一个单元对某个规范化标签的**最终事实**。
- `source` 是该事实的主来源，不代表全部模型证据。
- 同一单元同一标签只允许一条记录。
- 人工确认/人工否定（`source='user'`）优先，机器重跑不得覆盖。
- 未来若需要多模型共识或多来源历史，新增独立 `unit_tag_evidence` 表，不改现有主键。

### 4. 多帧证据

`unit_tags` 增加 `support_count` / `frame_count`：

- `support_count`：成功分析的帧中支持该标签的帧数。
- `frame_count`：**实际成功分析**的帧总数（不是配置的 `max_frames`）。
- 约束：`0 <= support_count <= frame_count`；不满足时写入应报错。
- 单帧或非视觉标签为 NULL。

状态语义：`detected`（模型检测）/ `uncertain`（证据不足）/ `confirmed`（人工确认）/
`rejected`（人工否定）。**3/3 一致仍是 `detected`**，不自动升级为 `confirmed`；
VLM 的 `confidence` 保持 NULL，不制造伪概率。

### 5. 迁移

`src/semantic_vault/tagmigrate.py` 在 `Database.__init__` 链路里幂等执行：

1. 用 sqlite backup API 落一份 `<db>.tagdim-<ts>.bak`。
2. 按现有 `unit_tags` 的实际用法（unit → asset.kind）推断每个标签应属于哪些维度；
   跨媒体的标签**拆分**：原 id 留给用量最大的维度，其余维度新建行并重指 `unit_tags`。
   没被任何单元用过的预置标签用预置词表定位，不得漏进 `.other`。
3. 重建 `tags`（保留原 id）与 `unit_tags`（带 CHECK），保留 source/status/模型版本。
4. 自检：不允许空 `dimension_key`；不允许 `dimension_key` 前缀与素材类型不符。
5. 未映射类别（如 CLAP 自动建出的 `其他`）列进审计日志，不静默归类。

## 不在本次范围

- 不增加 `unit_tag_evidence` 表。
- 不引入标签树 / `parent_id` / `canonical_name`（同义词仍走 `synonyms.ts` / `search.py` 的组表）。
- 不改变 `unit_tags` 主键。
- 不要求全量重跑 Caption 才能完成迁移（迁移只动结构，不动标注内容）。
