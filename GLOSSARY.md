# semantic-vault

本地媒体语义化工具：登记原始媒体文件，把它们切成参与检索的语义单元，并给单元打上可溯源的标签。

## Language

**Asset**:
一个原始媒体文件（视频 / 音频 / 图片），按路径唯一登记，永不移动或复制。
_Avoid_: 视频、文件、素材（当指文件时）

**Media Unit**:
参与语义分析与检索的最小对象，属于某个 Asset：视频镜头、音频整首或静音切段、图片本体。
_Avoid_: Scene、Clip、切片（当指存储对象时）

**Derived Slice**:
Media Unit 在源文件上的时间范围，只存起止时间，不落盘、不物理切割源文件。
_Avoid_: 切片文件、片段（当指存储对象时）

**Tag**:
统一标签词典中的一个词（`有字幕`、`夜晚`、`紧张`、`背景音乐`），可被多个 Media Unit 共享。

**Tag Provenance**:
标签的来源与模型信息（`user` / `vlm` / `clap` / `dsp` / `ocr` / `auto`），以及该模型给出的原始分数。
_Avoid_: 置信度（`confidence` 只表示 0~1 的判定程度，与模型分数不是一回事）

**Tag Dimension**:
标签的度量维度（音频：`用途/来源/事件/乐器/风格/质感/节奏/结构/情绪/人声特征`）。同维度内的标签**互相竞争**（各维度独立排名、独立门槛），跨维度可自由组合；落库时就是 `tags.category`。
_Avoid_: 标签类目、分组（当指跨维度的模糊聚合时）

**Tag Status**:
机器标签的可靠度三态。`detected` = 维度内分差够大，直接采信；`confirmed` = 分差虽小，但有旁证（维度内所有措辞指向同一标签，或已被 DSP 实测事实裁决）——采信但留痕；`uncertain` = 分差小且无旁证，交人工核对。检索时 `detected` 与 `confirmed` 同等可用。
_Avoid_: 置信度（`confirmed` 是旁证结果，不是概率）

**Technical Features**:
可从信号直接测量、可验证的数值（时长、亮度、响度、BPM、谱质心、静音占比）。
_Avoid_: 语义、风格

**Semantic Description**:
对 Media Unit 内容的自然语言描述，由模型（VLM / CLAP）或人工产生。
_Avoid_: 特征、参数

**Asset Kind**:
Asset 的媒体类型：`video` / `audio` / `image`。Media Unit 的类型继承自所属 Asset。

**Audio Role**:
音频素材在编排中的用途：`music`（配乐）/ `sfx`（音效）/ `ambience`（环境音）/ `transition`（转场）/ `speech`（人声）。
由音频内容判定，**不看文件名**；与 Tag 是两件事——Tag 描述"听起来像什么"，Role 描述"能拿来干什么"。
_Avoid_: 类型、分类（当指 Tag 时）、content

**Needs Review**:
Role 判定的不可靠状态：分数低于 `min_score` 或前两名差距小于 `min_margin`。这类素材进 `review/` 目录，由人工听完改判。
_Avoid_: 低置信度（CLAP 的分数是余弦相似度，不是概率）

**Usable Range**:
音频素材去掉开头淡入爬升与结尾淡出后的可用区间，用秒表示。编排系统据此决定从哪里开始截取。
_Avoid_: 有效时长、剪辑区间

**Loopable**:
音频是否适合无缝循环铺底（够长 + 静音占比低 + 两端无长淡变）。是启发式结论，判据随值一起输出。
_Avoid_: 可循环素材、背景音乐（循环是技术属性，不是用途）

**Catalog**:
导出的素材清单，一行一条音频，含用途、响度、峰值、可用区间、可循环、标签，带 `schema` 版本号，供下游编排/混音系统消费。

**Organize Manifest**:
按用途整理源文件时写下的移动记录（旧路径 → 新路径 → 状态），用于崩溃后 `--rollback` 还原；它不是备份。

**Audio Embedding**:
音频在 CLAP 联合语义空间里的连续向量（512 维 float32，已 L2 归一化）。
与 Tag 的区别：Tag 是离散化的有损投影，Embedding 支持任意文本查询算余弦。余弦 = 点积，取值 `[-1, 1]`。
_Avoid_: 音频指纹、特征向量（DSP 的谱特征不是语义向量）

**Text Embedding**（本项目语境）:
由**同一个 CLAP 文本塔**编码的文本向量（如故事段落），与 Audio Embedding 处于同一空间，可直接点积。
普通句向量（sentence-transformers / OpenAI embedding）不在这个空间，混用无意义；中文查询质量明显劣于英文。
_Avoid_: 文本向量（不加限定，容易与通用句向量混淆）

**Embedding Contract**:
导出的向量契约：`.npz`（`unit_ids` + `vectors`）+ 同名 `.json`（`model`、`model_version`、`dim`、`normalized`、逐条元信息）。
`model` + `model_version` 都一致才可比较；两者是唯一兼容键。
_Avoid_: 模型文件、权重
