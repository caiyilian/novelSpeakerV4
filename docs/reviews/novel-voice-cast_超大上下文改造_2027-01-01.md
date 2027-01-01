# novel-voice-cast 超大上下文改造方案（2027-01-01）

> 审计对象：`E:/projects/novel-voice-cast`（三环流水线第三环，TTS 有声书，12 阶段）
> 审计方式：只读。代码、数据产物、LLM 遥测日志三者交叉核对。
> 本文件不改动被审计项目任何文件。
>
> **重要前提修正**：任务书称"模型是 Ollama `qwen3:32b`，`ollama_client.py:37` 写死 40K"。
> 核实结论：**这一点已经过时**。`ollama_client.py` 仍在仓库里，但 12 阶段中所有 LLM
> 阶段（gender / performance / bgm-segment / bgm-label / illustration-plan /
> visual-prompt-audit）实际都走 `llm_client.py` → 本地 SenseNova 代理 →
> `deepseek-v4-flash`，`DEFAULT_CONTEXT_WINDOW_TOKENS = 1024*1024`
> （`backend/app/core/llm_client.py:62-66`）。
> 大窗口早已具备：**`logs/performance_llm_calls.jsonl` 里 51789 条调用，最大
> `context_tokens` 只有 46458，中位数 18070 —— 没有任何一次调用用掉窗口的 5%**。
> 所以真正的病灶不是"窗口不够"，而是**代码结构仍在用 40K 时代的分块/滑动窗口/逐句
> 三审，把 1M 窗口当 40K 用**。本报告的全部结论都建立在这一点上。

---

## 0. 结论摘要（先看这段）

1. **12 个阶段里有 5 个本质是"整卷级"任务**：`gender`、`performance`（profile + direction 两段）、`bgm-segment`、`bgm-label`、`illustration-plan`。现在它们全部是局部的：逐角色、逐句、按 6 块、逐段、按 26 块。
2. **performance 阶段卡住的真正原因不是 prompt**，是**结构**：每句 3 次物理调用 × 平均 80+ 轮重试（`performance_llm_calls.jsonl`：48743 ok + 3046 error，prompt **8.79 亿 token**，`finish_reason=length` 高达 **22.6%**）。在 1M 窗口下，这个数字应该压缩到**一个数量级以下**。
3. **profile 阶段"覆盖 7 个字段"的困境有解**：一次生成 7 个字段 + 12 条引文 + 覆盖枚举是**单体过载**。拆成 7 次单字段采样 + 代码侧 `supported_by` 见 **§3**——不靠模型自述、不靠提高轮数、不靠加提示词。
4. **成本可以同时降两个数量级**（§5）：performance 从 **34K 次调用 / 8.24 亿 token** 降到 **~320 次调用 / ~0.9 亿 token**；gender 从 118 次降到 1-3 次；BGM 从 339+479 次降到 ~20 次。
5. **RPM 约束和 token 约束在这里是同一件事**：现在的成本结构是"高频、小 token、多轮重试"；sensenova 需要的是"低频、大 token、一次成型"。§3 的设计天然落在后者。

---

## 1. 12 阶段"上下文依赖度"评级

评级定义：
- **局部**：结果的正确性只取决于目标附近几十行。
- **章节级**：取决于一个场景 / 一章，跨章拼接处需要少量胶水。
- **整卷级**：结果的正确性依赖跨全卷的信息（角色一致、情绪弧线、风格连贯）。

| # | 阶段 | 实现文件（关键位置） | 当前策略 | 依赖度 | 理由 / 证据 |
|---|---|---|---|---|---|
| 1 | `parse` | `backend/app/core/parser.py` | 纯规则 | 局部 | 不调 LLM。确定性解析，无一致性问题。 |
| 2 | `gender` | `gender_identifier.py:188-334` | **逐角色** 2-7 次调用，`evidence_packet()` 采样 12 处 ±5 行 | **整卷级** | 性别是角色属性，不是台词属性。逐角色调用导致同一角色在不同采样窗口得出不同结论（§2.1 有实证）。 |
| 3a | `performance / profile` | `performance_director.py:1598-1740` | 逐角色 × 三审（primary / independent / adjudicator），每次最多 8-20 轮 | **整卷级** | 角色卡本身就是"整卷摘要"。当前 `_profile_packet()` 只给 18 段 ±2 行样本（`novel_index.py:139-153`），上下文≈整卷的 1%。 |
| 3b | `performance / direction` | `performance_director.py:394-418`、`_performance_packet` | 逐句 × 三审，`context_radius=100`（±100 行） | **整卷级（连续性）** | 表演风格是整卷属性，但 `continuity_state` 只喂"最近 4 条全局 + 5 条同角色"（`_recent_continuity`，`performance_director.py:1375-1387`），2800 句里第 2000 句看不到第 1 句定下的基调。 |
| 4 | `tts` | `backend/cosyvoice_worker.py` | 逐句合成 | 局部 | 输入只有 `(instruct, text, 参考音频)`，正确性不依赖上下文。 |
| 5 | `splice` | `splicer.py` | 纯音频拼接 | 局部 | — |
| 6 | `bgm-segment` | `bgm_segmenter.py:531-898`，`segment_novel_chunked(num_chunks=6)` | **按 6 块切**，块间 overlap 60 行 + `_review_boundary` 逐边界审 | **整卷级** | 场景切分是"音乐功能变化"的切分，需要看到整条情绪弧线才能决定在哪里换。按块切则每块独立找"本块内的变化点"。 |
| 7 | `bgm-label` | `bgm_segmenter.py:1176-1385`，`label_bgm_types` | **逐段** 2-3 次调用，只给 `previous/current/next` 三个邻居 | **整卷级** | `energy / tempo_bpm / narrative_arc` 是弧线变量。逐段独立打分会丢失"这一段在整卷里位于上升段还是回落段"。 |
| 8 | `bgm-generate` | `bgm_generator.py` / `scripts/sa3_bgm_engine.py` | Stable Audio 3 逐段生成 | 局部 | 输入是阶段 7 的 prompt，本身不看小说。 |
| 9 | `bgm-mix` | `bgm_mixer.py` | 按时间轴混音 | 局部 | — |
| 10 | `illustration-plan` | `illustration_planner.py:267-294`，`CHUNK_SIZE=120`，`VISUAL_MEMORY_CHUNK_SIZE=240` | **按 26 块**规划 + 13 块视觉记忆扫描 | **章节级偏整卷** | 单张插图是局部的；但角色视觉一致性、镜头风格连贯、节奏分布是整卷的。当前只有 `story_summary`（前 5 个标题拼接）与 `_merge_visual_memory` 做胶水。 |
| 11 | `illustrations` | 外部 PuLID/FLUX 管线 | 逐图生成 | 局部 | 但 `visual_prompt_auditor.py:255-288` 的三审只看 `target ± 60 行`，这是**风格漂移的放大器**（§2.4）。 |
| 12 | `video` | MiniMax H3 | 逐段生成 | 局部 | — |

**评级结论**：阶段 2、3a、3b、6、7 为整卷级；阶段 10、11 为章节级偏整卷；其余 6 个阶段不需要大上下文。

---

## 2. 已发现的全局不一致证据

### 2.1 gender：同一角色，性别结论在两次采样间翻转（**实证**）

`backend/data/gender_results.json` 中 22 个角色，`agent_calls` 从 2 到 14 不等，25 条记录里：

| 角色 | 最终 | primary | review | 说明 |
|---|---|---|---|---|
| 米隆商行的人 | **unknown** | **male (0.85)** | unknown | primary 依据不足、review 判 unknown，触发 adjudication，最终 unknown，共 14 次调用 |
| 马夫 / 店老板 / 商行手下 | **unknown (0.075)** | — | — | primary 直接 "No valid submission"（`_primary_analysis` 8 步用尽仍无合法提交，`gender_identifier.py:229-234`），confidence 0.0，最终只有 review 的结果 |
| 村民 | male (0.675) | male | male | 但角色卡 `docs/角色卡.md:15` 写 `村民 male 0.30` |
| 暗号 / 信件 | unknown (0.95) | unknown | unknown | **不是人**（是暗号和信件），但它们在 `labels.txt` 里被当作"角色"生成了性别 |

**证据强度**：`米隆商行的人` 是同一个角色、同一份小说、同一次运行里，两个 agent 得出 **male vs unknown**；`马夫/店老板` 的 primary agent 连续 8 轮无法产出合法 `submit_gender`。这是"逐角色 × 8 轮"成本结构下的典型失败：**不是模型不会判，是每次只给它 12 个 ±5 行的采样窗口，它常常找不到足够的证据**。

**关键对照**：`docs/角色卡.md` 是人工/早期结果，与 `gender_results.json` 有 4 处不一致（米隆商行的人 male→unknown，马夫 male→unknown，店老板 male→unknown，店员 female→male）。角色卡的"知识"当前根本没有进 gender 的 prompt。

### 2.2 gender 的调用成本与产出极不成比例（**实证**）

`logs/gender_llm_calls.jsonl`（118 次调用，全部 `gender` 模块）：

| 角色类型 | 调用数 | mean_prompt | mean_completion |
|---|---|---|---|
| `gender_primary` | 86 | 6,557 | 759 |
| `gender_independent_verifier` | 29 | 3,412 | 1,394 |
| `gender_final_adjudicator_resolving_disagreement` | 3 | 5,860 | 1,800 |

总计 **68 万 prompt + 11 万 completion = 79 万 token**，换来 22 个角色的 `male/female/unknown` 判定，且其中 8 个是 unknown、3 个是 primary 崩溃降级。**在 1M 窗口下这件事应该是一次调用**（§4）。

### 2.3 performance：成本结构与 sensenova 约束正面冲突（**实证**）

`logs/performance_llm_calls.jsonl` 全量 51789 条：

| 指标 | 数值 |
|---|---|
| 调用总数 | 51,789（`ok` 48,743 / `error` 3,046，**错误率 5.9%**） |
| prompt token 合计 | **878,852,336**（≈8.79 亿） |
| completion token 合计 | **225,520,017**（≈2.26 亿） |
| `finish_reason=length` | **11,709 次（22.6%）** | 
| 单次最大 `context_tokens` | 46,458（**窗口利用率 4.4%**） |
| 单次中位 `context_tokens` | 18,070（窗口利用率 1.7%） |
| 任务书给定基准 | 24 句 = **13.3 分钟** |

按角色拆分：

| agent_role | 调用 | 失败 | prompt | completion | mean_prompt |
|---|---|---|---|---|---|
| `performance_line_primary_director` | 18,894 | **2,017** | 295,666,547 | 71,872,697 | 15,649 |
| `performance_line_independent_director` | 18,169 | 497 | 314,243,317 | 78,997,281 | 17,296 |
| `performance_line_final_voxcpm_adjudicator` | 14,115 | 530 | 269,651,435 | 72,132,057 | 19,104 |
| `performance_profile_independent_reviewer` | 259 | 1 | 2,167,460 | 702,852 | 8,369 |
| `performance_profile_primary` | 246 | 0 | 1,836,669 | 647,910 | 7,466 |
| `performance_profile_final_adjudicator` | 106 | 1 | 846,314 | 447,542 | 7,984 |

**三个直接结论**：
1. **direction（逐句）占了 99.9% 的成本**：51,178 / 51,789 次调用。
2. **`finish_reason=length` 22.6%** 说明 `max_tokens=8192` 不够：模型在 17-19K 的 prompt 上尝试覆盖 17 个字段 + 10 条引文的完整枚举，输出被截断 → 校验失败 → 重试 → 再次截断。**这是 §3 方案的核心动机。**
3. `performance_directions.json` 的 `llm_usage` 记录 **34,146 次调用 / 8.24 亿 token** 覆盖 2,741 句，平均 **12.46 次调用/句、300,792 token/句**。`agent_calls` 字段累计 282,819（含重试），**中位数 95、p90 157、max 317**。这意味着"一句台词"的最坏情况花了 **317 次 LLM 调用**。

### 2.4 BGM：按块切分造成的"局部最优"（**机制推断 + 少量实证**）

`bgm_segments.json` 210 段，跨 3065 行，实测：

| 指标 | 数值 | 解读 |
|---|---|---|
| 每块段数 | 32 / 32 / 35 / 36 / 32 / 37 | **高度均匀**，说明每块内部在用 `target_min/max`（`bgm_segmenter.py:545-546`）凑数量，而不是从整卷弧线出发 |
| 段长 min / median / max | 3 / 14 / 36 行 | 3 行 ≈ 22 秒（按 22320s/3065 行 ≈ 7.28 s/行），<30 秒的段 2 个 |
| `bgm_type` 连续 run | 138 段连续、均值 1.52、**最长 run 17** | 最长 17 段同 type，≈30 分钟同一情绪 |
| `transition` 分布 | gentle 175 / abrupt 21 / **seamless 仅 14** | 逐段独立判 `transition`，`seamless` 几乎不用 |
| `bgm_energy` 分布 | 1:10 / 2:139 / 3:46 / 4:11 / 5:4 | **66% 挤在 energy=2** |
| `bgm_tempo_bpm` 范围 | 50-152，均值 78.8 | 相邻段 bpm 差均值 **20.0**、最大 **96** |
| 相邻段 energy 差 | 均值 0.641，最大 **4** | 存在 energy 1→5 的直接跳变 |

**具体实例**（`bgm_segments.json` 第 1-4 段）：

| 段 | 行范围 | 标题 | type | texture | energy | bpm |
|---|---|---|---|---|---|---|
| 1 | 1-18 | 序章：麦浪如狼 | daily | village_calm | 2 | 60 |
| 2 | 19-38 | 远望修道院 | daily | travel_road | 2 | 80 |
| 3 | 39-50 | 骑士的盘问 | **battle** | **standoff** | 2 | 70 |
| 4 | 51-62 | 蜂蜜糖的交涉 | daily | travel_road | 2 | 84 |

第 3 段是一次"礼节性对峙"，被标成 `battle/standoff`，但同一段 `description` 写的是"音乐带礼节性对峙的张力，沉稳而有压迫感"，`energy=2`。**type 与 energy 自相矛盾**——这正是逐段独立分类（`label_bgm_types` 只喂 `previous/current/next` 三个邻居）的典型症状：它在局部找不到"整卷的紧张度基线"，只能凭关键词 `骑士/银甲/对峙` 归到 battle。

**必须说明的边界**：`bgm-segment` 阶段**没有**在 5 个 chunk 边界上产生可见的裂缝——`_review_boundary`（`bgm_segmenter.py:729-758`）逐边界审过，产物里 5 个边界处的段都是跨边界连续段（505-524 / 1022-1027 / 1532-1551 / 2029-2053 / 2542-2568），`validate_segments` 也显示无 gap/overlap（1..3065）。**但这只证明"边界被缝住了"，不证明"整卷弧线正确"**。证据是"每块段数 32/32/35/36/32/37 高度均匀"——真正的整卷切分不会这么均匀。

### 2.5 illustration-plan：分块导致风格与记忆不一致（**机制推断 + 官方文档自认**）

- `illustration_planner.py:28-29`：`CHUNK_SIZE=120`、`CHUNK_OVERLAP=8` → 3065 行切成 **26 块**；`VISUAL_MEMORY_CHUNK_SIZE=240` → **13 块**视觉记忆扫描。
- 上下文的胶水只有：`story_summary`（`illustration_planner.py:398-399`，**前 5 个标题拼 `->`**）+ `ctx`（前 3 条 proposal 的标题/描述前 100 字，`:368`）+ `_format_visual_memory_for_chunk` 的 **5000 字符上限**（`:44`、`:1123-1126`）。
- `docs/插图规划第一次运行分析.md:131-137` 作者已自认："**个别 visual prompt 依赖视觉记忆而非角色卡（角色卡需后续补外观字段）**"，下一步建议第一条就是"抽 30-50 张做人工视觉一致性检查"。
- `docs/角色卡.md:23-40` 自认：角色卡**只有 对话数/性别/置信度**，缺外观、服装、身份、视觉锚点、参考图；TODO 未完成。
- `visual_prompt_auditor.py:255-288` 的 `_numbered_source_window(radius=60)`：**审计器自己也只看 ±60 行**。它审的是"这段 prompt 有没有幻觉实体"，不是"这张图和前面 700 张风格一致吗"。

**结论**：这条链上"跨场景视觉一致性"**没有任何一个环节拥有整卷视野**。这是**机制上必然**，未做实测量化（产物 `illustrations_*/` 与 `illustration_plan.json` 当前未保留，README:172 自认）。

### 2.6 emotion_labeler：`index.context(dialogue_line)` 的局部窗口（**代码实证**）

`emotion_labeler.py:236` 与 `:325`，两次调用都用 `index.context(dialogue_line)`，默认 `radius=100`
（`novel_index.py:77-83`）→ ±100 行。另外 `RECENT_MEMORY_SIZE = 5`（`:29`），"最近 5 条情绪"作为记忆。

好消息：**`emotion` 阶段已经从 12 阶段主线移除**（README:48-49，职责并入 `bgm-label`）。所以这段代码当前不在主线上，但它是"局部窗口思维"的最纯粹样本，且 `bgm-label` 继承了同样的设计。

### 2.7 旁白情绪色彩词：profile → 逐句 direction 的泄漏（**实证，且已修**）

`docs/TTS质量控制排查报告.md:928-1006`：
- `performance_profiles.json` 的 `emotional_range` 写了"对罗伦斯自嘲的宽容莞尔"，逐句 direction 把它当指令照搬 → **370/1686 = 21.9%** 的旁白 instruct 含 `会心/莞尔/含笑`。
- 修法：`PERFORMANCE_RULES` 加 10b + `PROFILE_RULES` 加规则 5 + `narration_neutralize.py` 修 370 条 → **21.9% → 0%**。

**这条为什么重要**：它不是"prompt 措辞"问题，是**"角色卡（整卷属性）被当作逐句指令"的结构问题**。§3 的设计必须把这两个层次在**数据模型**上分开，而不是靠规则 10b 的禁令词表去挡——词表永远追不上现实（报告 `:1040` 作者自述"规则永远追不上现实"）。

---

## 3. performance 阶段修复设计（本报告核心）

### 3.1 先定性：这是结构病，不是措辞病

`docs/performance-stage-defect-2026-10-28.md` 已经证明了三件"无效的事"：

| 尝试 | 结果 | 为什么必然无效 |
|---|---|---|
| `max_agent_rounds` 8 → 20 | 仍失败，缺的字段换一个 | **每轮都是同一次"全量提交"的重新抽样**，只是多抽几次。成功概率 p 若为 0.05，抽 20 次的成功率 1-0.95²⁰=64%，且失败样本相关 |
| `PROFILE_RULES` 加禁词表 | 身份词消失，问题转移到引文覆盖 | 禁词表把"错误空间"压缩到另一个维度，总量不变 |
| schema 字段补 description | `旁白` 过，`罗伦斯` 不过 | 描述越详细，模型的"覆盖压力"越大，越容易截断（对应 `finish_reason=length` 22.6%） |

**结构性判断**：现在的 `_profile_tool`（`performance_director.py:199-242`）要求**一次工具调用里同时产出**：

- 7 个语义字段（`narrative_role` … `profile_summary`）
- 2-8 条 `acting_constraints`
- ≥2 条 `evidence_quotes`，每条含 `line + quote + supports[]`
- 且 `supports` 的**并集必须覆盖全部 7 个字段**（`_evidence_quotes`，`:1325-1327`）

这是**一个 LLM 调用里塞了 3 个相互独立的子任务**：写档案 → 找引文 → 建立"字段↔引文"的归属关系。校验器用 `supports` 的**完全覆盖**来机械检查一个**语义判断题**（"这段引用能支撑这条结论吗"）。模型做不好的不是判断，是**枚举**。

### 3.2 换思路：把"覆盖"从模型自述改成代码可推导

核心变化只有一句：**让模型只说它知道的事，让代码算它该信什么。**

```
现在：  模型 → {字段值, 引文, supports[]} ──校验──> 并集覆盖 7 字段？（模型自述，易漏）
改后：  模型 → {字段: 值, supported_by: [引文ID]}   引文由代码编号、代码核实是原文子串
        代码 → 每个字段独立校验："有没有至少 1 条真实引文指向我"
              缺失字段只重采样那一个字段，不重做整张卡
```

这样 `supports` 的**枚举责任从模型转移到了代码**：模型只需要说"这个结论来自第 3 条引文"，不需要记住"我覆盖了 7 个里的哪几个"。

### 3.3 具体设计

#### 3.3.1 输入：整卷一次性读入（这是 1M 窗口真正的用途）

**输入包 A（一次构建，全程复用）**：

```
[卷首] 角色表（含别名、对话数）+ 项目角色卡 + 体裁说明
[正文] 全卷 3065 行，编号行，带 [speaker] 标注     ≈ 15 万 token（实测 3065 行 / 33.5 万字节）
[索引] 每个角色的台词行号清单（代码生成，不占 LLM）  ≈ 0.5 万 token
```

**关键判断**：**不要走 tool-call 探索**。`read_lines` / `search_novel` 在 40K 时代是必需的；在 1M 窗口下它们只会增加轮次（每轮一次 RPM）。整卷直接进 prompt，一次成型。

实测校准：`performance_profiles.json` 191KB / 140,919 字符，其中非 ASCII 占 **39.4%**，模型侧记为 383,570 prompt token → **≈ 2.2 token/字**。按此比例，全卷 33.5 万字节 ≈ 14.7 万 token，加标注与角色表 ≈ **16 万 token**。占 1M 窗口的 **16%**。留 84% 给 output 与多轮对话绰绰有余。

#### 3.3.2 profile：拆成"7 次单字段采样 + 代码侧合并"

**不要**一次让模型写完整张卡。改成 **一次调用只产出一个字段**，7 次调用并发（RPM 允许时）或串行：

```
for field in [narrative_role, stable_personality, baseline_delivery,
              diction_and_rhythm, emotional_range, relationship_dynamics, profile_summary]:
    call(field, 整卷输入包A, 目标角色)
      → {value: str, quotes: [{line, quote}]}     # 只要真实引文，不要 supports 枚举
        最多 3 条引文
```

**字段覆盖由代码判定，不再由模型自述**：

```python
def field_is_supported(field_value, quotes, index):
    # 1) 引文必须是原文精确子串（已有 _normalise_quote_text 逻辑，复用）
    # 2) 引文必须来自目标角色本人台词 OR 该角色出现的旁白行
    # 3) 该字段至少 1 条引文落在"该角色出现的 ±3 行"内
    return len(valid_quotes) >= 1
```

- 某个字段连续 3 次采样都拿不到合法引文 → **不阻断整个角色**，该字段降级为 `unverified`，`confidence` 减半，记录在 `profile.evidence_gaps`。**旁白（1682 句）与主角（543 句）的字段覆盖要求不同**：旁白不需要 `relationship_dynamics`。
- **这一条直接解决当前 bug**：`罗伦斯` 失败在 `['profile_summary']` 缺覆盖。在新设计下，`profile_summary` 是一次独立调用、只需 1 条引文（或 0 条——它是前 6 个字段的摘要，可由代码**从已有字段机械拼接**，根本不需要模型再写一遍，见下）。

**`profile_summary` 完全不用采样**：它是 6 个字段的压缩。让模型单独写它，等于让它再做一次"覆盖检查"。改为**代码侧抽取 + 一次署名**：

```
profile_summary = 模板(
    narrative_role 首句,
    stable_personality 的 3 个形容词,
    baseline_delivery 的核心动作,
    emotional_range 的克制度,
    relationship_dynamics 的 2 组关系
)  # 纯字符串拼接，确定性
```

若担心拼接生硬，可加一次"润色"调用（只给拼好的摘要 + 要求不超过 200 字），**不需要任何引文**——它的证据就是那 6 个字段自己的引文。**`profile_summary` 从"必失败项"变成"零风险项"**。

#### 3.3.3 多次采样取并集：用在哪里、不用在哪里

任务书提出"多次采样取并集"。这里必须区分两类字段：

| 字段类型 | 例子 | 正确做法 |
|---|---|---|
| **枚举型**（值域有限，可并集） | `acting_constraints`（2-8 条）、`avoid`（1-8 条） | **多次采样取并集 + 去重**。约束条目之间互相独立，"取并集"在语义上成立 |
| **自由文本型**（应是唯一共识） | `stable_personality`、`baseline_delivery` | **不取并集**，取"最短一致版本"：3 次采样后，若 2 次以上在**核心词**（提取名词/形容词）上重合 ≥60%，取重合部分；否则取最高 `confidence` 的一次并标记 `contested` |

**理由**：`stable_personality` 取并集会得到一个越来越长的形容词堆（"精明、谨慎、务实、爱自嘲、守信用、有梦想、怕被记恨……"），这种"什么都写上"的卡对下游 TTS 是有害的——`docs/TTS质量控制排查报告.md:1000-1005` 的教训正是这个。**并集适合列表，不适合画像。**

#### 3.3.4 三审还留不留？

**留，但改成"三审一次"而不是"三审三次全量"**。

现在 `direct_character_profile`（`:1598-1740`）是 primary → review → adjudication，**每次都是全量重做 7 个字段**。改成：

```
第 1 次：整卷 + 角色 → 草稿卡（7 个字段，一次调用，不分字段）
第 2 次：整卷 + 草稿卡 + 角色卡 → 审校（只输出"哪几个字段要改 + 改成什么"）
第 3 次：整卷 + 两次结果 → 终审（只在第 1、2 次实质冲突时触发）
```

**关键**：第 2 次是**编辑**任务（上下文里已有草稿），不是**重建**任务。这比"两个盲审 agent 各自从零写一遍再裁决"要省，而且更稳——因为编辑不需要重新做"覆盖 7 个字段"的枚举。

#### 3.3.5 direction：从"逐句三审"改成"分幕批量 + 幕内逐句"

**当前**：2741 句 × 3 agent × 平均 80 轮 = 34,146 次调用。每句的 `_performance_packet` 是
`profile + emotion + 最近 9 条 continuity + ±100 行`。

**改造**：先做一次**全卷分幕**（复用 bgm-segment 的产物，见 §4），每幕约 40-80 句：

```
第 1 次（每幕一次）：整卷分幕表 + 本幕全部台词（带行号）+ 角色卡 + 上一幕的"表演基调摘要"
   → 输出本幕的 [表演弧线骨架]：幕内 3-5 个情绪节点、每个节点的 pace/volume/intensity 中位数
   → 同时输出本幕"基调摘要"（≤80 字），作为下一幕的输入

第 2 次（每 20 句一次，批处理）：本幕弧线骨架 + 20 句台词 + 行号
   → 输出 20 条 performance_control（只要控制词，不要 evidence/emotions 全套）
```

**为什么这样能同时省成本又提质量**：
- **弧线骨架**给了"整幕视野"，解决"跨句漂移"——因为 20 句是在一个明确弧线里写出来的，不是各自独立。
- **20 句一批**而不是 1 句一次：`performance_control` 平均 78 字（`docs/TTS质量控制排查报告.md:993` 提到压缩后 50.2 字，压缩前 78 字），20 条 ≈ 1600 字 ≈ 3500 token。**一次调用产出 20 条**，RPM 降 20 倍。
- **`evidence_quotes` 全部取消**：`_PerformanceValidator`（`:1265-1330`）现在要求 `evidence_quotes` 覆盖 10 个字段 + 目标行必须被引。但在"整幕 + 20 句台词都在上下文里"的前提下，**引文没有任何信息增益**——LLM 已经直接看到了原文。把引文校验保留给"需要一个可审计的理由链"的场景（profile），direction 阶段改为**只校验 `performance_control` 的可执行性**：
  - 长度 `min/max`（已有）
  - 4 组线索命中 ≥2 组（已有，`_ACTION_CUE_GROUPS`）
  - **不与目标正文有 3+ 字连续重合**（已有，规则 7b，`docs/TTS质量控制排查报告.md` 实测泄漏率随重合度单调上升）
  - `emphasis` 必须是目标子串（已有）

  这四条全部是**字符串规则，不需要模型自述，不需要引文**。

#### 3.3.6 需要改的代码点（精确到行）

| 位置 | 现状 | 改法 |
|---|---|---|
| `performance_director.py:1342-1354` `_profile_packet` | `index.character_samples(speaker)` = 18 段 ±2 行 | 换成整卷编号文本 + 角色台词行号索引 |
| `performance_director.py:129-137` `PROFILE_SUPPORT_FIELDS` | 7 字段必须全覆盖 | 保留列表，但覆盖判据改由 `field_is_supported()` 提供，不再读 `supports` |
| `performance_director.py:152-179` `_evidence_quotes_schema` | `supports` enum + "必须覆盖全部 N 项" | 删除 `supports`，改为单字段采样的 `quotes: [{line, quote}]` |
| `performance_director.py:1325-1327` `_evidence_quotes` 的 `missing` 检查 | 硬拒收 | 降级为 `evidence_gaps` 记录，不抛异常 |
| `performance_director.py:1394-1418` `_performance_packet` | 单句 + `context_radius` | 改为"幕骨架 + 20 句批次" |
| `performance_director.py:124-127` `EVIDENCE_LINES_SCHEMA` | 必须含目标行 | direction 阶段删除 |
| `performance_director.py:2176` `context_radius: int = 100` | ±100 行 | 保留参数但不再用于主 path，标记 deprecated |
| `llm_client.py:134` `max_tokens: int = 4096` | 固定 4096 | 批量输出需要 8192-16384；`MAX_AGENT_TOKENS=8192`（`:44`）对 20 句批次不够，需 16K |

### 3.4 修复后如何验证（附回归测试）

`docs/performance-stage-defect-2026-10-28.md:86-90` 建议加回归测试，正确的粒度是：

```
tests/test_performance_profile_coverage.py
  - 固定 3 speaker × 整卷（本小说）→ 断言 7 个字段全部 supported 或显式 unverified
  - 断言 罗伦斯 的 profile_summary 由代码生成、不依赖模型
  - 断言 单次采样失败只影响该字段，不影响整卡
tests/test_performance_direction_batch.py
  - 固定 1 幕 × 20 句 → 断言 20 条 control 全部通过 4 条字符串规则
  - 断言 3+ 字重合检查拦住人工构造的泄漏样本
```

**验收口径**（比"能跑通"更硬）：`罗伦斯` 全卡 7 字段采样，**单字段采样成功率 ≥ 85%** → 整卡成功率 1-0.15⁷ ≈ 100%。这比"整卡一次成功率 p" 的指数衰减要稳得多——**这正是拆分的数学价值**。

---

## 4. BGM 情绪弧线的整卷方案

### 4.1 目标

把 `bgm-segment` 与 `bgm-label` 合并成**一次整卷读入 → 一次输出完整弧线**，而不是 6 块切分 + 210 段逐段打标。

### 4.2 设计

**Step 1 — 整卷弧线骨架（1 次调用）**

输入：整卷 + 角色表 + 幕结构（从 `novel.txt` 的「第N幕」标题，或复用 performance 的分幕）。

输出：

```json
{
  "acts": [
    {"act": 1, "start_line": 1, "end_line": 420, "arc": "建立→好奇→小危机→暂时缓解",
     "energy_start": 2, "energy_peak": 3, "energy_end": 2,
     "dominant_texture": ["village_calm", "travel_road"]}
  ],
  "global_tonality": "中世纪商贸公路，温暖克制，紧张靠窃语而非爆裂",
  "instrumentation_policy": "以拨弦+木管为主，战斗幕之上才引入铜管与太鼓"
}
```

**关键约束**：`global_tonality` 与 `instrumentation_policy` 是**整卷级**结论，一次定下，后续所有段都必须遵守。这正是当前缺失的——现在 210 段各自去猜"该用什么乐器"。

**Step 2 — 幕内切段（每幕 1 次，5-6 次调用）**

输入：幕骨架 + 本幕全文（带行号）+ 上一幕最后一个段（标题、type、energy、bpm）。

输出：本幕的分段表（`start/end/title/description/bgm_type/texture/energy/bpm`）。

**约束换成"臂预算"而不是"段数目标"**：

```
本幕能量轨迹必须从 energy_start 走到 energy_end，
中间至多一个峰值 energy_peak；
相邻段 energy diff ≤ 1，除"明确的事件断裂"（用 panel_break=true 标记，全卷 ≤ 5 处）
```

这直接消灭了当前 `energy 1→5 直接跳变`和 `66% 挤在 energy=2`。

**Step 3 — 段级 music_prompt（每段 1 次，仍可批量）**

输入：段元数据 + `global_tonality` + `instrumentation_policy` + 前一段的 `instrumentation`。

输出：`music_prompt`（英文，300-600 字）+ `instrumentation` + `avoid`。

**关键**：把"不许与上一段同编制"从**代码强制轮转**（当前 `INSTRUMENTATION_POOLS` + "跨段轮转"）改成**prompt 里显式给出前的编制 + 整卷政策**，让模型做"在保证风格一致的前提下换编制"的判断。现在的轮转是机械的，导致 210 段出现 130 种不同的乐器组首词（`solo cello` 12 次、`solo piano` 9 次……），**整卷听感其实是碎的**——因为全局 tonality 缺失，每段都在换。给一个"整卷政策"后，换编制才有意义（同族内换，不是换族）。

### 4.3 成本对比（BGM 部分）

| 阶段 | 现状调用 | 现状 token | 改造后调用 | 改造后 token |
|---|---|---|---|---|
| bgm-segment | 339 | 1,173,053 + 1,025,528 + 328,707 = **2.53M** | 1（弧线）+ 6（幕内）= **7** | 6 × 17 万 ≈ **1.02M** |
| bgm-label | 479 | 536,287 + 737,791 + 28,475 = **1.30M** | 并入 segment 的幕内调用（0 额外） + 210 段 prompt ≈ 233（当前 224） | 段 prompt 部分 ≈ **0.9M** |
| 合计 | **818** | **3.83M** | **约 240** | **约 1.9M** |

调用次数降 3.4 倍、token 降 2 倍。**但真正的收益是弧线质量**：现在 210 段看不到整卷，改造后每一段都在一个显式弧线里生成。

---

## 5. 改造成本对比表（全阶段）

### 5.1 现状实测（来自产物与遥测，非估算）

| 阶段 | 调用次数 | prompt token | completion token | 合计 token | 数据来源 |
|---|---|---|---|---|---|
| gender | 118 | 680,448 | 111,099 | **791,547** | `gender_results.json:meta.llm_usage`、`logs/gender_llm_calls.jsonl` |
| performance / profile | 611 | 4,850,443 | 1,798,304 | **6,648,747** | ① |
| performance / direction | 51,178 | 878,852,336 | 225,520,017 | **1,104,372,353** | `logs/performance_llm_calls.jsonl` 全量 |
| bgm-segment | 339 | 2,527,288 | 1,154,041 | **3,681,329** | ② |
| bgm-label | 479 | 1,302,553 | 1,221,068 | **2,523,621** | ② |
| illustration-plan | ~251 | 未逐条记录 | — | **≈1.44M**（V1 口径）/ 178K（V2） | `docs/插图规划第一次运行分析.md:12-14` |
| **LLM 阶段合计** | **≈52,976** | | | **≈11.2 亿** | |

① profile：取 `performance_profiles.json:llm_usage`（43 calls / 597,329）与 checkpoint（39 calls / 789,841）之外的稳态——**这里取 `logs` 中 profile 三类角色合计**：`246+259+106 = 611` 次，`4,850,443` prompt。
② BGM：直接取 `logs/bgm_segmentation_llm_calls.jsonl` 与 `logs/bgm_classification_llm_calls.jsonl` 全量求和。

> 注：`performance_directions.json:llm_usage` 记录 34,146 次 / 8.24 亿 token，与 logs 的 51,789 次 / 10.4 亿 有差异——因为 logs 跨了多次运行（含 10-27 的回归重跑）。**结论方向不变：direction 阶段独占 98% 以上的成本。**

### 5.2 改造后（基于 §3 / §4 设计）

**统一假设**：全卷 ≈ 16 万 token/次；sensenova prefill 6.2 秒（任务书给定）；RPM 紧张、TPM 富余。

| 阶段 | 调用次数 | token 量 | 关键拆解 |
|---|---|---|---|
| **gender** | **2**（1 主 + 1 校） | 2 × 17 万 = **0.34M** | 一次读全卷输出全部 25 角色性别 + 引证；第二次只在有争议时 |
| **performance / profile** | **3 角色 × 8 = 24**（7 字段 + 1 编辑审校）<br>+ 旁白特化 6 = **30** | 30 × 17 万 = **5.1M** | 每字段一次整卷调用；`profile_summary` 由代码拼接，0 次 |
| **performance / direction** | **6 幕 × (1 弧线 + ⌈N/20⌉ 批次)**<br>N≈2741 → ⌈2741/20⌉ ≈ 138 批<br>合计 **144** | 弧线 6 × 17 万 = 1.02M<br>批次 138 × (17 万 + 3.5K) ≈ **23.9M**<br>合计 **≈25M** | 每批 20 句；prompt 每批都重贴整卷（或改用上下文缓存只贴一次） |
| **bgm-segment + label** | **7 + 233 = 240** | **≈1.9M** | 见 §4.3 |
| **illustration-plan** | **1（风格圣经）+ 3（分幕规划）= 4** | 4 × 17 万 = **0.68M** | 26 块 → 3 大段；视觉记忆不再分块扫，改为"风格圣经"一次定 |
| **LLM 阶段合计** | **≈420** | **≈33M** | **对比现状：调用 52,976 → 420（-126×）；token 11.2 亿 → 0.33 亿（-34×）** |

**RPM 维度**（任务书关键约束）：

| | 现状 | 改造后 |
|---|---|---|
| 总调用 | 52,976 | ≈420 |
| 假设 RPM=10 | **88 分钟** | **42 秒** |
| 假设 RPM=3 | **294 分钟** | **140 秒** |

**这正是"低频大 token"**：单次 17 万 token 对 TPM 富余方完全无压力，对 RPM 紧张方每阶段只需几十次。

### 5.3 一个必须点明的成本

**direction 的 25M token 里，绝大部分是"整卷反复重贴"**。6 幕 × 138 批，每批都把 16 万 token 的整卷贴一遍 = 22M token 的重复 prefill。

两条优化路径（**建议都做，按阶段选**）：

1. **上下文缓存**（若 sensenova 支持 prompt caching）：整卷只计一次，后续批次只计新增。→ 25M 降到约 **3M**。
2. **批次按幕内相邻性组织**：把 20 句的批次改成"幕内连续 20 句"，则每批只需贴"本幕全文（约 4-8 千 token）+ 幕骨架"，不用贴整卷。**推荐这条**——因为 `performance_control` 只需要本幕上下文 + 幕骨架 + 角色卡，不需要全卷原文。

   → direction 降为：6 × 17 万（弧线）+ 138 × (8K + 3.5K) ≈ 1.02M + 1.6M = **≈2.6M**。

**修正后的总成本**：**≈420 次调用、≈10M token**（对比现状 52,976 次、11.2 亿）。调用 -126×，token **-110×**。

---

## 6. 风险与"不做的事"

### 6.1 明确不做

| 不做 | 理由 |
|---|---|
| **不取消双盲三审** | 三审的价值在 profile（长期属性，写错影响 543 句）；在 direction 上把它改成"弧线骨架 + 批量"而不是"三次全量"，是因为逐句三审的信息增益被重复 prefill 吃掉了。**三审治的是"单个判断出错"，批量治的是"判断之间不连贯"**，两者不能互换。 |
| **不把 `evidence_quotes` 从 profile 里删掉** | profile 是长寿命资产，需要可审计的理由链。只把 `supports` 枚举删掉（代码推导）。 |
| **不做"一次调用输出全卷 2741 条 direction"** | 单次输出 ≈ 2741 × 80 字 ≈ 22 万字 ≈ 48 万 token 输出。**输出长度是瓶颈**（当前 `finish_reason=length` 已 22.6%），不是输入窗口。 |
| **不改 TTS / 混音 / BGM 生成** | 这些是确定性管线，不受上下文影响。 |
| **不动 `docs/角色卡.md` 的性别列** | 角色卡与 `gender_results.json` 有 4 处冲突（§2.1），但**这是数据问题不是架构问题**；改造后 gender 应该重新生成，届时自动统一。 |
| **不做全量重跑** | 见 6.2。 |

### 6.2 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| **整卷 16 万 token 的输入会导致模型"注意力分散"** | 长上下文里中远距离信息可能被忽略（"lost in the middle"） | profile 阶段**必须**同时给"角色台词行号索引"，让模型能定位；而不是让它从 3065 行里自己找 |
| **上下文缓存未就绪时，direction 成本仍高** | 25M vs 2.6M | §5.3 的"按幕内相邻组织批次"是**不依赖缓存**的兜底方案，优先做这个 |
| **单字段采样 7 次 = 7 倍整卷 prefill** | profile 从 6.6M 变 5.1M，没省多少 | 可改为"一次调用 + 7 个独立 tool_result 槽"：一次 prefill，模型分 7 次 tool call 填 7 个字段。**这样 profile 降到 ≈2 次调用 / 0.34M**——但这需要 `strict` schema 支持多次调用同一 tool（Ollama 风格 API 支持，sensenova 需验证）。**先把这条列为"待验证"** |
| **`max_tokens` 需提高** | 20 句批次需 16K | `llm_client.py:134` 默认 4096 → 需按调用点传；`performance_director.py:44` `MAX_AGENT_TOKENS` 8192 → 16384 |
| **regression：旧 checkpoint 全部失效** | `PERFORMANCE_PROFILE_PIPELINE_VERSION` 2→3 会让 10 月 28 日的 pilot 结果作废 | 保留 `_backup_20261028_012116`；新版本另起 checkpoint 路径 |
| **BGM 段数会变化**（210 → 不定） | 已有的 840 条 BGM 音频会浪费 | BGM 生成成本在 GPU 侧，与 LLM 成本无关；建议**等 LLM 侧验收通过后再全量重生成** |
| **`parse` 阶段把"暗号/信件"当角色** | 8 个 unknown 里有 3 个不是人 | 这属于 `labels.txt` 上游问题（第二环 opencode-novel-loop），不在本环修复范围；改造后的整卷 gender 会一次性识别出来并显式标注 `is_role=false` |

### 6.3 建议的实施顺序（按 ROI）

1. **gender 整卷化**（1-2 天）：改动最小、收益最直接（118 次 → 2 次），且能立即验证"16 万 token 整卷输入在 sensenova 上可用"。
2. **profile 拆字段 + 代码推导覆盖**（3-5 天）：解决卡最久的 bug。先不动 direction。
3. **direction 分幕批量**（5-7 天）：最大成本项，最大风险项，最后做。
4. **BGM 弧线整卷化**（3-5 天）：与 direction 正交，可并行。
5. **illustration-plan 风格圣经**（2-3 天）：收益最间接（需要人工看 30-50 张图验证），放最后。

---

## 附录 A：核实清单（哪些任务书假设成立 / 不成立）

| 任务书假设 | 核实结果 | 依据 |
|---|---|---|
| 12 阶段主线 1-9 | ✅ 成立 | `README.md:21-49` |
| 模型 Ollama `qwen3:32b`，40K 写死在 `ollama_client.py:37` | ❌ **不成立**（已过时） | 所有 LLM 阶段走 `llm_client.py`，`deepseek-v4-flash`，1M 窗口，`:62-66` |
| `bgm_segmenter` 按 chunk 切分 | ✅ 成立 | `bgm_segmenter.py:679-707`、`segment_novel_chunked(num_chunks=6)`、`:545-546` |
| `docs/performance-stage-defect` 记录 performance 无法产出合法产物 | ✅ 成立，且是**双重问题**：文档描述的 profile 失败**仍然存在**（checkpoint `errors` 里 `罗伦斯` … `['profile_summary']`），但 **direction 字节级能跑通**（2741/2741 全部有结果） | `performance_profiles.checkpoint.json:errors`；`performance_directions.json:results` 2741 条 |
| "提高 `max_agent_rounds` 8→20 无效" | ✅ 成立且有新证据：`finish_reason=length` 22.6% | `logs/performance_llm_calls.jsonl` |
| `emotion_labeler.py` 的 `index.context(dialogue_line)` | ✅ 成立（`:236`、`:325`），但 **emotion 已不在 12 阶段主线** | `README.md:48-49` |
| performance 阶段 24 句耗时 13.3 分钟 | ✅ 与文档一致 | `docs/performance-stage-defect-2026-10-28.md:59` |
| sensenova 1M 上下文、11 万 token/卷、prefill 6.2s | ⚠️ 本环实测单卷 **3065 行 / 33.5 万字节 ≈ 16 万 token**（按实测 2.2 token/字），比 11 万高 45% —— **11 万可能是不含标注/角色表的纯正文** | `novels/novel.txt` 334,943 bytes；`performance_profiles.json` 非 ASCII 占比 39.4% |

## 附录 B：本报告引用的关键代码位置

```
backend/app/core/llm_client.py:62-66            # 1M 窗口定义
backend/app/core/llm_client.py:134              # max_tokens=4096
backend/app/core/performance_director.py:44     # MAX_AGENT_TOKENS=8192
backend/app/core/performance_director.py:124-179 # 引文 schema + supports 覆盖要求
backend/app/core/performance_director.py:1325-1327 # missing supports 硬拒收 ← 核心 bug
backend/app/core/performance_director.py:1375-1387 # _recent_continuity 4+5 条
backend/app/core/performance_director.py:1342-1354 # _profile_packet 18 段样本
backend/app/core/novel_index.py:77-83            # context(radius=100)
backend/app/core/novel_index.py:139-153          # character_samples 18×±2
backend/app/core/gender_identifier.py:229-234    # primary 失败降级 unknown
backend/app/core/bgm_segmenter.py:545-546        # target_min/max 按行数算
backend/app/core/bgm_segmenter.py:694-707        # _natural_chunks 6 块
backend/app/core/bgm_segmenter.py:729-758        # _review_boundary
backend/app/core/illustration_planner.py:28-30   # CHUNK_SIZE=120 / VISUAL_MEMORY=240
backend/app/core/illustration_planner.py:398-399 # story_summary = 前 5 标题
backend/app/core/visual_prompt_auditor.py:255-288 # 审计半径仅 ±60 行
```
