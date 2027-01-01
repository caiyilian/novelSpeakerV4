# P2 voice-cast：direction 分场景批量（粒度计算与实施，2027-01-01）

> 承接 `216a507`（profile 接入 run_full）。
> 本文第 1 节是 team-lead 要求可复核的**粒度计算**；第 2 节起是设计与实施。
> 提交见文末。

---

## 0. 已完成的 C 方案：profile 替换 + direction 冻结

按 team-lead 定的第三条路执行完毕：

| 动作 | 状态 |
|---|---|
| 替换 `performance_profiles.json`（3 角色，split_field） | **已替换**（28,222 bytes） |
| 旧文件备份 | `performance_profiles.json.bak-20270101`（未删） |
| direction | **未触碰**，2741 条原样保留 |
| 显式技术债标记 | `meta.direction_based_on = "profile_v1"` + `meta.known_inconsistency` |

```json
"direction_based_on": "profile_v1",
"known_inconsistency": {
  "state": "profile_v2 + direction_v1",
  "impact": "line direction does not reflect the new field_status / quote_relevance",
  "owner_action": "recompute direction after P2, then clear direction_based_on",
  "severity": "low - manifest mismatch degrades precision, does not break function"
}
```

**这个不一致是显性的、带清除条件的**，不是隐性债。实跑验证：替换后
`performance_directions.json` 仍是 2741 条（`profile_source_hash=4772f4d0...`），未重算。

---

## 1. 粒度计算（可复核）

### 1.1 先纠正一个错

我之前说"6 幕"。**那是从 `bgm_segments.json` 的 6 个 chunk 倒推的，没有依据。**
二环自己的 `work/vol1/scenes.json` 给出的是 **51 个场景**：

| 指标 | 值 |
|---|---|
| 场景数 | **51** |
| 对话/场景 中位 | 27 |
| 对话/场景 均值 | 26.5 |
| 对话/场景 最大 | **40** |
| 行/场景 均值 | 64.0 |
| 行/场景 最大 | 106 |
| 单场景 > 60 句 | **0** |

按 team-lead 要求，**幕界必须用 `scenes.json`**，让 direction 的弧线与实际对话场景对齐。
51 个场景天然没有超大场景（最大 40 句），不需要自己切。

### 1.2 单条 direction 的体积（从现有 2741 条实测）

| 输出形态 | 字段数 | mean 字符 | mean token | p99 字符 | **p99 token** |
|---|---|---|---|---|---|
| 现状（含引文） | 17 | 2583.8 | 1653.6 | 3288 | **2104.3** |
| 去掉引文 | 12 | 1472.0 | 942.1 | 1929 | **1234.6** |
| 只留进 TTS 的 | 6 | 291.8 | 186.8 | 395 | **252.8** |

换算用本项目实测系数 **0.64 token/字**。

### 1.3 关键发现：94% 的输出不进 TTS

`performance_control`（唯一进 TTS 的文本）单条 mean **83.3 字符**，p99 124。
而 `intent` / `subtext` / `continuity_state` / `breath` / `rhythm` / `emotion_arc`
这 6 个自由文本字段合计占 **1472 - 292 ≈ 1180 字符（80%）**，加上 `evidence` /
`evidence_quotes` 后占 **2583 - 292 ≈ 2291 字符（89%）**。

**旧路径 22.6% 的 `finish_reason=length`，主要是被这些"导演思考痕迹"吃掉的。**
所以 P2 的第一杠杆不是"分幕"，而是"输出里只留下游要用的东西"。

### 1.4 每批条数上限（按 max_tokens）

实测网关（`sensenova-6.9-flash`）的 max_tokens **可达 65536**（4096 会 `length`，
8192/12288/16384/24576/32768/65536 全部 `stop`）。保守按 16384 算：

| 输出形态 | 16384 | 32768 | 65536 |
|---|---|---|---|
| 现状 17 字段 | **7** 条 | 15 | 30 |
| 去掉引文 12 字段 | **12** 条 | 26 | 52 |
| 只留 TTS 6 字段 | **63** 条 | 128 | 257 |

**对照 team-lead 的"每批 20 句可能还要更小"**：
- 按现状 17 字段：20 句需要 20×2104 = 42,080 token，**16384 内不可能**，必然截断 →
  这就是旧路径"每句三审"必须逐句做的原因。
- 按只留 TTS 字段：20 句只需 20×253 = 5,060 token，**16384 绰绰有余**。

**结论：粒度不是"20 句还是 10 句"的选择题，是"输出几个字段"的函数。**
先把输出砍到下游真用的字段，20 句甚至 40 句都不成问题。

### 1.5 方案对比（2741 条全覆盖）

| 方案 | 批数 | 弧线 | 合计调用 | 相对旧路径 |
|---|---|---|---|---|
| **旧：逐句 × 3 agent** | — | — | **51,178** | 1×（22.6% 截断） |
| P2：每批 10 句 | 275 | 51 | 326 | 157× |
| P2：每批 14 句（16384 内，12 字段） | 196 | 51 | 247 | 207× |
| P2：每批 20 句 | 138 | 51 | 189 | 271× |
| **P2：每场景一批（最大 40 句，只留 TTS 字段）** | **69** | **51** | **120** | **426×** |

最大场景 40 句 × 253 token = **10,112 token**，在 16384 内，且低于 70% 判据
（16384 × 0.7 = 11,469）。

### 1.6 截断率判据

| 项 | 值 |
|---|---|
| 旧路径 `finish_reason=length` | **11,709 / 51,789 = 22.6%** |
| P2 设计判据 | 单批输出 p99 < `max_tokens × 0.7` |
| P2 目标 | **< 2%** |

达到判据的方式不是调大 max_tokens（那只是把天花板抬高，模型仍会中途变懒），
而是**让单批输出体积有量化上界**：单场景 ≤ 40 句 × 253 token = 10.1K。

---

## 2. P2 设计

### 2.1 两段结构

```
每场景（51 次）：整场景正文 + 角色卡(只 verified) + profile 摘要
  → 幕弧线：{arc_id, intent, subtext, 3-5 个情绪节点, 基调摘要}
  → 该场景全部句子：intent/subtext 上移到弧线，逐句只留 TTS 字段
每场景 1 批（如果场景 > 40 句则拆，实测没有）
```

合计 **51 + 69 = 120 次调用**。

### 2.2 输出形态（关键决策）

| 层级 | 字段 | 去向 |
|---|---|---|
| 幕级（每场景 1 条） | `intent`、`subtext`、`emotional_nodes`、`arc_summary` | 审计 + 下一场景的上下文 |
| 句级（每句 1 条） | `pace`、`volume`、`intensity`、`emphasis`、`avoid`、`performance_control` | **TTS 只用这些** |

**把 6 个自由文本分析字段从"每句一份"上移到"每场景一份"**：
- 体积从 2741 × 1180 字符降到 51 × 1180 字符
- 分析没有丢，只是换了粒度（场景级而非句子级）
- 这符合 team-lead 认可的逻辑：逐句引文无信息增益，逐句分析痕迹同理

### 2.3 batch_id 追溯（team-lead 硬要求）

```json
{"batch_id": "vol1-s0007-b1", "arc_id": "vol1-s0007",
 "d_start": 133, "d_end": 156, "dialogue_indices": [412, "...", 431]}
```

命名规则：`{vol}-s{scene序号:04d}-b{批序号}`，`arc_id = {vol}-s{scene序号:04d}`。
每条 direction 都带 `batch_id` 与 `arc_id`，出问题能直接定位到哪一批的粒度不对。

### 2.4 取消 `evidence_quotes`，保留 4 条字符串规则

取消理由（team-lead 已确认）：整场景原文就在上下文里，引文没有信息增益。

保留的 4 条规则**全部不调模型**：

| 规则 | 判据 | 拦住什么 |
|---|---|---|
| 长度 | `min_control_chars ≤ len ≤ max_control_chars` | 控制词过短无法执行 / 过长泄漏 |
| 2 组线索 | `_ACTION_CUE_GROUPS` 四组中命中 ≥2 | 退化成"念得很悲伤"这类无效指令 |
| 3+ 字重合 | 与目标正文不得有 ≥3 字连续重合 | 控制词里夹带原文 → TTS 会念两遍 |
| emphasis 子串 | `emphasis` 每项必须是目标正文子串 | 强调词拼错导致对不上音频 |

顺带：`_IDENTITY_CONTROL_TERMS` 仍禁（声音身份由参考音频决定）。

### 2.5 direction 注入只用 verified

复用 `profile_fields.to_direction_injection()`：`verified` 正常注入，
`unverified` 打【未证实】标。P2 接线时**只注入 verified + 标注过的 unverified**，
不静默丢弃也不冒充确定。

---

## 3. 技术债清单（显性，带清除条件）

| # | 债 | 影响 | 清除条件 |
|---|---|---|---|
| 1 | `direction_based_on = "profile_v1"` | direction 未反映新 profile 的 `field_status` | P2 验证后一次性重算，清掉该标记 |
| 2 | `profile_fields` 的 `mode=oneshot` 仍不可用 | 只能用 7 次/角色 | 定位那个 400 的根因后，可降到 1 次 |
| 3 | `field_is_supported` 已放宽 | 引文可能只是"上下文相关"（`quote_relevance=context`） | 下游按 relevance 判断；`--require-owned-quote` 可回退 |
| 4 | `_ProfileValidator` 遇首个错误即抛 | `unverified:` 警告条数 ≠ 未验证字段数 | 读 `sidecars.*.unverified_fields` 才是准的 |

---

## 4. 实施状态

**提交 `9f963ff`。模块 `backend/app/core/direction_batch.py`，回归 16 例。**

### 4.1 修正：51 次而不是 120

第 1.5 节按"弧线 + 批"分开算得 120 次。实现时把**弧线与句级指令放在同一批输出**，
所以是 **51 次调用**（51 个场景各 1 批，最大 40 句 < 63 的粒度上限）。

| | 调用 | 备注 |
|---|---|---|
| 旧路径 | 51,178 | 22.6% 截断 |
| **P2 实现** | **51**（全量预估） | 弧线在批内 |
| P2 QA 实测 | 3（40 句 / 3 场景） | 见 4.2 |

### 4.2 QA 实测（40 句 / 3 批）

| 指标 | 值 |
|---|---|
| 调用 | **3** |
| prompt token | 16,168 |
| 耗时 | 44.7 秒 |
| **truncation_rate** | **0.0%**（旧 22.6%） |
| 产出 | 39 / 40（1 条因 `--limit 40` 落在下一批） |
| 规则警告 | **7 / 39（18%）**，全部是"线索组只有 1 组" |

### 4.3 两处词表补全（有实测，属于项目自身术语）

| 漏的词 | 后果 | 修 |
|---|---|---|
| 组② 缺「气息 / 气声」 | 8/39 误判只有 1 组（项目天天用"气息"） | 补进组② |
| 组③ 缺「重音 / 咬实」 | 另 8 条误判 | 补进组③ |

补全后规则警告 **46% → 18%**。

> 这印证了 `docs/TTS质量控制排查报告.md:1040` 的自述"规则永远追不上现实"。
> 词表是地板不是定义；`validation_problems` 逐条落盘，漏词表现为可复核的警告
> 而不是静默通过。

### 4.4 max_tokens 上限实测

| max_tokens | 结果 |
|---|---|
| 4096 | `finish_reason=length` |
| 8192 / 12288 / 16384 / 24576 / 32768 / 65536 | **全部 `stop`** |

（早前 profile 阶段遇到的 `HTTP 400 invalid arguments` 不是上限问题，是偶发。）

### 4.5 其余落地项

- **batch_id / arc_id / scene_id**：每条 direction 都带（`vol1-s0007-b1` / `arc:S0007-...`）
- **四条字符串规则**全部实现，`emphasis` 词会被掩码避免"重读罗伦斯"误报
- **payload 带 `grain`**（max_lines_per_batch / tokens_per_line_p99 / max_tokens / budget_ratio）
  与 `truncations` / `truncation_rate` / `batches` 逐批回执
- **取消 `evidence_quotes`**；保留身份词禁令

### 4.6 尚未做

| 项 | 状态 |
|---|---|
| 全量 51 场景重算 | **未跑**（会替换 2741 条 direction）。QA 已证明机制可行，等你确认 |
| 18% 规则警告的二轮修复循环 | 未做。旧路径有 `tts_quality_loop.py` 的检测→修复→复检闭环可复用 |
| 接进 `run_full` 的 `step_performance` | 未做（`--direction-backend` 开关待加） |
| `mode=oneshot` 的 400 | 仍未定位（见 P0 报告） |

---

## 附录：复现

```bash
cd E:/projects/novel-voice-cast
# 粒度计算（读现有 2741 条 + 二环 scenes.json）
PYTHONUTF8=1 .venv/Scripts/python.exe scripts/_p2_grain2.py
# max_tokens 上限探针
PYTHONUTF8=1 .venv/Scripts/python.exe scripts/_p2_ceiling.py
```
