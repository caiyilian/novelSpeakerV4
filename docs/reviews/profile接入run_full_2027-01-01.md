# 补充：profile 接入 run_full（2027-01-01 收尾）

> 承接 `f848cb1`（profile 拆字段），按 team-lead 定的三件事收尾。
> 提交：**`216a507`**
> 本文只记增量；主体设计见 `profile拆字段_实施结果_2027-01-01.md`。

---

## 1. 落盘契约（已落地）

`--profile-backend {split_field,legacy}`，默认 `split_field`。`performance_profiles.json` 的 meta：

```json
{
  "model": "sensenova-6.9-flash",
  "backend": "split_field",
  "pipeline_version": 1,
  "prompt_signature": "<sha256 of 全部提示词与字段问题>",
  "source_hash": "<sha256 of 该角色输入>",
  "roster_fingerprint": "<sha256 of 本次涉及的 roster>",
  "target_speakers": ["罗伦斯", "赫萝", "旁白"],
  "profile_sidecars": {
    "罗伦斯": {"field_status": {...}, "unverified_fields": [], "quotes_per_field": {...}}
  }
}
```

### 1.1 一个必须记下的坑：`source_hash` 的 roster 范围

team-lead 要求"`source_hash` 必须包含角色表，否则换角色表后 checkpoint 会误命中"。我第一版把
**整份 roster 的指纹**放进单角色 hash，结果：

> 同一角色的 hash 会随"同一次还处理了谁"变化 —— 单角色重跑与三角色全跑算出两个不同的 hash。

已改为：`source_hash` 覆盖**该角色自己的 roster entry**（名字 + 别名 + kind + 线索），
用 `roster_fingerprint_of_entry()` 算；**整份 roster** 的指纹放 `meta.roster_fingerprint`
并同样参与 `source_hash` 重算。这样换角色表仍失效，但单角色重跑稳定。

### 1.2 profiles 保持 legacy 形状

因为旧字段集没有位置放 `field_status`，新信息放 `meta.profile_sidecars`。
`to_legacy_validator_shape()` 负责剥离，`to_direction_injection(profile, sidecar)` 负责恢复。
测试断言"存盘 profile 里不含 field_status"，防止以后有人把它塞回 profile 破坏兼容。

---

## 2. `unverified` 的下游语义（已落进代码）

`to_direction_injection()` / `direction_injection_all()`：

| 字段状态 | 注入方式 |
|---|---|
| `verified` | 正常注入 |
| `unverified` | **注入但打【未证实】标**，不丢弃 |
| `derived`（摘要） | 注入；若摘要压缩了未证实字段，摘要行也带标记并列出是哪几项 |

实测输出（构造一个 `baseline_delivery` 未证实的卡）：

```
- baseline_delivery：【未证实】语速中等偏快，句与句之间常留短促换气……
```

**为什么这样对**：丢弃会让 direction 少信息（连"不知道"都不知道）；裸注入会让猜测读成事实。
标注是唯一既保留信息、又不冒充确定的做法。

---

## 3. 双验收门（旧校验器一行没改）

| 门 | 校验什么 | 用在哪 |
|---|---|---|
| `validate_profile_payload`（旧，未改） | 旧路径的 meta 哈希 + `decision_path == blind_dual_review_then_adjudication` | `--profile-backend legacy` |
| `validate_profile_payload_split_field`（新） | 本后端 meta 三项哈希 + `decision_path == per_field_whole_volume` + `field_status` 覆盖 + 现有 `_ProfileValidator` | `--profile-backend split_field` |

### 3.1 为什么不能强行过旧门

旧门要求每个 profile 声明 `decision_path == 'blind_dual_review_then_adjudication'`，并校验它自己那套
`prompt_signature` / `source_hash`。**per-field 路径没有双盲三审**，声明它等于伪造决策证明。
实测：新 payload 送旧门，得到 7 条拒收 —— 这是**正确行为**，不是缺陷。

新门保留了旧门**所有实质规则**：内容字段非空、身份词禁令、引文必须是原文精确子串、
必须有一条引文来自本角色台词 —— 全部通过现有 `_ProfileValidator` 执行。

### 3.2 `unverified` 与旧字段校验器的冲突（已解）

`unverified` 字段在 legacy 形状里是空串，旧字段校验器直接报 `narrative_role must not be empty`。
**这推翻了我上一份报告里"全部通过"的说法** —— 那 3 次恰好全 `verified`。

现在：字段级异常若与 `unverified_fields` 里的名字匹配，降级为 `unverified:` 前缀的**警告**；
其余拒收仍是**硬错误**。调用方把 `unverified:` 项打印成警告，不阻断流水线。

> 注意：`_ProfileValidator` 是**遇到第一个错误就抛**，所以警告条数 ≠ 未证实字段数。
> 这是它的既有行为，我没有改。

---

## 4. 两处放宽（都有实测支撑，不是我图省事）

### 4.1 `field_is_supported` 从"引文必须与角色相关"放宽为"必须有 verbatim 引文"

原判据要求引文所在行含角色名，或就是该角色的台词行。实测罗伦斯**偶发**失败：

```
罗伦斯: unverified=['narrative_role', 'emotional_range']  confidence 0.75
```

原因：`narrative_role` 这类**元层面字段**会合法地引用描写他的旁白（"读者随他行商"），
那一行不含"罗伦斯"三个字。

已放宽为"有 ≥1 条精确子串引文即成立"，相关性改由 `quote_relevance()` 记录并传给下游：
`own_line`（在他台词行）> `named`（含名字）> `context`（旁白/代词/别名）。
**这是把硬门变成信号**，不是把校验关掉 —— 引文仍必须是原文精确子串，旧门仍要求一条台词行。

实测效果：罗伦斯 `9 次调用 → 7 次`，全字段 `verified`，`confidence 1.0`。

### 4.2 CLI 增加 `--labels`，用真 parser 求"本角色台词行集合"

CLI 原先只认"以角色名开头的行"，而本书台词是「」格式，**own lines 恒为空**。
后果：赫萝（自称「咱」）的引文行不含"赫萝"三字，`2 个字段被误判 unverified`。

现在 CLI 走 `app.core.parser.parse(novel, labels)`，得到的 own lines 与 `run_full` 一致。
赫萝重跑：`unverified=[]`，通过验收门。

---

## 5. 顺带修

`meta.model` 之前硬编码 `SENSENOVA_FLASH_LITE_MODEL`，那个常量值仍是**已退役的
`deepseek-v4-flash`**（网关 2027-01-01 已禁用）。改为从 client 记录实际服务的模型，
现在正确显示 `sensenova-6.9-flash`。

---

## 6. 实测（3 个角色，sensenova-6.9-flash）

| 角色 | 调用 | prompt tokens | 耗时 | unverified | split_field 验收门 |
|---|---|---|---|---|---|
| 罗伦斯 | 7 | 560,075 | 39.0 秒 | **空** | 通过 |
| 赫萝 | 7 | 560,229 | 50.9 秒 | **空** | 通过 |
| 旁白 | 7 | 553,509 | 51.7 秒 | **空** | 通过 |
| **合计** | **21** | **1,673,813** | 约 2.4 分钟 | — | — |

team-lead 预估"21 次 / 168 万 token"，实测 **21 次 / 167.4 万**，吻合。

---

## 7. 成本记账（按 team-lead 要求写进报告）

```
P0 单角色：7 次 / 56 万 token
P0 三角色：21 次 / 168 万 token
P2 direction（预估）：6 幕 × (1 弧线 + ≈23 批) = 144 次
合计：165 次
```

**RPM=20 时下限约 8.3 分钟**，可接受。

### 备选优化（记下不做）

| 优化 | 预期 | 前提 |
|---|---|---|
| 只对需要的字段贴整卷 | `diction_and_rhythm` 只需该角色台词行，80K → 可能 10K；7 次 → 约 2.5 万 | 等 P2 做完有完整口径再评估 |
| 上下文缓存 | 7 次共享同一份整卷 → 约 8 万 | 网关需支持 prompt caching，未验证 |

**当前不做**：解卡阶段先要稳定基线，优化留到 P2 之后。

---

## 8. 状态与下一步

**已做**：接入 run_full、落盘契约、unverified 注入语义、三角色重生成、旧产物备份。

**未做（按 team-lead 指示停在报数字）**：

| 未做 | 状态 |
|---|---|
| 替换 `performance_profiles.json` | 3 个角色产物已就绪，`bak-20270101` 已备份；**等你确认再替换** |
| direction 的 prompt 加"只注入 verified"规则 | 代码已有 `to_direction_injection()` + 【未证实】标注；**接线到 direction 的 prompt 是 P2 的事** |
| P2 direction 分幕批量 | 未开始 |

**关于"每批 20 句可能还要更小"**：我同意并记下了。`finish_reason=length` 22.6% 不是截断故障
而是任务量过载，所以 P2 的粒度设计会按"输出预算 ÷ 单条长度"倒推，而不是拍 20 这个数。

---

## 附录：产物与提交

| 项 | 路径 |
|---|---|
| 模块 | `backend/app/core/profile_fields.py` |
| 接线 | `scripts/run_full.py`（`--profile-backend` / `--cast-json` / 校验分发） |
| 回归 | `tests/test_profile_fields.py`（18 例） |
| 接线验证脚本 | `scripts/_p0_wiring.py`（用已产产物替身，零 token） |
| 三角色产物 | `backend/data/profile_fields_{罗伦斯,赫萝,旁白}_fields.json` |
| 旧产物备份 | `performance_profiles.json.bak-20270101`、`...checkpoint.json.bak-20270101` |
| 提交 | `216a507` |
