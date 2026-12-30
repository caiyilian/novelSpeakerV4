# truth_cleanup — 答案 v2 清洗流水线

> 评估前置工程，**不是产品模块**。只产出更准的 ground truth，不改标注器。
> 设计与理由见 `docs/答案大清洗_总体设计与执行方案_2026-12-30.md`。

## 跑一卷的顺序

```bash
cd tools/truth_cleanup

python stage0_build.py  --volume N          # 引语/答案/场景对齐
python stage1_entities.py --volume N        # 整卷实体抽取（6.9 + deepseek）
python stage1b_labels.py  --volume N        # 现有标签归并成实体组（6.9）
python build_registry.py  --volume N        # 实体表 + 别名映射

python stage2_blind.py    --volume N        # 场景盲标，不给答案（6.9）
python stage3_audit.py    --volume N        # 看答案找错（deepseek）
python stage4_reverse.py  --volume N        # 按角色枚举台词（6.9）

python merge_votes.py     --volume N        # 三路信号 -> 决策 + 裁决队列
python stage5_arbiter.py  --volume N --model sensenova-6.9-flash
python stage5_arbiter.py  --volume N --model deepseek-flash
python resolve_arbiter.py --volume N        # 双裁决一致才改；读 overrides/

python stage8_answers.py  --volume N --write
python stage10_rescore.py                   # 对 v2 重算已保存的 8 方案
```

## 关键约束（踩过坑，别改回去）

1. **盲标与反向枚举都来自 6.9，不能算两票。**
   只有 `audit`（deepseek，不同家族）与盲标一致时才允许自动改。
2. **元语言引语优先**：`「糟糕」「可否？」` 这类被谈论的词，即使附近有人物也标 `无人称引语`。
   `meta_guard.py` 是机械守卫。
3. **证据闸门**：改动必须给真实行号；无归属的开场对答允许 `context_support`（双裁决一致 + 置信≥4 + 附近 5 行有实体）。
4. **组内别名一律归一**；只有同一写法指向多个实体时才禁止映射。
5. **人工裁定放 `overrides/volN.json`**：双裁决分歧、闸门不过、或复核发现的错误，都写在这里，附原文行号理由。
   每条都能回滚、可审计。

## 产物（`work/`，不入 git）

```
work/volN/
  quotes.jsonl  scenes.json
  entities_*.json  label_groups.json  registry.json
  blind_*.jsonl  audit_*.jsonl  reverse_*.jsonl
  decisions.jsonl  arbiter_queue.jsonl  arbiter_*.jsonl
  final_decisions.jsonl  ambiguity.json  unresolved.json
work/answers_v2/volumeN_answers.txt
work/changelog.jsonl
work/rescore/{scores.json,report.md}
work/_usage.jsonl
```

## 模型与额度

- 主力 `sensenova-6.9-flash`（与项目标注模型不同家族，1M 上下文，~120 RPM/key）。
- 第二意见 `deepseek-flash`（审计/裁决；勿用于盲区检测，它与标注模型同家族）。
- `kimi-k3` / `glm-5.3` 不用（5 RPM）。
- 走本地网关 `127.0.0.1:18787`（28 账号）；并发 6–8。
- 单场景一次请求（带前后各 20 行），不把一场拆成几十次。

## 复现

提示词版本 `p1.0`（`prompts.PROMPT_VERSION`）。改提示词必须升版本，否则历史结果不可比。
