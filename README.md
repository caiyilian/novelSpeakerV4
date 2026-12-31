# NovelSpeakerV4

**小说对话说话人标注系统** —— 把整本小说中每一处 `「」` 引号的内容，标注出说话人。

```
输入  (novel.txt)                      输出  (labeled.txt)
「这是最后一件了吧？」                   村民
「嗯，这里确实有……七十件。多谢惠顾。」     罗伦斯
```

**评估集**：5 卷 / 7009 条引语 · **目标**：每卷准确率 > 95%

---

## 当前状态（2026-12-31）

| 指标 | 值 |
| --- | --- |
| **最优方案** | 综合两层仲裁（`final_arbiter.py`，分支 `feat/scheme-7-combined`） |
| **五卷准确率（归一后，主指标）** | **96.59%**（方案7）/ 96.45%（方案3）/ 95.95%（方案2） |
| **逐卷** | 97.48 / 97.12 / 97.04 / **95.00** / 96.50 —— 五卷均 ≥95% |
| **严格口径** | 91.50%（差额 = 写法噪声，已由后处理消除） |
| **单卷用时** | 3.2–3.8 h（五卷并行）→ 端到端约 4 h |
| **模型** | **`sensenova-6.9-flash`（默认，标注）**；`deepseek-flash` 备选；答案清洗用两者交叉 |

**三个口径必须分清**（详见 `docs/标签归一与评测口径_2026-12-31.md`）：

| 口径 | 方案7 | 含义 |
| --- | ---: | --- |
| 严格 | 91.50% | 输出字符串 == 标准名 |
| 归属 | 91.59% | 两侧归一到实体后比对 |
| **归一后** | **96.59%** | 输出先过 `normalize_labels.py` 再比 —— **对外报告用这个** |

> 归一后比严格高 **5.1pp**，且归属≈严格，说明这 5pp 全是"写法差异"
> （`叶克伯/叶克柏`、`伊弗/芙洛儿`、`磨粉匠/艾凡`），**不是认错人**。

**答案已大清洗**：7009 条全部单标签（原 v1 有 1344 条多标签），共改 1576 条
（归属纠错 171 + 写法归一 1405）。抽样回归 1273 条，残余错误率 **≈1.2%**。
见 `docs/答案大清洗_结果报告_2026-12-30.md`。

> ⚠️ **历史更正**：早期"93.65% 是模型能力上限"已被推翻（评分器 bug 导致 56 条误判）；
> 此前 README 的 94.65% 是 **v1 多标签任选**的宽松口径，与上表不可直接比较。

---

## 快速开始

```bash
# 依赖（可选，仅桌面控制台需要）
python -m pip install -r requirements-gui.txt

cd annotator

# 1) 单卷标注（连续多轮基线）—— 会额外产出 raw_output.normalized.txt
python cont_agent.py --volume 1 --tag contfull

#    换模型 / 关守卫（A/B 用）：
NOVEL_MODEL=sensenova-6.9-flash python cont_agent.py --volume 1 --tag nova
NOVEL_GUARD=0 python cont_agent.py --volume 1 --tag noguard

# 2) 整卷通道（第二信号源）
python evidence_annotate.py --volume 1 --with-ledger --tag evledger

# 3) 评分（必须用修正后的评分器，双侧归一）
python score_fixed.py --evidence frozen

# 4) 标签归一（确定性后处理，零模型调用）
python normalize_labels.py --all          # 归一各个 raw_output.txt
python normalize_labeled.py --all         # 归一最终产物 labeled.txt（自动备份）
#    主流程已内置：run_label.py 跑完会自动归一，NOVEL_NORMALIZE_LABELS=0 可关

# 5) 分歧仲裁（最优方案，需先切分支）
git checkout feat/scheme-2-arbiter
python arbiter_agent.py --volume 1 --tag arb
```

**模型池配置**：`annotator/probe_dsv4flash.py` 的 `load_pool()` 读取 API 池（20 个账号）。
**角色账本**：`annotator/twopass_annotate.py` 生成，是各裁决器的共同输入。
**标签表**：`annotator/label_tables.json`（4 KB，入 git）；完整实体表由 `tools/truth_cleanup` 生成到 `work/volN/registry.json`。
**运行环境**：必须用项目 venv（`binaries/python/envs/default/`），managed Python 3.13 缺 `requests`。

---

## 方案与结论

围绕"提升准确率"共实现并五卷全量测试了 **8 个方案**：

> ⚠️ **脚本位置**：下表 8 个方案中，**只有基线 `cont_agent.py`、整卷通道 `evidence_annotate.py`、评分器 `score_fixed.py` 在 `master` 上**；
> 其余 5 个方案脚本位于各自的功能分支（**未合入 master**）。查看请先 `git checkout <分支>`：
>
> | 方案 | 脚本 | 分支 |
> | --- | --- | --- |
> | 综合两层仲裁 | `final_arbiter.py` | `feat/scheme-7-combined` |
> | 三通道仲裁 | `arbiter3_agent.py` | `feat/scheme-3-three-pass-arbiter` |
> | 分歧仲裁 | `arbiter_agent.py` | `feat/scheme-2-arbiter` |
> | 精确契约 | `arbiter5_agent.py` | `feat/scheme-5-precise-contract` |
> | 对抗裁决 | `refuter_agent.py` | `feat/scheme-4-refuter` |
> | 场景块 | `scene_block_agent.py` | `feat/scheme-1-scene-block` |
> | 判据修正 | `np_refine_agent.py` | `feat/scheme-6-attributable-np` |
>
> 所有分支均已推送到 `github.com/caiyilian/novelSpeakerV4`。

| 排名 | 方案 | 脚本 | 归一后（主） | 严格 | 结论 |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | **综合两层仲裁** | `final_arbiter.py` | **96.59%** | 91.50% | 当前最优 |
| 2 | 三通道仲裁 | `arbiter3_agent.py` | 96.45% | 91.35% | 与最优差 0.15pp |
| 3 | 分歧仲裁 | `arbiter_agent.py` | 95.95% | 90.95% | 机制最简洁 |
| 4 | 精确契约 | `arbiter5_agent.py` | 95.22% | 90.22% | 健壮性改进 |
| 5 | 对抗裁决 | `refuter_agent.py` | 94.92% | 89.94% | 与分歧仲裁互补 |
| 6 | 场景块 | `scene_block_agent.py` | 94.57% | 90.08% | 场景级视野 |
| 7 | 判据修正 | `np_refine_agent.py` | 94.37% | 89.40% | 事后补救 |
| 8 | 整卷通道 | `evidence_annotate.py` | 94.21% | 89.69% | 第二信号源 |
| — | cont基线 | `cont_agent.py` | 90.85% | 87.37% | 逐条滚动 |

> 均为对 **答案 v2** 重算（不重跑标注）。逐卷数字见 `work/rescore/report.md`。

**四条被数据验证的核心结论**：

1. **分歧仲裁是唯一稳定有效的机制** —— 两个独立通道（逐条滚动 vs 整卷+账本）的标签分歧 = 真实信息增量，远优于同源投票。
2. **新增信号源必须同时满足「不同源」和「足够准」** —— 低质量第三通道引入的分歧中噪声是信号的 5.5 倍（实测）。
3. **改动评测口径时，评分器必须同步审计** —— 本项目曾因此产生 56 条的评分偏差。
4. **写法噪声要用确定性后处理消掉，不要算进准确率** —— 归一后比严格高 5.1pp，
   且这部分与"认人"无关。详见 `docs/标签归一与评测口径_2026-12-31.md`。

---

## 当前瓶颈与下一步

答案侧已基本清完（残余 ≈1.2%，见 `docs/答案大清洗_结果报告_2026-12-30.md`）。
剩余错误集中在**标注器本身**：

| 成因 | 说明 | 候选对策 |
| --- | --- | --- |
| 元语言引语过判/漏判 | `「毒风」是个不错的形容`、`他说了「糟糕」` | 把 `meta_guard` 规则（拟声硬判定 + 元语言标记）写进标注器提示词 |
| 泛指粒度 | `酒吧客人 / 村民 / 男子` 与「一名男子」的具体主体冲突 | 场景实体层 + 共识风险触发器 |
| 共识盲区 | 两通道标签相同但都错，分歧检测器不触发 | 反向枚举（truth_cleanup 已验证有效）|

**下一步**：

1. 把 `tools/truth_cleanup/meta_guard.py` 的判据并入 `cont_agent.py` / `evidence_annotate.py` 提示词，
   用卷 4 做对照（该卷泛指类错误最多）。
2. 若要继续压分数，先扩改动层抽样到 200+ 条，把残余区间从 0.7–3.5% 收到 ±0.5%。
3. 评分器统一改用三口径（严格 / 归属 / 归一后），历史报告不再混用。

---

## 项目结构

```
novelSpeakerV4/
├── annotator/              # 标注与实验脚本（核心）
│   ├── cont_agent.py              # 基线：连续多轮逐条标注（master）
│   ├── evidence_annotate.py       # 整卷通道 / 第二信号源（master）
│   ├── twopass_annotate.py        # 角色账本生成（master）
│   ├── score_fixed.py             # 评分器：双侧归一（master）
│   ├── normalize_labels.py        # 标签归一后处理，确定性、零模型调用（master）
│   ├── label_tables.json          # 归一表（4 KB，入 git）
│   ├── make_error_list.py         # 审阅流程：生成文件A（master）
│   ├── make_final_review.py       # 审阅流程：生成交互网页（master）
│   ├── revise_answers.py          # 答案口径修订（master）
│   └── results/                   # 标注产物（不入 git，按日期归档）
│   # 其余方案脚本（arbiter_agent / final_arbiter / refuter_agent /
│   #   arbiter3_agent / arbiter5_agent / scene_block_agent /
│   #   np_refine_agent）在各自 feat/scheme-* 分支，未合入 master
│
├── tools/truth_cleanup/    # 答案大清洗流水线（评估用，不是产品模块）
│   ├── stage0…stage10_*.py        # 对齐 / 实体 / 盲标 / 审计 / 枚举 / 裁决 / 抽样 / 重算
│   ├── meta_guard.py              # 元语言 + 拟声守卫（判据可移植到标注器）
│   └── overrides/volN.json        # 全部人工裁定（附原文行理由）
│
├── data/                   # 语料与答案
│   ├── novel.txt                  # 第 1 卷原文
│   ├── answers.txt                # 第 1 卷参考答案（v1，从未被覆盖）
│   ├── evidence_vault.json        # 已验证身份库（评分器依赖）
│   └── volume{2..5}/              # 第 2-5 卷 novel.txt + answers.txt
│       # 注意：第 1 卷直接用 data/ 根目录（代码里 VOLUME_DIRS[1] = data/）
│
├── src/                    # 旧系统（24 个模块，约 16900 行；保留供参考）
│   └── run_label.py               # 评分核心（_validation_lenient_match 等）
│
├── tests/                  # 单元测试（unittest；含 test_normalize_labels.py）
├── work/                   # 清洗产物：answers_v2 / registry / changelog（不入 git）
├── backup/                 # 历史产物与冻结证据库（不入 git）
├── docs/                   # 报告与审阅文档
│
├── launch_control_center.cmd      # 桌面控制台启动
└── build_control_center_exe.cmd   # 打包 EXE
```

---

## 标注规则（判定口径）

**说话人归属**：

1. 角色当场说出的话 → 标该角色
2. 内心独白（原文有「心想」「暗自说」「脑海里」等心理动词）→ 归该角色
3. 群体发言 → 标群体名
4. 以下标 `无人称引语`：
   - 纯环境声、动物声、拟声词
   - **被当作语言材料谈论的词句**（原文有「这句话」「这两个字」「这个称呼」「单字」等**元语言标记**）
   - 叙述者给神态/姿态配的字幕式引号
5. 短语气词、应答词、省略号（「唔。」「咦？」「……」）**仍是发言**

**标签写法**：

- **有名字的用名字，没有名字的用职业或身份**；同一角色全卷统一标签。
- 多段式译名只取**正文中作为独立称呼出现最多**的一段（`克拉福·罗伦斯→罗伦斯`、`马克·柯尔→马克`）。
- **化名、称号不作标准名**（`伊弗` 是芙洛儿的生意化名 → 标准名 `芙洛儿`；`贤狼赫萝→赫萝`）。
- 每个实体**只有一个标准名**，别名交给 `normalize_labels.py` 归一，答案里不再写 `A|B|C|D`。

> 口径来源：`docs/重构准备三_口径裁定与三阶段流水线_2026-09-20.md` +
> `docs/答案大清洗_总体设计与执行方案_2026-12-30.md`（命名规则定稿）。

---

## 桌面控制台（可选）

```cmd
python -m pip install -r requirements-gui.txt
launch_control_center.cmd
```

首次启动需选择 API key 文件（仅保存路径）。控制台以隐藏子进程启动各卷、关闭窗口后驻留系统托盘；支持继续/重试（保留断点）与重启（去重备份后 `--reset-state`）。

打包单文件 EXE：

```cmd
build_control_center_exe.cmd    # 输出 dist\NovelSpeakerControlCenter.exe
```

---

## 环境说明

- Python 3.13（managed）或 3.8；实验脚本需 `requests`
- **必须使用项目 venv**：`C:/Users/Administrator/.workbuddy/binaries/python/envs/default/`
  （managed Python 3.13 缺 `requests`）
- 产物（`annotator/results/`、`tmp/`、`data/`、`backup/`）**均不入 git**，本地按日期归档

## License

MIT
