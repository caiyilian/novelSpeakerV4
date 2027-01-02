# BGM prompt 的两个缺陷（2027-01-01，全量前发现）

> 我听不了音频，但 `bgm_music_prompt` 是文本 —— 可以直接审。
> 在 62 条里发现两个必须修的问题，都出在 `sa3_bgm_engine.py` 的 instrumentation 追加逻辑。

---

## 缺陷 1：句号被 rstrip 吃掉

`scripts/sa3_bgm_engine.py:185`：

```python
prompt = f"{prompt.rstrip(' .')} Feature {instrumentation}."
```

**`rstrip(' .')` 同时剥掉空格和句号**，于是拼出来是：

```
...Pure instrumental underscore that leaves room for narration and dialogue Feature solo nylon-string guitar with light shaker.
                                              ↑ 缺句号
```

`dialogue Feature` 连在一起，语法断裂。

**修法**：

```python
prompt = f"{prompt.rstrip(' .')}. Feature {instrumentation}."
# 或直接保留原句号：prompt = f"{prompt.rstrip()} Feature {instrumentation}."
```

---

## 缺陷 2（更严重）：乐器池的 key 不匹配新 type，58% 的段拿错乐器

### 事实

`bgm_segmenter.INSTRUMENTATION_POOLS` 的 key（8 个，旧类型）：

```
daily, suspense, battle, sad, romantic, epic, comedy, horror
```

新路径 `energy → type` 产生的是（5 个）：

```
ambient, daily, tension, build, battle
```

**缺失：`ambient` / `tension` / `build`**

`sa3_bgm_engine.py:173` 的兜底：

```python
pool = INSTRUMENTATION_POOLS.get(bgm_type) or INSTRUMENTATION_POOLS["daily"]
```

→ **这三个类型全部 fallback 到 `daily` 池**（里面有 `solo nylon-string guitar with light shaker` 等）。

### 影响面：36 / 62 = 58%

62 段的 type 分布：

| type | 段数 | 是否在池里 |
|---|---:|---|
| **tension** | **32** | ❌ fallback → daily |
| daily | 26 | ✅ |
| **ambient** | **2** | ❌ fallback → daily |
| **build** | **2** | ❌ fallback → daily |

**58% 的段拿到与 type/energy 矛盾的乐器。**

### 具体矛盾示例

**段 1（ambient, energy 1）**：
```
正文: sparse ambient underscore, sustained low strings and a single soft pad,
      almost no rhythm, wide reverb, space between notes...
追加: Feature solo nylon-string guitar with light shaker.
矛盾: "almost no rhythm" vs 尼龙吉他+沙锤（节奏性乐器）
```

**段 4（tension, energy 3）**：
```
正文: restrained tension bed, muted low strings with a recurring two-note figure,
      soft heartbeat percussion, no resolution, held breath...
追加: Feature solo nylon-string guitar with light shaker.
矛盾: "tension bed / no resolution / held breath" vs 轻快的尼龙吉他+沙锤
```

---

## 为什么会有 instrumentation 追加（不是纯多余）

62 条 prompt **去重后只有 32 条**（如 `restrained tension bed...` 出现 10 次）。
追加轮转的 instrumentation 是为了**打破重复**，用意是对的。

所以修法不是删掉追加，而是**补全池的 key**。

---

## 修法

### 方案 A（推荐）：补齐三个池 + 修句号

在 `INSTRUMENTATION_POOLS` 加：

```python
"tension": (
    "low sustained cello drone with sparse prepared piano",   # 可直接借用 suspense 池
    "muted tremolo strings and ticking woodblock",
    "sub-bass pulses with detuned music box",
    "solo bass clarinet over quiet cymbal washes",
    "col legno strings and breathy low flute",
),
"ambient": (
    "sustained low strings and a single soft pad",
    "warm drone with distant bell harmonics",
    "sparse harp harmonics over low pad",
    "soft organ pad with long reverb",
    "single sustained cello note with room tone",
),
"build": (
    "rising string ostinato with soft timpani",
    "layered pads with slowly increasing dynamics",
    "pizzicato strings building to a held chord",
    "low brass swell over ticking percussion",
    "arpeggiated harp accelerating into full strings",
),
```

并把 `daily` 池的 key 保留；`suspense`/`sad`/`romantic`/`epic`/`comedy`/`horror` 可以留着（老路径兼容）。

**然后修句号**：
```python
prompt = f"{prompt.rstrip(' .')}. Feature {instrumentation}."
```

### 方案 B（更保守）：映射到已有池

```python
_TYPE_ALIAS = {
    "ambient": "sad",        # 或新建
    "tension": "suspense",
    "build": "epic",
}
pool = INSTRUMENTATION_POOLS.get(_TYPE_ALIAS.get(bgm_type, bgm_type)) \
       or INSTRUMENTATION_POOLS["daily"]
```

**但方案 B 会让 tension 用 suspense 池的乐器** —— suspense 池的内容是"cello drone / prepared piano / woodblock"，
和 tension 的"restrained tension bed"更搭。**方案 A 更直接。**

---

## 验收（修完后跑）

1. **62 条 prompt 里不含 `dialogue Feature`**（句号修好）
2. **type 全部在池里**（`ambient/tension/build` 不再 fallback）
3. **抽 3 条 tension 段的 prompt，看追加的乐器是否与正文一致**
   （如：正文 "muted low strings"，追加应该是 cello drone 而不是 nylon guitar）
4. 然后才跑全量 248 条

---

## 一个观察：这是"改了一半的类型系统"

`energy → type` 引入了新类型名（ambient/tension/build），
但**下游的 `INSTRUMENTATION_POOLS` 还是旧类型名**。

**类型名改了，所有依赖它的查找表都要改** —— 否则会静默 fallback 到默认值。
而 fallback 是静默的（`or INSTRUMENTATION_POOLS["daily"]`），不报错。

**这条和"BGM 文件名不带语义 ID"同一类：静默地用了错的东西。**
