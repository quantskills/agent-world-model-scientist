<p align="center">
  <img src="outputs/wechat_article/images_pro/cover_pro_235x100.png" alt="Agent World Model Scientist (v000) — 不用大模型猜涨跌：自进化市场因果-世界模型" width="100%" />
</p>

# Agent World Model Scientist (`v000`) — 自进化市场因果-世界模型

**不用大模型猜涨跌：QuantSkills 开源的一套纯数学可验证、严格零前视、会自我证伪与进化的跨市场量化研究底座**

[简体中文](README.md) | [English](README.en.md)

[![Axiom-1 Live](https://img.shields.io/badge/Axiom--1-在线仿真观测%20%E2%86%97-09090b?style=flat)](https://wt.quant789.com/)
[![QuantSkills](https://img.shields.io/badge/QuantSkills-Catalog%20Contract%20v2-2563eb)](AGENTS.md)
[![Paradigm](https://img.shields.io/badge/Paradigm-World%20Model%20%C3%97%20Causal%20%C3%97%20RSI-6366f1)](references/causal_methodology.md)
[![Markets](https://img.shields.io/badge/Cross--Market-US%20%7C%20Commodities%20%7C%20A--Shares-10b981)](references/universe_config.yaml)
[![Data](https://img.shields.io/badge/Data%20Engine-PandaData%20SDK-f59e0b)](references/source_boundary.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-334155)](requirements.txt)
[![License](https://img.shields.io/badge/License-GPL--3.0--only-2563eb)](LICENSE)

> [!TIP]
> **◈ Axiom-1 在线仿真观测窗口（PandaAI × 松鼠Quant）已开放**：
> 本仓库为开源研究基线版（`Axiom-0 / v000`）。基于同一自进化因果世界模型范式持续演进的在线生产型号 **Axiom-1**（3 × 100W 跨资产虚拟仿真、动态多层因果图谱与真理法庭审计）现已提供纯只读在线观测：
> - **主页与原理概览**：[https://wt.quant789.com/](https://wt.quant789.com/)
> - **实时仿真观测看板**：[https://wt.quant789.com/terminal](https://wt.quant789.com/terminal)
> - **联合出品**：[PandaAI](https://www.pandaaiquant.com/) × [松鼠Quant](https://quant789.com)
>
> *声明：在线仿真页面展示的全部净值与交易均运行于虚拟仿真环境，仅用于模型研究与运行观察，非真实资金账户，不构成任何投资建议。*

---

## 为什么做这个项目？

二级市场量化研究与交易长期困在两个极端之间：
- **传统量化范式**：静态规则写死，宏观定价权一旦换挡只能靠大幅回撤事后人工止血；黑盒模型定期滚动重训直接覆盖旧权重，丧失演化记忆；全样本相关性挖掘混淆巧合与因果，跨时区易混入前视泄露；机制过渡期缺乏认知不确定度刻画；因子库只增不减引发共线性膨胀。
- **黑盒大模型直接预测涨跌**：既难以逐日审计归因，也难以通过严谨的零前视检验与实盘风控要求。

受 Google DeepMind 近期在受控递归自我改进（RSI）闭环上的工程路径启发（显式环境建模 + 客观评估器筛选 + 持久化演化记忆），我们在 [QuantSkills](https://github.com/quantskills/quantskills) 开源 **`agent-world-model-scientist`（`v000` 基线版）**。我们刻意不以黑盒大模型直接预测涨跌，而是先把**金融世界模型、市场因果推断与受控 RSI** 落成一套纯数学可验证、严格零前视、计入真实交易成本的跨市场量化底座。

> **核心闭环**：每日盘前基于可执行因果图谱发出概率分布预测（同步拆解市场随机方差与规律认知方差）→ 盘后用防作弊严格恰当惊奇度（`NLL + CRPS`）检验预测，并通过 Leave-One-Edge-Out 反事实摘除直接定位失效单边 → 常态日保持拓扑静止走有界在线卡尔曼微调；宏观切换日触发残差尸检、四类图变异与 **Purged Walk-Forward MDL「真理法庭」** 裁决晋升 `world_model_v(N+1)`，淘汰旧边永久写入「证伪墓园」。

---

## 核心架构与自进化机制

### 1. 因果推理与归因内核（`feature_builder.py` + `scm_engine.py` + `portfolio.py`）

![因果推理与归因内核](outputs/wechat_article/images_pro/fig02_causal_inference_kernel.png)

### 2. 受控 RSI 六步自进化引擎（`scientist_rsi.py`）

![受控 RSI 六步自进化引擎](outputs/wechat_article/images_pro/fig03_rsi_self_evolution_kernel.png)

![双通道闭环动态示意](outputs/wechat_article/images_pro/fig04_anim_rsi_loop.gif)

### 3. 核心技术栈一览（零黑盒、纯科学计算依赖）

| 核心模块 | 关键数学与算法技术 | 解决的工程问题 |
|---|---|---|
| **跨时区零前视对齐**<br/>`data/feature_builder.py` | 向后非精确时间对齐 `merge_asof(..., allow_exact_matches=False)` + 60 日滚动 Z-Score 截断 | 从接口层阻断美股/A 股日历错位引入的前视泄露（强制 `d_us < T`） |
| **门控因果推理内核**<br/>`model/schema.py` / `scm_engine.py` | 五类非线性门控结构因果模型（Gated SCM）+ 贝叶斯岭回归（Bayesian Ridge） | 刻画非对称机制传导，显式拆解随机噪音（`σ²_aleatoric`）与认知方差（`x'Px`） |
| **防作弊评分与归因**<br/>`model/scm_engine.py` | 严格恰当评分（`NLL` + 独立波动率归一化 `Gaussian CRPS`）+ Leave-One-Edge-Out 反事实 | 堵死放大预测方差刷分漏洞，逐日定位拖累预测的单条失效规律 |
| **常态在线参数适应**<br/>`model/scm_engine.py` | 带 `±3.5σ` 创新截断与贝叶斯先验协方差上界的有界在线卡尔曼滤波（RLS） | 平滑跟踪权重缓慢漂移，防止休眠门控边重启时协方差膨胀导致权重暴冲 |
| **受控自进化内核**<br/>`model/scientist_rsi.py` | 220 日残差三维偏相关 `\|t\|` 筛查 + 4 类图变异（`PRUNE/ADD/SPLIT/REPLACE`）+ Purged Walk-Forward（`220d/5d/60d`）+ MDL 复杂度惩罚 | 实现跨周期拓扑自进化，同时防泄露、防过拟合，并以「证伪墓园」沉淀演化记忆 |
| **过渡期风控与成本核算**<br/>`model/portfolio.py` | 分数凯利信噪比缩放 + 认知不确定度折扣 + 指数谦逊衰减 `exp(-γ·max(0, S-0.82))` + 换手平滑与免交易死区 | 在规律尚未明朗的宏观过渡期主动收敛外推强度并控制交易摩擦 |

---

## 四年真实跨市场样本外实证（2022-08-17 → 2026-11-26）

实验基于 **PandaData 真实跨市场日频数据**（`2022-01-01` 至 `2026-11-26`，120 日预热后连续执行 **1,036 个严格样本外交易日** 逐日回放，扣单边 `10 bps` 交易成本），起点 `v1` 仅写入 8 条教科书式线性先验，全程不接入新闻文本、不设人工事件规则。

### 1. 组合风险收益总览（并行同起点对照）

| 模型 / 对照基准（1,036 个样本外交易日） | 累计收益 | 年化收益 (CAGR) | 年化波动 | 夏普比率 | 最大回撤 | 卡玛比率 | 方向胜率 | 复合惊奇度 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **RSI 因果世界模型（`v1 → v36`）** | **+24.20%** | **+5.41%** | 4.88% | **1.11** | **-6.25%** | **0.87** | **52.33%** | **0.7460** |
| 静态先验对照组（关闭 RSI 演进） | +14.22% | +3.29% | 3.26% | 1.01 | -4.28% | 0.77 | 51.21% | 0.7486 |
| 跨市场等权基准（Equal-Weight） | +30.97% | +6.78% | 12.23% | 0.60 | -20.55% | 0.33 | — | — |

![四年样本外累计净值与水下回撤](outputs/wechat_article/images_pro/fig05_equity_drawdown.png)

- **对比等权基准**：以不到三分之一的回撤深度（`-6.25%` vs `-20.55%`）取得近 **2 倍夏普（`1.11` vs `0.60`）** 与 **2.6 倍卡玛（`0.87` vs `0.33`）**。
- **对比同起点静态先验**：旧规律失效后静态模型信号萎缩，开启 RSI 后收益、夏普、卡玛、方向胜率（跨 6,216 次样本外预测 `+1.12 pp`）与复合惊奇度实现全面提升。

### 2. 能力边界审计与离线可控「因果断裂」归因验证

![分标的误差审计与可控因果断裂对照](outputs/wechat_article/images_pro/fig06_audit_and_synthetic.png)

- **诚实边界（左图）**：在具备清晰跨市场宏观定价锚的**沪铜（`+2.64%`）、沪金（`+0.68%`）、沪深 300（`+0.62%`）** 上取得正向改善；在微盘博弈主导的**中证 1000**、全球定价源头**纳指 100** 与本土股息主导的**中证红利**上存在轻微探索损耗。
- **离线可控断裂验证（右图）**：在预设日切断旧传导、激活隐藏新边的 440 日离线合成市场中，静态先验深幅回撤 `-10.11%`（Sharpe `1.05`），而 RSI 自主演进（`v1 → v16`）录得 **`+35.74%`** 收益、**Sharpe `3.54`**、**MaxDD `-2.19%`**、惊奇度压降 **`+5.85%`**，排除单一历史路径运气。

### 3. 跨周期稳健性、左尾截断与全量 35 次重构统计检验

![跨年度与分波动机制稳健性](outputs/wechat_article/images_pro/fig07_annual_and_regime.png)

![月度分布、相对超额与左尾截断](outputs/wechat_article/images_pro/fig08_monthly_heatmap_and_relative.png)

![全部 35 次真理法庭重构全量审计](outputs/wechat_article/images_pro/fig09_35_promotions_audit.png)

- **跨周期与全波动稳健**：2022–2026 连续 **5/5 个日历年**跑赢静态先验，在基准大跌的 2022 与 2026 年守住零线附近；低/中/高三类波动环境全线正夏普。
- **极端左尾截断**：52 个自然月单月最差仅 **`-1.79%`**（不到等权基准最差月 `-7.73%` 的四分之一），相对静态先验净值比稳步升至 **`1.087`**。
- **全量 35 次审计（排除挑案）**：**`35/35`（100%）** 压降样本外惊奇度、**`34/35`（97.1%）** 提升 60 日验证窗夏普（中位数 `-0.82 → +1.98`），其中**替换失效旧边（`REPLACE`）**贡献最大。

### 4. 四年跨市场拓扑演化实录（`v1 → v36`）

初始 8 条经典线性先验中 **6 条被客观证伪**、仅 **2 条**留存四年；累计通过 **35 次**真理法庭晋升、归档 **24 条**证伪假设，最终收敛为 **10 条**非线性门控因果边：

![四年因果图谱演化时间机器](outputs/wechat_article/images_pro/fig11_anim_causal_evolution.gif)

| 时间 | 版本演进 | 目标标的 | 变异类型 | 自主捕获 / 证伪的真实跨市场机制 |
|---|---|---|---|---|
| `2022-11-10` | `v2 → v3` | `US_QQQ` | `SPLIT_REGIME_GATE` | 加息期将「美债→纳指」由全天候收窄为下行单边门控 `neg_only`，并于 `2025-10` 利率主导退潮后淘汰替换 |
| `2023-03` → `05` | `v4 → v6` | `COPPER` | `REPLACE_FALSIFIED_EDGE` | 证伪滞后的国内黑色系旧周期，切换为海外中国资产隔夜缺口 `us_fxi_gap (pos_only)`，累计贡献 **`+15.00`** 反事实信用 |
| `2023-12` → `2024-04` | `v10 → v18` | `GOLD` | `SPLIT` → `PRUNE` | 全球央行购金打破传统负相关，分两步先收窄再彻底剪枝「美元→黄金」旧边并归档墓园 |
| `2024-09-24` | `v20 → v21` | `CSI1000` | `SPLIT_REGIME_GATE` | 924 放量当日盘后即把过热的成交额边收窄至 `low_vol` 机制，2026 年进一步换入隔夜纳指下行门控 |
| `2022-08` → `2026-11` | `v1 → v36` | `CSI300` / `DIVIDEND` | 留存 / 零边留白 | 「隔夜纳指→沪深 300」四年未失效（累计信用 **`+20.28`**）；中证红利证伪三条外生路径后主动保持**零因果边留白** |

---

## 跨市场标的池与零前视数据契约

覆盖美股宏观 ETF、国内大宗主力期货、中国 A 股与国债三大资产域，共 **19 个状态节点**与 **6 个预测目标**：

| 资产域 | PandaData 接口 | 代表性标的（目标与驱动节点） | 跨时区零前视契约 |
|---|---|---|---|
| **美股 & 全球宏观 ETF** | `get_us_etf_daily` | `QQQ`（目标）, `SPY`, `IWM`, `TLT`, `UUP`, `GLD`, `USO`, `FXI` | 严格 `merge_asof(..., allow_exact_matches=False)`：中国交易日 `T` 仅可见 `d_us < T` 的美股已收盘数据 |
| **国内大宗主力期货** | `get_future_daily_post` | `AU` 沪金（目标）, `CU` 沪铜（目标）, `SC` 原油, `RB` 螺纹, `I` 铁矿, `AG` 沪银 | 后复权连续主力合约，全部动量、比值与商品资金情绪指标严格 `shift(1)` 盘前可用对齐 |
| **中国 A 股指数 & 国债** | `get_index_daily` / `get_fund_daily` | `000300.SH` 沪深 300（目标）, `000852.SH` 中证 1000（目标）, `000922.SH` 中证红利（目标）, `399006.SZ` 创业板指, `511260.SH` 十年国债 ETF | 全部风格利差、成交额 Z 值与国债买盘特征严格 `shift(1)`；ETF 按复权因子自动分段后复权 |

---

## 快速开始与一键复现

### 1. 安装基础依赖

```bash
pip install -r requirements.txt
```

### 2. 运行离线可控「因果断裂」对照实验（零密钥，开箱即跑）

```bash
python scripts/run_replay.py --source synthetic --output-dir outputs/synthetic_demo
```

运行后自动生成单文件离线交互看板 [`outputs/synthetic_demo/causal_evolution_dashboard.html`](outputs/synthetic_demo/causal_evolution_dashboard.html)，浏览器直接打开即可拖动时间轴审计全部因果边生灭与证伪墓园。

### 3. 复现 2022–2026 真实跨市场样本外回放（PandaData）

通过环境变量提供 PandaData 凭证（严禁将任何账号密码写入代码或文档）：

```bash
# macOS / Linux
export PANDADATA_USERNAME="your_username"
export PANDADATA_PASSWORD="your_password"
python scripts/run_replay.py --source pandadata --start 20220101 --end 20261126 --output-dir outputs/pandadata_replay
```

```powershell
# Windows PowerShell
$env:PANDADATA_USERNAME = "your_username"
$env:PANDADATA_PASSWORD = "your_password"
python scripts/run_replay.py --source pandadata --start 20220101 --end 20261126 --output-dir outputs/pandadata_replay
```

> 拉取后的行情会自动缓存至 `data_cache/`（已在 `.gitignore` 中忽略），二次复现无需重复拉取网络数据；同时生成交互看板 [`outputs/pandadata_replay/causal_evolution_dashboard.html`](outputs/pandadata_replay/causal_evolution_dashboard.html)。

### 4. 生成每日盘前预测与盘后审计简报

```bash
python scripts/run_daily.py --source pandadata --start 20220101 --as-of 20261126 --output-dir outputs/daily
```

### 5. 运行单元测试与 QuantSkills 契约校验

```bash
PYTHONPATH=src python -m pytest -v
python scripts/validate_contract.py
```

---

## 仓库目录结构与多 Agent 运行时支持

```text
agent-world-model-scientist/
├── AGENTS.md                           # QuantSkills catalog-contract v2 规范声明
├── CLAUDE.md                           # Claude Code 运行时适配器
├── .cursor/rules/quantskills-agent.mdc # Cursor 运行时规则适配器
├── agents/
│   ├── openai.yaml                     # OpenAI Codex 运行时适配器
│   └── portable-loader.md              # Hermes / OpenClaw 通用加载器
├── references/
│   ├── universe_config.yaml            # 跨市场资产池、8条初始先验与 RSI 超参
│   ├── causal_methodology.md           # SCM、严格恰当 CRPS、卡尔曼与 MDL 推导文档
│   └── source_boundary.md              # PandaData 接口契约、跨时区零前视边界说明
├── src/world_model_scientist/
│   ├── data/                           # pandadata_client.py / feature_builder.py / synthetic_market.py
│   ├── model/                          # schema.py / scm_engine.py / scientist_rsi.py / portfolio.py
│   ├── pipeline/                       # replay_runner.py / daily_scientist.py
│   └── reporting/                      # html_dashboard.py / markdown_report.py
├── scripts/                            # run_replay.py / run_daily.py / validate_contract.py
├── tests/                              # 零前视单测 / 惊奇度与反事实单测 / RSI 进化与端到端单测
└── outputs/                            # 样本外审计日志、交互式 HTML 看板与技术文章素材
```

原生兼容 QuantSkills `catalog-contract v2` 五大 Agent 运行时：`Cursor` · `Claude Code` · `Codex` · `Hermes` · `OpenClaw`。

---

## 当前边界与演进路线

- **`v000` 当前边界**：
  1. 状态池目前仅包含 19 个日频价量与宏观 ETF 节点，尚未接入盘口微结构、盈利预期修正与产业链景气数据；
  2. 候选因果边来自预设池的统计残差扫描，尚不具备结合大模型从非结构化公告与研报中发掘新节点的开放世界发现能力。
- **后续演进方向**：
  1. 扩容多维状态节点（资金流微结构、盈利预期、政策周期与产业链景气度）；
  2. 引入大模型作为开放世界假设提案器——**让大模型提出更具深度的结构候选，但把最终准入大权牢牢锁在纯数学 Purged 真理法庭与证伪墓园中**；
  3. 跨牛熊周期沉淀与检索历史演化记忆，在相似宏观周期重现时复用经验证的门控机制。

---

## 参考文献与研究声明

1. Google DeepMind, *AlphaEvolve: A coding agent for scientific and algorithmic discovery* (2025).
2. Google DeepMind, *Genie 3: Real-Time Interactive World Model* (2025–2026).
3. Google / Google DeepMind et al., *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*, arXiv:2609.14858 (Sep 2026).
4. Xin Yu, Fei Xia, Adams Yu et al. (Google DeepMind, Google Cloud AI, Penn State), *Self-Improvement Memory Enables Continual Recursive Self-Improvement*, arXiv:2611.18856 (Nov 2026).
5. Tilmann Gneiting & Adrian E. Raftery, *Strictly Proper Scoring Rules, Prediction, and Estimation*, JASA (2007).

> **研究边界与免责声明**：本仓库所有代码、方法论、因果图谱、样本外回放数据与交互看板仅用于二级市场量化研究、交易系统架构探索与开源技术交流，不构成任何证券、期货或金融衍生品的投资建议、收益承诺或具体实盘指令。历史样本外表现受限于特定时间窗口与模型假设，不代表未来市场表现。本项目遵循 `GPL-3.0-only` 开源协议。

## 离线复制文章

文章 HTML 与同目录下的 `images_pro` 一起使用。如需单文件版本，请在仓库根目录运行 `python outputs/wechat_article/standalone.py`，再打开同目录生成的 `wechat_article_standalone.html`。脚本只读取随包图片，保留所有动画，不覆盖已有文件。

QuantSkills 发布维护者为 [abgyjaguo](https://github.com/abgyjaguo)。
