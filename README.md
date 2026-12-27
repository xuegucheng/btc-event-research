# BTC 10 分钟事件合约研究

[![Research checks](https://github.com/xuegucheng/btc-event-research/actions/workflows/check.yml/badge.svg)](https://github.com/xuegucheng/btc-event-research/actions/workflows/check.yml)
![Status](https://img.shields.io/badge/status-concluded%20(2026--12--27)-6c757d)
![Directions](https://img.shields.io/badge/directions-28%20tested%20%7C%200%20passed-d9534f)
![Python](https://img.shields.io/badge/python-3.11%2B-3776ab)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

> **公开历史模拟 · 28 个研究方向（R01–R28）· 31 份主线报告 · 61 份预登记档案 · 全部未通过跨年与执行压力检验**

用公开行情预测 BTCUSDT 十分钟后的涨跌，能否在短周期事件合约上稳定赚钱？我们系统测试了成交压力、持仓量、大单结构、现货与永续背离、盘口深度代理、均值回归、周末效应、滚动机器学习以及动态入场时机。**没有找到能在不同年份与执行条件下稳定盈利的策略。**

模拟假设每次投入 10 单位，猜对赚 8，猜错亏 10，平局退本。剔除平局，保本胜率高达 **55.56%**（随机方向期望 −10%）。全部结果基于公开历史数据模拟，未经实盘验证，不建议据此交易。

**[结项报告](docs/结项报告.md)** · **[按问题查实验](experiments/README.md)** · **[复现指南](docs/复现指南.md)** · **[研究档案](docs/研究方向.md)** · **[English Summary](#english-summary)**

---

![周末的反弹优势没有在工作日重现](experiments/R09/run01/weekend.png)

## 三个最值得复核的结果

| 核心问题 | 历史模拟观察结果 | 原始报告与账本 |
|---|---|---|
| **周末胜率高，能搬到工作日吗？** | 2026 年 1–11 月周末亚盘均值回归胜率为 **60.39%**，同环境加权工作日仅 **50.97%**；周末内部薄盘口（59.36%）与普通盘口（59.33%）无差异，9 种工作日账户筛选（48.68%–52.10%）全部亏损，且 2024/2025 跨年差距不显著。 | [R09 周末与工作日](experiments/R09/run01/report.md) |
| **价格只差一点，结果会变多少？** | 同样 263 笔买涨交易，仅假设结算价下调 **0.02%（2 bp）**，就有 15 笔微涨由赢转亏，模拟净额从 **+124 骤降至 −146**。 | [R23 结算偏差](experiments/R23/run01/report.md) · [10 秒复核脚本](docs/复现指南.md#2-用已提交的账本复核-r23) |
| **样本扩大后，高胜率还在吗？** | R28 候选 126 笔中有 **100 笔** 已在 R27 出现，纯新增 26 笔在 2026 年复验期亏损；放宽模型大扩样后，纯新增 362 笔仅赢 171 笔（**47.24%**）。 | [R27 等待时机](experiments/R27/run01/report.md) · [R28 扩样](experiments/R28/run01/report.md) |

<details>
<summary><strong>点击展开更多关键图表（R08 三套经典策略资金曲线 &amp; 270 组网格跨年热力图）</strong></summary>

![三套策略的模拟账户余额](experiments/R08/run01/equity.png)

![连续向下偏离后买涨，优势能否跨年延续](experiments/R08/run03/repeat.png)

</details>

## 28 轮研究演进与为什么停在 R28

```mermaid
flowchart LR
    A["R01–R07<br/>微观结构单因子<br/>样本外多在 48%–52%"] --> B["R08–R09<br/>完整策略与周末拆解<br/>工作日 9 版全亏"]
    B --> C["R10–R27<br/>工作日持续迭代补丁<br/>跨轮次测试集污染"]
    C --> D["R28<br/>扩样证伪 47.24%<br/>2026-12-27 正式结项"]
```

**停研核心原因**：后期 R10–R28 连续 19 轮反复依据同一批 `2025 验证 + 2026 年 1–11 月复验` 表现调整规则，即使每轮单独预登记与时间切分，这些数据也已发生**跨轮次测试集污染（自适应过拟合）**，无法再独立验证新假设。[结项报告](docs/结项报告.md) 另附两项补算：分钟数据下“砸现货吃秒级滞后”的理论门槛，以及将 R23 信号映射到永续合约后为何 **56.65% 方向胜率扣除双边 4 bp 手续费仍亏 −0.75 bp**。

## 这个仓库可以带走什么

- **公开负结果避坑库**：完整保留全部 28 个方向的失败、无效与样本不足记录，不做删改或美化，避免重复踩坑。
- **跨轮次过拟合真实解剖样本**：从 `archives/000001.json` 到 `000061.json`，逐笔还原“单轮纪律严谨、跨轮次如何逐步滑向测试集污染”的全过程。
- **零外部依赖的可复用脚手架**：标准库即可运行事前预登记归档（[registry.py](registry.py)）、10 分钟模拟结算（[study.py](study.py)）、秒级成交聚合特征（[features.py](features.py)）与 58 项自动化测试。

## 30 秒本地验证（无需下载行情）

使用 Python 3.11+（仅标准库），在仓库根目录即可运行结算示例、完整单元测试与归档一致性校验：

```bash
python study.py examples/demo.csv --delay 1 --horizon 600 --payout 0.8
python -m unittest discover -s tests
python registry.py check
```

更多无下载账本核算（如 10 秒复现 R23 的 `+124` vs `−146`）与完整行情重跑步骤，见 **[复现指南](docs/复现指南.md)**。

## 阅读导航

- **先看结论**　[结项报告](docs/结项报告.md) 汇总保本门槛、代表性数字、补算口径与停研依据。
- **按题检索**　[实验目录](experiments/README.md) 按 6 大研究问题列出全部 31 份方案与报告（推荐首读：`R09 → R23 → R28`）。
- **追溯过程**　[研究方向指引](docs/研究方向.md) 按时间倒序保留 61 份 [JSON 档案](archives/) 与当时决策；[实验规范](docs/实验规范.md) 说明信号时点与验证标准。

<details>
<summary><strong>独立复验分支说明（dot/r03-audit-2026-12-24）</strong></summary>

| 分支 | 内容 |
|---|---|
| [main](https://github.com/xuegucheng/btc-event-research/tree/main) | 默认阅读入口，包含 R01–R28 完整主线、结项报告和复现工具。 |
| [dot/r03-audit-2026-12-24](https://github.com/xuegucheng/btc-event-research/tree/dot/r03-audit-2026-12-24) | 从早期快照独立重算 R03，支持停止单独优化该规则的结论。详见[复验报告](https://github.com/xuegucheng/btc-event-research/blob/4e370e9ef6e822892a4e555fcd4d8dd109e6cdcd/experiments/R03/dot-audit-2026-12-24/report.md)与[重算步骤](https://github.com/xuegucheng/btc-event-research/blob/4e370e9ef6e822892a4e555fcd4d8dd109e6cdcd/experiments/R03/dot-audit-2026-12-24/reproduce.md)。 |

独立复验使用相同历史日期，不计为新增样本。

</details>

---

## English Summary

**Status: Concluded & Open-Sourced (2026-12-27)** — An empirical negative-result archive testing whether public market data can produce a durable edge on **BTCUSDT 10-minute binary Event Contracts** (simulated at an 80% fixed payout, requiring a **55.56% break-even win rate**, i.e. −10% expected return on random guesses).

- **Scope**: **28 research directions (R01–R28)**, **31 main reports**, **61 pre-registered JSON archives**, and **58 unit tests** covering order-flow imbalance, open interest, 290M+ aggTrades structure, spot-perp divergence, orderbook depth proxies, mean reversion, weekend vs. weekday effects, rolling ML models, and dynamic entry timing.
- **Outcome**: **0 out of 28 directions passed** cross-year stability, matched-control, and execution-stress checks.
  - **Weekend illusion ([R09](experiments/R09/run01/report.md))**: 2026 weekend Asia-session mean reversion hit 60.39%, but matched weekdays were 50.97%, all 9 weekday low-volume/low-volatility filters lost money (48.68%–52.10%), and 2024/2025 weekend differences were statistically indistinguishable from zero.
  - **Extreme execution sensitivity ([R23](experiments/R23/run01/report.md))**: On 263 identical trades, a hypothetical 2 bp (0.02%) adverse settlement shift flipped 15 marginal wins into losses, swinging simulated PnL from **+124 to −146**.
  - **Adaptive overfitting post-mortem ([R28](experiments/R28/run01/report.md))**: Despite per-round pre-registration, iteratively refining R10–R28 on the same 2025–2026 years caused cross-round test-set contamination; expanding the sample dropped net-new win rate to **47.24% (171/362)**.
- **Reusable takeaways**: Zero-dependency settlement simulator (`study.py`), pre-registration registry (`registry.py`), and a transparent case study on why rigorous single-round discipline still fails without a project-level stopping rule.

*All findings are historical public-data simulations, not live trading results or financial advice.*
