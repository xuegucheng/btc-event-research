# BTC 10 分钟事件合约研究

**公开历史模拟 · 2026-12-27 结项 · 28 个研究方向 · 31 份主线报告**

用公开行情预测 BTCUSDT 十分钟后的涨跌，能否长期赚到钱？我们测试了成交压力、均值回归、现货与永续价差以及不同入场时机。**没有找到能在不同年份和执行条件下稳定盈利的策略。**

模拟中每投入 10 单位，猜对赚 8，猜错亏 10，平局退本。剔除平局，胜率要达到 **55.56%** 才能保本。以下结果均未经实盘验证，不建议据此交易。

[结项报告](docs/结项报告.md) · [按问题查找实验](experiments/README.md) · [复现指南](docs/复现指南.md) · [研究档案](docs/研究方向.md) · [R03 独立复验](https://github.com/xuegucheng/btc-event-research/blob/4e370e9ef6e822892a4e555fcd4d8dd109e6cdcd/experiments/R03/dot-audit-2026-12-24/report.md)

## 三个值得复核的结果

| 问题 | 观察到的结果 | 原始报告 |
|---|---|---|
| 周末胜率高，能搬到工作日吗？ | 2026 年 1–11 月周末亚盘胜率为 60.39%，匹配后的工作日为 50.97%。另按账户规则测试的 9 种工作日筛选全部亏损。 | [R09 周末与工作日](experiments/R09/run01/report.md) |
| 价格只差一点，结果会变多少？ | 同样 263 笔买涨交易，假设结算价下调 0.02%，15 笔由赢转亏，模拟净额从 +124 降至 −146 单位。 | [R23 结算偏差](experiments/R23/run01/report.md) |
| 样本扩大后，高胜率还在吗？ | 126 笔中有 100 笔已在上一轮出现。另一次扩样单独统计 362 笔新交易，只赢了 171 笔（47.24%）。 | [R27 等待时机](experiments/R27/run01/report.md) · [R28 扩样](experiments/R28/run01/report.md) |

**为什么停在 R28？** 后期研究反复依据同一批年份的表现调整规则。即使每轮都单独划分时间段，这些数据也无法再独立检验新假设。[结项报告](docs/结项报告.md) 还解释了分钟行情为什么无法验证秒级锁价优势，以及方向猜对后换做永续合约为什么仍可能亏钱。

## 怎么读这个仓库

- **先看结论**　[结项报告](docs/结项报告.md) 汇总关键数字、计算口径和研究局限。
- **追溯证据**　[实验目录](experiments/README.md) 可直接打开每轮方案和报告。[研究方向指引](docs/研究方向.md) 保留了 61 份 [JSON 档案](archives/) 的先后顺序和当时的决策。
- **自己核算**　[复现指南](docs/复现指南.md) 从一个无需下载行情的示例开始，再用 R23 账本复核盈亏。[实验规范](docs/实验规范.md) 说明信号时点、对照组和验证标准。

## 两个分支分别保存什么

| 分支 | 内容 |
|---|---|
| [main](https://github.com/xuegucheng/btc-event-research/tree/main) | 默认阅读入口，包含 R01–R28 的完整主线、结项报告和复现工具。 |
| [dot/r03-audit-2026-12-24](https://github.com/xuegucheng/btc-event-research/tree/dot/r03-audit-2026-12-24) | 从早期快照独立重算 R03。复验支持停止单独优化该规则的结论。可直接读[复验报告](https://github.com/xuegucheng/btc-event-research/blob/4e370e9ef6e822892a4e555fcd4d8dd109e6cdcd/experiments/R03/dot-audit-2026-12-24/report.md)和[重算步骤](https://github.com/xuegucheng/btc-event-research/blob/4e370e9ef6e822892a4e555fcd4d8dd109e6cdcd/experiments/R03/dot-audit-2026-12-24/reproduce.md)。 |

独立复验使用原来的历史日期，不能算新增样本。复验分支保留当时的仓库快照，后续研究请看 `main`。
