# Dot 任务单 · R03 独立复验与远程归档

[项目首页](../README.md) · [文档目录](README.md) · [实验目录](../experiments/README.md)

> **历史任务单，已完成。** 下文保留任务下达时的仓库状态。查看独立分支的[复验结论](https://github.com/xuegucheng/btc-event-research/blob/4e370e9ef6e822892a4e555fcd4d8dd109e6cdcd/experiments/R03/dot-audit-2026-12-24/report.md)和[复验步骤](https://github.com/xuegucheng/btc-event-research/blob/4e370e9ef6e822892a4e555fcd4d8dd109e6cdcd/experiments/R03/dot-audit-2026-12-24/reproduce.md)。

请在 GitHub 私有仓库 [xuegucheng/btc-event-research](https://github.com/xuegucheng/btc-event-research) 完成 R03 两轮研究的端到端独立复验。请实际执行数据校验、计算、核对、归档和推送。目标是判断原结果能否重现、原方法是否可靠，以及量与笔数背离是否值得保留。复现同一批数据不能算新增样本验证。R04 留给后续研究。

## 1. 先保存验证计划

- 确认账号、仓库私有状态、远程地址、默认分支及工作区状态。以 34e9f696d01ebdc3d1e407f9b8e6ab927c18e436 为被审计的研究快照。交付分支从最新 origin/main 创建，命名为 dot/r03-audit-日期，重名时加序号。保留已有工作，不重置或强推。
- 阅读 AGENTS.md、README.md、docs/实验规范.md、docs/研究方向.md、experiments/R03/run01/plan.md 和 run02/plan.md。先按计划写独立计算和验收口径，记录版本、日期、缺失和重复处理、偏差判断标准。原报告数字不能作为调参目标。
- 在 experiments/R03/ 下新建独立验证目录。将 plan.md 作为证据，按 README 的 registry.py archive 流程新增 R03 计划档案，检查后提交并推送上述分支，再读取行情。每次归档保留旧档。若发现原计划和源码不一致，同时记录两种口径及影响。

## 2. 从原始数据复原

- 在独立临时克隆或工作树中检出研究快照后重跑。原脚本按固定路径写文件，避免覆盖交付分支和既有档案。Python 3.12，参考 pandas 2.3.3、numpy 2.5.0、pyarrow 23.0.1、requests 2.34.2。记录实际版本。
- 原始 ZIP 和分钟缓存未随仓库提交。优先读取本地可用 ZIP 并按原提交中 R03 两轮及 R05 清单核对 SHA-256。缺失则按清单从币安公开档案下载。重新构建特征，不能将原事件表或已有 Parquet 直接当独立证据。对新旧文件差异、缺口、异常日逐项记录。
- 核查 UTC 微秒与毫秒转换、主动买卖方向、日内编号连续性、2026-02-11 精确重复记录、2026-06-29 指数日包补缺。确认 60 个首轮日期和 286 个新增日期互斥，训练参数只来自首轮 12 个训练日。
- 从临时仓库根目录按以下顺序运行原脚本。每步检查退出码和数据清单。若仅下载所需指数文件，可依据 R05 原清单准备 2025 年及 2026 年 1 至 11 月月包和补缺日包，跳过首行全量下载。原脚本会重写清单，务必保留原始基准供比对。

~~~text
python experiments/R05/run01/fetch.py
python experiments/R03/run01/fetch.py
python experiments/R03/run01/aggregate.py
python experiments/R03/run01/run.py
python experiments/R03/run01/check.py
python experiments/R03/run02/collect.py
python experiments/R03/run02/repair.py
python experiments/R03/run02/replicate.py
python experiments/R03/run02/audit.py
~~~

## 3. 独立复核，解释每一处差异

另写可复现的核验程序，直接从原始记录重算核心变量和事件，独立实现量差、笔数差、阈值、13 分钟间隔、分钟收盘可用时间、延迟和结算。核对未来信息泄漏、跨日、重叠、平局、24 格匹配权重、固定方向与随机基线、80% 支付收益。按日配对重采样 5000 次，种子 3101，每轮重算匹配。主检验保持 1 分钟等待、10 分钟持有，0 和 3 分钟只作敏感性分析。

逐轮按日期和分钟对齐原归档事件，分别列出原值、重放值、独立值及差异。样本、方向、胜负平和事件键逐项核对，浮点按原表精度比较。复核分月、半年和市场环境分组。若发现实质问题，保留原始结果，在新目录列明原因、修正前后差异和结论影响。数据不足时明确哪些项目未验证。严禁为了提高胜率改参数或筛日期。

## 4. 写入仓库并实际推送

在交付分支新增中文 report.md、独立核验脚本、依赖与复现命令、精简统计表、差异清单和测试。分别判断代码复现、方法有效性与盈利证据。用大白话说明做了什么、为什么、结果、结论及下一步。说明分钟指数代理、历史补样和样本选择限制。

用 registry.py archive 再追加一次结果档案，证据指向新报告。运行 python registry.py check、python -m unittest discover -s tests 和新增验证测试。检查 git diff，只提交新增验证文件、归档与同步后的研究指引。不得提交原始行情、缓存、凭证或私钥，不接入账户、不下单、不改服务器配置。

将结果提交并推送到同一个私有远程分支，向 main 发起 PR。核对远程 HEAD 与本地提交一致，等待 GitHub Actions，失败时定位并修复。保留 PR 待仓库主人审阅，不自行合并。最后给出中文结论、未解决问题、计划和报告的远程链接、提交 SHA、PR 与检查链接。若因权限无法推送，保留本地提交并说明具体阻塞，不声称已推送。
