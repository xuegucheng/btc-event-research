# BTC 事件合约研究（已结项）

2026-12-27 结项。R01–R28 共留下 61 份研究档案。按各轮验证标准，没有找到能稳定盈利的 BTCUSDT 10 分钟事件合约策略。停止用同一批历史分钟数据继续优化方向信号，不建议据此投入本金。

- [结项报告](docs/结项报告.md) 汇总实证结果、补算方法和停研理由。
- [研究方向指引](docs/研究方向.md) 列出 28 个方向及历次归档。
- [实验规范](docs/实验规范.md) 说明时间切分、结算和对照检验。

## 核心发现

以下均为公开历史行情模拟，未经实盘验证。2026 年复验数据截至 11 月，各轮实际窗口见报告。

1. **赔率门槛**。固定净赔付 80%、平局退本时，非平局保本胜率约 55.56%。若胜率只有 50%，每投入 100 单位平均亏 10 单位。R01–R07 的代表性结果见结项报告。
2. **周末优势未能复制**。[R09](experiments/R09/run01/report.md) 周末亚盘诊断胜率为 60.39%，匹配后的工作日为 50.97%。另按账户规则模拟，工作日九种筛选胜率为 48.68%–52.10%，全部亏损。
3. **微小价差足以改变盈亏**。[R23](experiments/R23/run01/report.md) 延迟入场的 263 笔交易中，假设结算价下调 2 bp，15 笔由赢转亏，净额从 +124 降到 −146 单位。
4. **扩样没有带来独立验证**。[R28](experiments/R28/run01/report.md) 第一组 126 笔包含了 R27 事后组合的全部 100 笔。另一组移除模型门槛后，纯新增 362 笔仅赢 47.24%。R10–R28 反复使用相同年份的结果设计下一轮，后续表现不能当作独立样本外证据。

## 环境与复现校验

使用 Python 3.11+（CI 使用 Python 3.12）。基础结算与归档校验仅依赖标准库；部分实验脚本依赖 `numpy`、`pandas`、`matplotlib`、`pyarrow`、`requests`。

在仓库根目录运行以下命令验证代码与归档一致性：

```bash
python -m unittest discover -s tests
python study.py examples/demo.csv --delay 1 --horizon 600 --payout 0.8
python registry.py check
```

说明：
- `examples/demo.csv` 为虚构示例数据，仅用于验证 `study.py` 结算流程。
- `study.py` 只接收已生成的方向信号与指数价格，不连接交易所账户、不执行下单。
- 原始行情大文件保存在本地 `data/`（已加入 `.gitignore`），复现时请查阅各轮报告及其引用的上游数据清单与 SHA-256 校验记录。

## 仓库结构

- `docs/`：[结项报告](docs/结项报告.md)、[研究方向指引](docs/研究方向.md)、[方向源](docs/方向源.md)、[实验规范](docs/实验规范.md)。
- `archives/`：按时间顺序追加的 61 份 JSON 研究档案（只增不改，保留全部失败与样本不足记录）。
- `experiments/R01`–`R28/`：各轮事前预登记 `plan.md`、分析脚本、统计表、图表与 `report.md`。
- `tests/`：58 项单元测试，核对结算逻辑、归档一致性与各轮实验账本。
- `registry.py` / `study.py` / `features.py`：研究归档、模拟结算与秒级成交特征提取工具。

## 归档与维护说明

项目已停研。以下保留原有预登记与索引生成流程，供复用。

1. 在 `experiments/` 下保存方案、代码、数据清单与报告；原始大文件留在本地 `data/`。
2. 复制 `examples/archive.json` 到根目录 `draft.json` 并填写真实结果。
3. 运行 `python registry.py archive draft.json`，再运行 `python registry.py check` 与 `python -m unittest discover -s tests`。
4. 修改方向定义请编辑 `docs/方向源.md` 后运行 `python registry.py build`。

> **免责声明**：本仓库所有内容均为公开历史数据的量化研究记录，不构成投资建议，不鼓励任何实盘交易。
