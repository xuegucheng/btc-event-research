# BTC 事件合约研究

先看 [研究方向指引](docs/研究方向.md)，再按 [实验规范](docs/实验规范.md) 登记假设。首个问题是 BTC 遇到大量主动卖出却跌不动时，10 分钟后反弹的概率是否增加。目前没有实证结论。

使用 Python 3.11+ 标准库。在仓库根目录运行以下命令。

    python -m unittest discover -s tests
    python study.py examples/demo.csv --delay 1 --horizon 600 --payout 0.8
    python registry.py check

示例数据完全虚构，只验证结算流程。study.py 接收已生成的方向信号与指数价格，不连接账户、不下单。输入格式见实验规范。

## 归档一次研究

1. 在 experiments/ 下按方向和日期保存方案、代码、数据来源与结果摘要。原始数据留在本地 data/。
2. 复制 examples/archive.json 到仓库根目录 draft.json，填写真实结果。证据路径指向仓库内可复核的实验报告。
3. 运行 python registry.py archive draft.json，再运行 python registry.py check。工具追加档案并重建方向指引，保留同一方向的历史版本。
4. 一起提交实验材料、archives/ 和 docs/研究方向.md。GitHub Actions 会检查指引与档案是否一致。

方向说明维护在 docs/方向源.md。修改后运行 python registry.py build。归档更正请追加新记录并注明原记录编号。

## 从聚合成交提取特征

PowerShell 下运行 Get-Content data/trades.csv | python features.py 可生成 R01、R03 所需的秒级基础特征。CSV 表头为 ts_ms,qty,buyer_maker，按 UTC 毫秒排序，数量使用基础币，买方为挂单方填 true（主动卖出），否则填 false。先统一时间单位并去重。输出量差、笔数差和最大成交占比。每秒结束后才可使用该秒特征，实际接收延迟另计。无成交记录的秒不输出，须先区分断流与真实无成交。特征需经实验规则转为信号，再交给 study.py。

## R03 研究交接

[第二轮报告](experiments/R03/run02/report.md) 已归档为 [000009](archives/000009.json)。下一次独立复核可直接将 [Dot 复验任务单](docs/Dot-R03独立复验.md) 全文交给 Dot。任务单涵盖原始数据准备、两轮复现、独立检查和私有分支交付。
