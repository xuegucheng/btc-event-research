# 复现方法、环境及审计边界
- 审计源快照：`34e9f696d01ebdc3d1e407f9b8e6ab927c18e436`；交付基点 `81c61397289cc4e79316624cdf17551332b46eef`，冻结计划提交 `9e0c26e2802a9e7be838ca346294661fcbe9c96b`。
- 本次云端执行环境 Python 3.12.16、pandas 2.2.3、numpy 2.3.5、pyarrow 25.0.1、requests 2.34.2。原作者版本见原报告，版本差异可能导致浮点末位文本及 gzip 字节差异。依赖只在隔离目录安装，无登录交易账户。
- 云端命令行 Git 未认证，直接 clone 私有仓库失败；通过已授权 GitHub API 从已知快照和交付基点的文件读取（核对 Git blob SHA），在本地不同目录保存原表和执行副本。提交通过 GitHub API 建立真正的 Git tree/commit、非强制更新独立分支，不伪称运行了 CLI git push。后续复核者可直接以 git clone / worktree 方式创建只读快照。`README.md` 与任务单在交付基点新增交接文字，不影响原代码或输入。
- 数据从原三份清单按 URL 获取，附带校验值、冻结清单值、实际 SHA-256 必须一致，ZIP CRC 无误，现货文件字节数相符。数据只留本地，输出证据保存 SHA 及质量摘要。R05 只下载 R03 所需 23 个月包和 2026-06-29 日包（任务单允许跳过无关全量下载），R05 原清单保持原状。
- `download_checks.csv` 是下载和校验结果；`raw_quality.csv` 是独立全量重读数据质量；`index_quality.csv` 按 ZIP 记录分钟覆盖；`adjacent_day_ids.csv` 检查相邻日切点；`replay_hashes.csv` 同时保留复跑前后哈希；`comparisons.csv` 和 `differences.csv` 记录逐键字段的差值；独立结果以 CSV 统计及可重建的事件文件 SHA 保存。不提交原始 ZIP、分钟缓存或生成的大型中间数据。

以下命令中的 ROOT 是新建的、检出审计源快照的复跑目录；OUT 是本验证目录（亦可新建输出子目录）。先备份 ROOT/experiments/R03/run01 和 run02 至 BASE（只读原表），不要直接覆盖 Git 工作树的原归档。触发复跑命令前确保相关原始 ZIP 都已通过清单比对。

```bash
python -m pip install -r requirements.txt
python "$OUT/fetch_frozen.py" "$ROOT" "$OUT/download_checks.csv"
cd "$ROOT"
python experiments/R03/run01/fetch.py
python experiments/R03/run01/aggregate.py
python experiments/R03/run01/run.py
python experiments/R03/run01/check.py
python experiments/R03/run02/collect.py
python experiments/R03/run02/repair.py
python experiments/R03/run02/replicate.py
python experiments/R03/run02/audit.py
python -m unittest discover -s tests
cd "$OUT"
python -m unittest -v test_independent
python independent.py "$ROOT" "$OUT"
python exact_continuity.py "$ROOT" "$OUT"
python compare.py "$BASE" "$ROOT" "$OUT"
python available_days.py "$OUT"
python robustness.py "$OUT" "$BASE"
```

独立脚本从原始 ZIP 重读，不导入原研究聚合、信号、匹配、结算或收益计算逻辑；用按顺序分组归约、独立日历、独立时钟、分格计数和配对日重采样。原代码复跑及独立程序在单独目录生成缓存。纠偏仅对应事先识别的规则语义，保留未纠偏结果。原主检验的收益是固定假设下单笔单位投入收益，无实盘账本。
