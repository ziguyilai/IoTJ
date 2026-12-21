# IoTJ v2.0 · V2 阶段 Z03 送审记录

[可编辑报告](IoTJ_v2_Z03_动态生成与真值核验.docx) · [在线阅读](IoTJ_v2_Z03_动态生成与真值核验.md) · [审核进度](02_实验矩阵与审核进度_Z03.xlsx) · [GitHub 证据快照](https://github.com/ziguyilai/IoTJ/tree/iotj-v2-v2-r01/reports/v2/V2/r01)

## 结论与请求

Z03 开发自检通过。请审核人在工作簿 I10 核对结果。状态表继承首轮，仅改动 G10 和 H10。Z04 至 Z07 未运行。无开发轨迹、训练、调参、正式样本或冻结改动。

- 运行批次为 IoTJ_v2_Z03_20261221_01，运行编号 Z03-r01。2026-12-21 07:55:35 至 07:55:37 UTC 为主程序的记录时间。没有测量部署时延。
- Stella 项目根目录为 R02_Research。代码位于 03_source/IoTJ_v2，分支 codex/v2-z03。相对 V1 最新报告版本 0d051ee，增加生成器、真值递推、独立路径枚举、分析入口和测试，扩展已有命令与清单。未替换原数据、模型或依赖锁。
- 原始表和日志位于 04_experiments/IoTJ_v2_Z03_20261221_01/evidence/V2，任务输出在其下的 Z03-r01。批次根含 recovery.log、bundle.log、code.bundle、recheck 和 from_manifest。表中证据路径均相对任务输出目录。送审 ZIP 中对应文件在“关键结果”目录。
- 源码 A 为 [a456b39693f1d3aa39a401f5c060224dfc52b465](https://github.com/ziguyilai/IoTJ/commit/a456b39693f1d3aa39a401f5c060224dfc52b465)，执行前 Git 工作区干净。证据 B 为 [cd12fee26da05db03209898b4fe2e4dc6767f7a2](https://github.com/ziguyilai/IoTJ/commit/cd12fee26da05db03209898b4fe2e4dc6767f7a2)。附注标签 iotj-v2-v2-r01 指向 B，仅覆盖 Z03。
- 环境为 Linux 6.8.0-149-generic，i7-13700KF 单线程，CPython 3.11.15，NumPy 2.2.6，pytest 8.4.2。软件测试 89 项全过，其中原 74 项、新增 15 项。所有数值均以合成 tick 为单位。无抽样区间。所有阶段验收以审核人填写为准。

## 核对清单

| 检查 | 实测与判据 | 证据 |
|---|---|---|
| 条件价格 | 平稳低高档 1.261875、1.814375，繁忙低高档 2.600625、3.398125。六个 q 各核对四个价格 | DP_TRUE/prices.csv |
| 两轮全枚举 | 每组 8,192 条正概率路径，32 个首轮可见事件。精确总质量为 1。同一延迟视图先汇总再最优化 | DP_TRUE/first_events.csv |
| 主要信息差 | β=0.5 的六个值分别为 0.0150859375、0、0.0091484375、0.0150859375、0.017349609375、0.015609375 | DP_TRUE/whole_shift.csv |
| 负对照 | β=0 时六个 q 的知情最优差均为 0 | acceptance.csv |
| 未知共同参数 | 仅知 q 属于 {0.25, 0.75} 时，两制度的最大保底节省都为 187983/64000，差为 0 | summary.json、whole_shift.csv 的 rule_C 列 |
| 独立算法 | 有理数联合路径枚举与反向递推逐事件核对。核验表含 24 项价格、6 项主差值、6 项负对照、1 项保底差，均满足 10⁻⁹ 容差，最大误差 0 | acceptance.csv |
| 生成器 | 以 q=0.75、β=0.5 将全部 8,192 个分支的分位点逐一送入实际生成器，核对类别、就绪时长、回传时长、计划、余额和整班加权等待。按首轮事件聚合为 32 行 | generator.csv |
| 信息隔离 | 保持已知规律表不变，仅改隐藏的 q、时长或尚未披露计划。D 当前动作不变，下一轮使用上一版计划。可见计划改变时 F 在构造例中改变动作。同一轨迹从相同初始额度独立更新 | views.csv、tests/v2/test_z03.py |
| 多线补充例 | 两线、三轮、沿用率 0.2 与 0.9，K=4、每轮至多 1 件。β 取 0、0.5、1。共 144 个状态，逐线卷积与有序请求 Bellman 递推一致。另验证拆开 D 的共同隐信号会导致反例偏差 | convolution.csv |
| 空目录重放 | GitHub 恢复 23 个清单条目，脚本和清单各重放一次。两次各有 11 个结果文件和索引逐字节一致 | recovery.log |

本表的主要信息差按 q = 0.25、0.5、0.7、0.75、0.7690625、0.8 排列。定义为延迟组等待减及时组等待，也等于及时组节省减延迟组节省。两轮只有一条线、一次机会。初始负载与计划均等概率，负载保持 0.85，计划沿用率 0。首轮类别受班前计划影响，第二轮类别由首轮计划影响。末轮新计划在路径中仍有两个取值，虽不再改变后续收益，完整枚举保留两者。路径数不能当作样本数。多线补充例属于构造测试，未加入 A11 目标值统计。

真值法已知分布。对合法输入的隐藏字段做扰动时固定真值表。若改变决策者已知的真实分布并重新建表，动作可以发生变化。信息隔离检查约束本次接口及测试，后续训练策略仍需另测。probe_streams.json 使用 profile 0、root 0 的接口测试键和固定分位点，未访问任何开发或正式根。

## 复现与版本

已使用 GitHub 独立克隆恢复并校验。第一次发布时私有仓库检查发现目标已公开，推送在上传前停止。用户明确授权维持公开并发布本轮代码和审核材料后，核验仓库 ID 和引用并完成推送。计算没有失败或重试，无未通过的数值项。原私有同步默认设置未改动。

在 Linux 空目录下，先有可用的锁定 Python 环境，将 PY 指向其绝对路径。若需安装，按 requirements.lock 选择包含对应 CPU 轮包的受信任来源。

```bash
set -euo pipefail
export PY=/path/to/locked-venv/bin/python
export DEST="$PWD/results"
git clone --branch iotj-v2-v2-r01 https://github.com/ziguyilai/IoTJ.git code
cd code
git fsck --full --strict
test "$(git rev-parse HEAD)" = cd12fee26da05db03209898b4fe2e4dc6767f7a2
(cd reports/v2/V2/r01 && sha256sum -c SHA256SUMS.txt)
git switch --detach a456b39693f1d3aa39a401f5c060224dfc52b465
bash src/delivery/v2/replay_z03.sh
git show iotj-v2-v2-r01:reports/v2/V2/r01/Z03-r01/files.csv | cmp - "$DEST/Z03-r01/files.csv"
```

配置、实际参数、依赖和各表摘要见 run_manifest.json、resolved.json、files.csv。每次运行须使用新目录，清单本身的时间戳随运行改变。所有策略输入均使用可见字段副本。Z03 的真值表仅为小规模解析对照，不能据此断言大规模训练性能、实地等待改善或深度方法优势。

## 审核人填写

结论、时间、需补证项目和允许推进的任务待审核人填写。

