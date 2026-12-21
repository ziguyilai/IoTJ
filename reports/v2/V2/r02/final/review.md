# V2 第 02 轮送审　Z04 规划和动作回放

## 结论与请求

Z04 开发集已执行，待审核，未验收。请核查计数与有序递推的一致性、F/D 信息时序、选择器独立余额和覆盖分母。Z03 的解析结果保持冻结。本轮只在原生成器之上新增开发轨迹、规划、回放与统计，没有修改研究方向或接入 Z05 网络。没有新权重、训练轮次或校准误差界。实验执行无失败重试。r01 对应 Z03，r02 是首次 Z04。

基础档及时组、限时、分组精确的 BASE 减 TAB_LINE 为 0.060546875 tick/班，探索性 95% 区间为 −0.0234375 至 0.140625。开发结果不足以断言分线规划稳定获益。三候选漏解与等待的关系会随轨迹变化。ROLL4 实际读价覆盖 3054/5817。事后按轮拆分，前四轮 1147/3910，未覆盖的区间全部偏低，后四轮 1907/1907。请保留这项负结果。逐轮分解见 window_audit.csv，脚本为 check_window.py。该分解没有改变预设比较。

## 版本和环境

- 运行 IoTJ_v2_Z04_20261221_01，Z04-r02，2026-12-21（北京时间），dev。种子 7013、7043，β=0.5 和 0，F 及时与 D 延迟。协议仍为设计态，未访问正式样本。
- 分支 codex/v2-z04，运行前工作区干净。源码 A 为 `33c21c765e2d3b6369d0b3389a3d9443ef3d8df0`。
- 证据 B 为 `c26d003d39220f27b0c7cb2e88de8233b4cfd434`。附注标签 `iotj-v2-v2-r02` 指向 B。报告与异盘复核附在后续提交。
- Git 小表目录为 reports/v2/V2/r02，其中 final 保存报告、复跑和事后检查。便携送审包中各表位于“关键结果”。原始证据压缩包内以 V2 为根，原始运行目录是 V2/Z04-r02。按 metrics.csv 的 path 连接 requests.csv、slots.csv、shifts.csv，适用时还包括 decisions.csv 和 coverage.csv。按场景、种子、制度进入规划目录读取 fitted.json 和各规划表。用 traces.csv 核对班号和散列，streams.json 查看随机流。
- Stella CPU，Python 3.11.15、NumPy 2.2.6、pytest 8.4.2。原始运行用时 71.72 秒。复跑用同一锁定环境，独立检出 A 并重设 PYTHONPATH。未在笔记本上运行实验。

| 文件 | SHA-256 |
|---|---|
| Z04-r02/resolved.json | 3767f5536f69f8be2a644e5382357272029ee83c0e0751390310a548b9ccf1a7 |
| requirements.lock | 971d0729481ae49b1d2b2920a636ab176ff8175df68fed65526afdc781413178 |
| src/delivery/v2/contrasts.py | 7436fbcd45310329815acd167a94b1d5d7dc9c1ac738960a5106dfe88149fb1c |
| Z04-r02/files.csv | 52b6e5d0d5d12f27a7f7220b46338e6c9f5e9a89a37416a913719021292492f2 |
| Z04-r02/run_manifest.json | ebb397b0bbae2c3ccbfff7675f08211d0fb9d106e95b3015a4eb56592742e95f |

## 实现口径与逐项自检

每轮 4 件，每班 8 轮，单轮至多取 2 件，班内至多 6 件。时长上限 10，m=1，q=0.75，负载保持概率 0.85，分线沿用率依次为 0.2、0.4、0.7、0.9。每根每档 512 班训练、128 班验证、256 班校准、256 班评价。验证只取开头 50 轮预热，未使用校准集。两档复用随机数。每个训练池全配对 16,384 件，按负载和类别求区间，沿用 delivery.bounds.estimate。F 与 D 分别估计同班相邻转移，按允许看到的计划条件化，D 对新计划求和。真值仅参与事后评价。BASE 忽略计划。ROLL4 最多含本轮四轮。PASS、NOW 和 STATIC 每个只执行默认规则。其余三法各用三个选择器。限时超过 50 ms 则执行空集。不限时从初始额度重新回放。

| 检查 | 判据和结果 | 证据 |
|---|---|---|
| 代码 | 原有 89 项通过，增加后 98 项通过 | baseline.log、tests-01.log |
| 计数与有序枚举 | 24 张表 38,400 个值，最大绝对差 3.37508×10⁻¹⁴ ≤ 10⁻⁹，通过 | plans.csv |
| 独立余额、结算 | 192 组全部完成，49,152 班次、393,216 轮、1,572,864 件。非法、超时和逐班模式差异均为 0，通过 | audit.json、mode_differences.csv |
| 选择器 | 旧三候选对照逐件目标，基础档 F 分线限时漏解 190/3235。独立回放通过，旧规则有漏解 | aggregate.csv、decisions.csv |
| 价格 | 上述场景分组精确，三法各覆盖结构零 6144/6144。正值覆盖 BASE 18409/18432、TAB_LINE 18432/18432、ROLL4 9524/18432。实际读价分别为 6219/6223、6235/6235、3054/5817 | coverage_summary.csv |
| 配对 | 248 行逐根差，每行 256 班，缺失、重复皆零。按根再按班重抽 2000 次，种子 78011，百分位区间 | paired.csv、resampling.json、contrasts.csv |

覆盖参考为已知分布的全程均值动态规划，按评价访问次数加权。实际读价可含结构零。经验区间未做校准，无覆盖保证。未设正式主效应或等效界限。固定三候选后的精确评分复核在计时外进行。分组评分的最优性不能直接推导出实际等待优势。

## 从独立副本重放

授权笔记本副本 iotj-v2-v2-r02.zip 的 SHA-256 为 `92f75ebb512e6646910e873e9f180f38857c80acd0e3a58d8936c1ab84652cfb`。回传 Stella 后逐字节相同，1,157 个索引项通过校验，Git 完整性、标签及版本通过核对。恢复后的测试 98 项通过。复跑逐字节一致 756 个文件，另核对所有轮次及非计时指标。耗时、峰值内存和重新生成的文件索引不要求一致，其余未见差异。详见 recovery.log。

在 Stella 上将证据包解压到空目录，令 RESTORE 指向解压根，PY 指向锁定环境的 Python，WORK 指向新的空工作目录。以下命令均从上述绝对路径读取。复核脚本 compare_z04.py 和 check_window.py 位于送审材料中。

```bash
set -euo pipefail
export PY
(cd "$RESTORE/V2" && sha256sum --quiet -c SHA256SUMS.txt)
git clone --no-checkout "$RESTORE/code.bundle" "$WORK/source"
cd "$WORK/source"
git fsck --full --strict
test "$(git rev-parse 'iotj-v2-v2-r02^{commit}')" = "c26d003d39220f27b0c7cb2e88de8233b4cfd434"
git switch --detach 33c21c765e2d3b6369d0b3389a3d9443ef3d8df0
export DEST="$WORK/replay" PYTHONPATH="$PWD/src"
bash "$RESTORE/V2/replay.sh"
"$PY" "$RESTORE/V2/audit_z04.py" "$DEST/Z04-r02" "$WORK/audit"
"$PY" "$REVIEW/compare_z04.py" "$RESTORE/V2/Z04-r02" "$DEST/Z04-r02"
Y="$DEST" W="$WORK" "$PY" "$REVIEW/check_window.py"
```

REVIEW 指向含两份复核脚本的绝对目录。GitHub 只保存代码、可公开小表与审核材料。包含原始表和 Git bundle 的压缩包单独保存。

## 审核人填写

审核意见、补证要求、可推进阶段和结论时间待填写。工作簿只更新 Z04 完成状态和证据位置。