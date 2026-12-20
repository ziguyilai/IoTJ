# IoTJ v2.0 首轮送审　V0 与 V1

**开发自检通过，正式审核待填写。** 2026-12-20 在 Stella CPU 复核 Z00、Z01、Z02。对同一逐件目标，旧三候选在允许两件的 234 组网格中漏解 20 组，新求解器为 0 组。原 E02 限时记录的 436 条漏解全部复现。请审核人核对逐动作穷举、并列集、六份冻结输出及可恢复性，再决定后续动态场景工作。

[手机阅读报告](IoTJ_v2_首轮复核_Z00-Z02.md)　[Word](IoTJ_v2_首轮复核_Z00-Z02.docx)　[进度表](02_实验矩阵与审核进度_首轮.xlsx)

## 1　环境、数据和改动

- 工作批次 IoTJ_v2_20261220_r01，开发分支 codex/v2-exact。Stella 的 R02_Research 下新克隆 03_source/IoTJ_v2，原 03_source/IoTJ_delivery 仍在 S3。原程序、依赖锁、旧配置、旧样例和旧测试保持原样。新增内容位于 src/delivery/v2、configs/v2、fixtures/v2、templates/v2、tests/v2 和 reports/v2。
- Linux 6.8.0-149-generic，CPU 单线程，CPython 3.11.15、uv 0.11.18、NumPy 2.2.6、torch 2.8.0+cpu、pytest 8.4.2。仅旧归档和解析例，无采集、无训练、无调参、无新评价样本。旧权重按原验证集入选记录读取。外生轨迹每根 256 班，共两个旧根。不能把各方法复用的班次叠加为独立样本。
- 旧版核对对象是运行源码 e8fbc92b180dac1bb14bbd813a4d19a49ea4f7c1 对应的 S3 归档 2c082a3e0a0ff969967a9813ed811c6dfb082ecd。保留两版 E01，网格对照只用修正后的 IoTJ_E01_20261220_02。
- 标签指向证据提交 B。清单只登记执行时干净工作区的源码 A。V0 修订时 V1 初版源码已存在，Z00 只调用独立恢复的 S3 程序。两轮 ZIP 中分别附 source.patch、requirements.lock 和 commits.txt。V1 的 source.patch 从 V0 首次通过的证据版本 05ff52b 起算，含公共修复。历史初版和失败输出未覆盖。

| 任务 | 提交与标签 |
|---|---|
| Z00-r03 源码 A | `9af59282017f0c997b118c810e59fc9a2b06cb38` |
| V0 证据 B | `51625f0df5981c5edf0b1712c8e6609a68dbb557` |
| V0 标签 | [iotj-v2-v0-r03](https://github.com/ziguyilai/IoTJ/tree/iotj-v2-v0-r03) |
| Z01-r02、Z02-r02 源码 A | `b0bec8e40b99358e29bee5771afd9ece50ffe7f7` |
| V1 证据 B | `9fdac6a4c87d6de552bee6bff2343d0278a73c6c` |
| V1 标签 | [iotj-v2-v1-r02](https://github.com/ziguyilai/IoTJ/tree/iotj-v2-v1-r02) |

## 2　逐项验收

表中“通过”仅表示程序自检满足交接包条件。证据路径相对于各阶段 ZIP 解压根目录，工作簿 G/H 已填，I 列仍为待审核。

| 条目 | 预期和实际 | 证据 |
|---|---|---|
| Z00 | 24 个交接条目、784 个旧归档文件、5 个附注标签、15 个依赖、55 个旧测试均核对通过。旧代码差分为空，前后工作区干净 | V0/package.log，V0/Z00-r03 下的 head.txt、refs.txt、fsck.log、source-diff.log、legacy-validate.log、collect.log、legacy-pytest.log |
| Z01 逐件 | 1,452 个实例、5,160 个动作。三候选漏解 20/234，新方法 0/234。全网格精确漏解 0/1,452 | V1/Z01-r02/ITEM/cases.csv |
| Z01 分组 | 4,584 个相容划分实例、17,262 个动作。含同区间但不同组的划分，分组假设与逐件目标分开 | V1/Z01-r02/GROUP/cases.csv |
| Z01 逐动作 | 再加 99 条算例动作，共 22,521 条。与独立参考的端点及最坏评分最大误差 0，容差 10⁻⁹。非法动作、最优集合、挑战者及平局处理错误均为 0 | V1/Z01-r02/scores.csv、BRUTE/scores.csv |
| A01 | 原动作空集，原值 2。取 1 或 2 均为 1.4，按编号选 1，组间次优差 0.6 通过 | V1/Z01-r02/fixtures.csv |
| A02 | 共享组取 1 时为 0，逐件独立为 2 通过 | 同上 |
| A03、A04 | 零额度、有额度的空列表均返回空集及零后悔，均通过 | 同上 |
| A09、A10 | 共同 q 的端点内积分别为 (0.8, 1.2) 和 (2, 2)，最大值 1.2 与 2。A10 分别取端点会得到 2.2，均通过 | 同上 |
| A15、A16 | 末轮同分取 [1,2]，非末轮同分取空集，均通过 | 同上 |
| Z02 差分 | 436 条键全部对齐，缺失、多出、超差各 0。最大数值差 8.88×10⁻¹⁶ | V1/Z02-r02 下的 misses.csv、missing.csv、unexpected.csv、value_diff.csv 和 denominators.csv |
| Z02 冻结网络 | 6/6 哈希相符，双头曲线 4,096 次最大误差 0，容差 10⁻⁵。两种 PPO 共 8,192 次有序提议差异 0 | V1/Z02-r02/replay.csv 及 方法/根/predictions.csv |
| 恢复 | 两个版本均从笔记本副本回传，复核完整包和清单、Git 对象、标签及检出版本。恢复脚本和清单命令分别重放，1 + 25 个数据文件逐字节相同 | 标签对应的 recovery.log、manifest-check.log 及 reproduction.log |

BRUTE 独立枚举真实子集和收益顶点，固定价格端点求净收益差。求解器按件数向量双枚举，按输入二进制数的公共尺度进行整数比较。挑战者并列先少取、再按编号，端点相同取下端。原网格各例 ID 与配置的排列同 E01。Z01 不读运行真值。A09、A10 只做理论算例。A05 等其他 9 个样例未在本轮执行。

Z02 将历史请求依原 ID 排列，用每轮原余额和 原限时模式下的 执行动作。逐件独立评分共 105,764 个动作，顶点枚举与计数求解最大差 1.78×10⁻¹⁵。全部 12,288 个方法时隙的严格最优集与容差最优集相同。源程序先写完 misses.csv 再读补审表差分。交接自检预先核查过记录数和键，开发者知道预计数值并查看过表头及样例，不能作为盲测或独立泛化证据。

| 方法 | 1103 | 2207 | 合计 |
|---|---|---|---|
| ROLL | 121/1,599 | 121/1,634 | 242/3,233 |
| TAB | 58/1,677 | 55/1,704 | 113/3,381 |
| GUIDED | 35/1,659 | 46/1,677 | 81/3,336 |

各格分子是原动作最坏后悔比全局最优值高出超过 10⁻⁹ 的记录数，分母是可取时隙数。三方法各根原日志均无超时。GUIDED 的 61 次空集、20 次取两件都漏掉了取一件。种子 1103 第 13 班第 7 轮的差值约 0.631266 个模拟时间单位。这个差值回答固定状态下的局部问题，无法推算整班等待变化。原有区间漏覆和策略退化问题未在本轮解决。

## 3　失败、修订及证据路径

1. 首次离线安装只命中首个索引中的 filelock，无 4.7.0。改用两个已缓存的受信来源离线精确匹配，仍按旧 requirements.lock 校验。记录见 V0/environment.log 和 install-02.log。
2. Z00-r01 在 f55aad88d98daa009d79e30d1509c21309ec3c75 因 typing_extensions 和 typing-extensions 拼写不同误报。r02 规范包名，版本仍须完全相同。失败日志在 iotj-v2-v0-r02.zip 内 V0/Z00-r01.log。r02 的提交 A 为 fd60f863e64c93de4596c911762b2fc3dcc508ae，B 为 05ff52b872655b6321cbe43310714b97466b67a3。
3. Z00-r02、Z01-r01 和 Z02-r01 清单的路径变量误写为 +key+，原脚本、评分和网络重放不受影响。V1 初版源码为 54c2245a3bb9aa7c92a10471befdc99df16d81c6。修复后使用 Z00-r03、Z01-r02、Z02-r02，未覆盖旧记录。无未解决的数值或有序动作差异。
4. Stella 结果根目录为 R02_Research/04_experiments/IoTJ_v2_20261220_r01。其下 evidence/V0 为早期 Z00，evidence/V0fix/V0 为 Z00-r03，evidence/V1 为两次 V1。各任务的 run_manifest.json、resolved.json、files.csv 提供版本、执行命令、输入及输出摘要。V1 的 run-02.log、tests-02.log 记录软件测试与复核输出。外部复现实测日志在 review/reproduction.log，原版保留服务器路径。
5. 本地送审目录包含独立证据 ZIP。GitHub 只保留源码、测试、报告、进度表、轻量清单和日志。完整运行、逐样本表、旧模型和原始轨迹未推送。旧数据及六份权重由原交接包提供，不复制到本轮证据包。

## 4　从空目录重放

使用 Linux、原始 v2.0 交接目录和已按 requirements.lock 安装的 Python 3.11.15。将三个环境变量设为绝对路径，WORK 须为未创建的目录。当前目录需含本轮送审压缩包解压后的脚本、V0 r03 与 V1 r02 的 ZIP 和同名 .sha256。完整重放在 Stella 通过，脚本不需要联网。单独的 GitHub 源码副本不包含这些外部证据。

```bash
K=/path/to/IoTJ_v2 PY=/path/to/venv/bin/python WORK=/path/to/new-run bash reproduce.sh
```

| 输入或输出 | SHA-256 |
|---|---|
| 旧 S3 ZIP | `dde3b80bb0246decb30c3955f5f1f65f016fa4b108a17caa2bd985a4e4912606` |
| 协议 | `2b339526de379d153d2b43420c73e90951c52fa7f2bbbdb2a7f16ccd400e815d` |
| 矩阵 | `827a5b33b71264fbd4297d48e411377a7e7f64ac14a1159b2cb5f9201910ce4f` |
| 锁文件 | `971d0729481ae49b1d2b2920a636ab176ff8175df68fed65526afdc781413178` |
| 验收算例 | `0051ba1fed72eced5cd975a0903712c81ebd70723aa0ea73c3ffdcbdf4508b64` |
| 原补审表 | `e8a5fff98826b0a641a703b7cdc1e15f40a5aebc234c7a437676ce42292d7ff0` |
| Z01 scores.csv | `d7d8945aa8ffde69256993d66f8d0216604b9e40d0c23c9424d3fd79fb333dd8` |
| Z02 misses.csv | `b29ae810a73516314576a3b31fd85d246f06e74c9da8b3e7f1412bf312fd8bb1` |

## 5　审核人填写

审核意见、补证项目、允许推进的阶段与结论时间待审核人填写。V2 阶段及以后未启动，冻结状态未改变。

