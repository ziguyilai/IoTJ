# V2 · Z03 动态生成与真值核验

本次证据标签仅覆盖 Z03。analytical profile，2026-12-21，Stella CPU。开发自检通过，审核待填。Z04 至 Z07 尚未执行。未生成开发或正式轨迹。固定分位点用来穿过生成分支，探针 key 中 profile 和 root 均取 0，不属于配置中的实验根。

从 Z03-r01/summary.json、acceptance.csv、DP_TRUE/whole_shift.csv 和 DP_TRUE/prices.csv 开始。first_events.csv 是每组 32 个首轮事件的精确分数表。generator.csv 对应 0.75 配对参数的生成器条件均值。views.csv 是信息隔离探针。convolution.csv 是两线三轮补充例。核对方法、解读和恢复结果见后续送审报告。

独立源码版本见 source_commit.txt。Python 3.11.15，按 requirements.lock 安装。检出源码 A 后，在仓库根目录运行以下命令，脚本在证据提交 B 的本目录中。

    PY=/path/to/python DEST=/path/to/fresh bash src/delivery/v2/replay_z03.sh

执行时所有版本、模板和旧测试的原始文件均保留。baseline.log 是新增 Z03 前的 74 项测试，pytest.log 为新增后 89 项，均退出 0。replay.sh 及 CLI 实测退出 0，首次运行即通过。source.patch 由 V1 报告归档提交至本次源码生成。SHA256SUMS.txt 不含清单自身。未调整训练参数或冻结状态。
