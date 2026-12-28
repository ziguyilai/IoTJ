# V32 冻结开发实验

V32 取自同一份 configs/v3/dev.json，开发种子 28122027，四场景各 100 个独立历史重复。每个重复的同一策略共享历史和未来输入。每次仍为每类 100 条历史、未来评价 10,000 轮。冻结的风险计算、信息接口和选取策略沿用审核通过的 V31 版本。每个重复是统计单位。

```bash
# 从干净的执行提交运行。PY 指向 V30 锁定的 Python 3.13.9 环境。
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -m unittest discover -s tests/v3 -v
"$PY" -B -m delivery.v3.v32 validate --config configs/v3/dev.json
"$PY" -B -m delivery.v3.v32 run --stage V32 --config configs/v3/dev.json --out "$RESULT" --workers 4
"$PY" -B -m delivery.v3.v32 summarize --run "$RESULT"
"$PY" -B tools/v32/audit.py "$RESULT" "$HANDOFF/reference/pilot/run.py"
```

独立审核器的第二个参数要求原参考生成器。新小试的结果完全由项目生成器重建。逐批轨迹保存查询、同批返回、区间、所选集合、实际风险、数学最小风险和停查阈值。上一批查询和回执可以从相邻行恢复。内部类别从 0 计数，runs.csv 展示从 1 计数。时间戳与计时不参与逐字节复现校验。

A_END 与 E_LATE 的等待比较固定为 120 条。历史证书阈值固定为 0.10 秒作为主要比较，其余阈值为 0.05 和 0.20 秒。控制方法、所有配置点及压力场景完整保留。配对 t 区间按每个对照分别计算，未调整多重比较，用于开发诊断。正差代表 A_END 成本或等待上升。

## 报告图表

用 Matplotlib 3.10.9 生成三张图，分别显示各阈值下的查询条数、各额度下的未来等待，以及两项主要设置的配对差和区间。

```bash
python tools/v32/plot_summary.py docs/v3/V32/summary.csv docs/v3/V32/contrasts.csv docs/v3/V32/figures
```

完整生成结果见 [V32-r01 Release](https://github.com/ziguyilai/IoTJ/releases/tag/iotj-v3-v32-r01)。ZIP SHA-256 为 6139f54a45c6ea2a3e031ddca8d69569dfd8279f2be258bbd82c3f6864fc28c4。
V32 GitHub backup restored in a new directory. The ZIP and 17 indexed members match, as do the decompressed trace checksums. Recovered source and configuration were validated, and summaries and contrasts were regenerated from archived per-trial rows.
