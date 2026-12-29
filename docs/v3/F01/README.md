# F01 正式合成评价

已批准方案以 `configs/v3/f01.json` 和 [登记协议](协议.md) 为准。V31 的策略、V32 的生成器和开发配置沿用原文件。代码通过标签 `iotj-v3-f01-frozen` 冻结。执行前检出该标签，设置 `PY` 为已锁定 Python 3.13.9 环境中的解释器，环境依赖见 `configs/v3/v30/requirements.lock`。

```bash
git switch --detach iotj-v3-f01-replay-r02
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -m unittest discover -s tests/v3 -v
"$PY" -B -m delivery.v3.f01 run --config configs/v3/f01.json --dev-config configs/v3/dev.json --out "$RESULT"
"$PY" -B -m delivery.v3.f01 summarize --run "$RESULT"
```

决策见 verdict.json 与 primary_gates.csv，附 paired.csv 中的每次配对以及 examples.csv 中的查询增减和等待退化样例。stage F01 的数据用于当前合成评价。真实通信字节与工业现场阈值仍待实测。

首轮计算完成后，JSON 写出未能处理 NumPy 布尔类型的累计值，分析中止。保留首轮逐次结果和轨迹。r02 只调整判定值的序列化与执行标签查询，继续核对冻结标签下的原配置字节。两轮使用同一正式种子和全部预定重复。

## 正式评价交付

四项预设判定全部通过。报告为 [Markdown](F01_正式合成评价报告.md) 和 [可编辑 Word](F01_正式合成评价报告.docx)。[F01 Release](https://github.com/ziguyilai/IoTJ/releases/tag/iotj-v3-f01-r01) 含 87,000 行逐次数据与 847,000 行逐批轨迹。Stella 已从 GitHub 恢复并校验归档、Git 标签和原始轨迹。协议、结论和场景退化保存在公开成果中。

图表用 Matplotlib 3.10.9 绘制。复现命令如下。

```bash
python tools/f01/plot_formal.py docs/v3/F01 docs/v3/F01/figures
```
