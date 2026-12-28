# V30 基准复现

使用 IoTJ V3.0 交接包的参考程序，基准提交为 eca2083abecc968ed5edd8044304c785c6c5765e。原包 SHA-256 为 5a65221332a4309a6a824cef5a7f9532589b0d59a1d75126ec375170b8d7c87b。原包与生成结果属于独立证据归档。七份数表由随包程序在全新目录生成。

```bash
# 在干净的 V30 源码检出根目录执行。
export V30_UV=/absolute/path/to/uv
export V30_CPYTHON=/absolute/path/to/python3.13
bash tools/v30/make_env.sh /absolute/path/to/new-venv
export V30_PYTHON=/absolute/path/to/new-venv/bin/python
bash tools/v30/replay.sh /absolute/path/to/unpacked-handoff /absolute/path/to/new-output
```

安装只使用 CPython 3.13.9、NumPy 2.3.5 和 SciPy 1.16.3，依赖安装受哈希锁约束。锁文件在 configs/v3/v30/requirements.lock。参考程序的固定种子、参数及出表顺序沿用原包。独立比较检查表头、行数和顺序、主键、所有离散列及有限的数值值。连续数值误差上限为 1e-9。检查输出为 comparison.json，参考及补充核验日志为 reference.log 和 replay.log。

V30 仅复现参考结果。配置中 V31 和 V32 字段随交接材料归档。
