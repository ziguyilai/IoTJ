# V31 开发小试

从审核通过的 V30 继续。严格证书核对用真实选中集合的后悔值，历史、未来和模拟耗时各自记录。V31 只允许开发种子 28122026 的重复 0 至 4。

## 修订口径

- 每个集合的真实 R(S) 取全部挑战者的真实最大分数。数学 R* 取所有 R(S) 的真实最小值。两者分列。动作在距数学最优值不超过 1e-10 的集合中按类别元组的字典序选。Q 在距真实最大值不超过 1e-10 的集合中按同样规则选，日志另存被选挑战的分数。停查使用实际 R(S) 的未舍入值，比较时不得加容差。
- W 与 A 的宽度并列均先选已查次数少者，再选类别号小者。LATE 取 (B 升序，ID 升序) 已排序列表尾部五条。SYM 先最早后最晚，在每类内按既有查询次数延续交替。END 的六项未来区间宽度只用于当批选择，近似并列取早端条数小者。
- 查询策略只读取不可变的快照、已知回执和固定随机排列。评价器在整条查询路径生成后接受真实历史及未来数据。编号只依赖类和公开 B 排序秩，未编码原始匹配行。成本以条数计。FULL 直接从完整历史形成参照，查询成本标 600 条，未计批次及计时。
- CSV 中类别编号使用 1 起始。JSONL 轨迹类及集合使用 Python 的 0 起始编号。每行是当前状态和随后提议的查询，最后一行没有下一批。输入索引用 seed、场景、重复号及 D、B 内容摘要重建输入，不保存冗余时间戳拷贝。
- 计时为本机单次决策区间的经过时间，含快照、评分、选批及模拟回执的本地状态更新，排除生成、评价、写盘及通信。E_RANDOM 在固定预算点还计算 R_CV 参照，相关开销计入该行。没有测量真实字节、网络时延或现场等待。
- V31 的配对区间只用五个开发重复，用于检查数据流程。V32 使用新开发种子另行验证。历史 0.10 秒证书对照完整历史表，未来等待按独立未来模拟汇总。

## 运行

在干净的源码提交检出根目录设置 `PYTHONPATH="$PWD/src"`。解释器用 Stella 上 V30 记录的 CPython 3.13.9、NumPy 2.3.5、SciPy 1.16.3。可用 tools/v30/make_env.sh 在新环境安装，V30_WHEEL_DIR 指向哈希验证的本地安装包。测试使用 Python 标准库 unittest。

```bash
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" -B -m unittest discover -s tests/v3 -v
"$PY" -B -m delivery.v3.cli validate --config configs/v3/dev.json
"$PY" -B -m delivery.v3.cli run --stage V31 --config configs/v3/dev.json --out "$RESULT"
"$PY" -B -m delivery.v3.cli summarize --run "$RESULT"
"$PY" -B tools/v31/audit.py "$RESULT" "$HANDOFF/reference/pilot/run.py"
```
