# MoE fork 改造路线

记录一下逐专家分档量化要动的文件和顺序，方便后面接着做。

## 一、同类项目的位置

| 项目 | 做法 | 与这里的区别 |
| --- | --- | --- |
| APEX (`localai-org/apex-quant`) | 按张量角色 + 层分档 | 不改 llama.cpp，纯 `--tensor-type-file`，不是逐专家 |
| MFQ (`Tylogi/MFQ`) | 逐专家 x 逐投影 | 自有 `.mfq` 格式加 CUDA/Metal 内核，非 GGUF |
| `ik_llama.cpp` | 张量级正则 fork | 逐层正则化，不看激活统计 |
| MoEGraded (`E-stick`) | 真·逐专家 | 脚本塞在模型卡里，锁死在一个 llama.cpp commit，没做成工具链 |

空着的部分是「激活统计 → 自动分档 → 拆张量 → 重打包 GGUF → 上游 patch」
这条流水线，没人做成通用工具。要补的就是它。

## 二、思路：只动规则层，不动内核层

MoEGraded 那个 patch 改的不是量化内核，而是量化器的输入接口，让量化器接受
「每层每专家指定一种张量类型」的规则表。所以工作量集中在脚本层，内核层只要
最小适配。

```
原流程: expert_global_ranking.json -> 手动挑层 -> rules_B4_mid.txt -> quant_B4.bat
新流程: expert_global_ranking.json -> auto_grade.py -> graded_rules.txt -> quant_graded.bat
```

## 三、按文件列改动

### `tools/auto_grade.py`（自动分档，已建骨架）

输入 `expert_global_ranking.json`（用 `rel` 字段），输出 `graded_rules.txt`。

分档口径：

- 热专家：全局排名前 25%，对应 Q3_K
- 温专家：中间段，对应 IQ2_XXS
- 冷专家：全局排名后 50%（`rel > 0.5`），对应 IQ1_M
- PLE 固定 Q3_K，保持性能基线

输出结构对齐现有 `rules_B4_mid.txt`，可以直接替换。

### `graded_rules.txt`

保留原有 124 行结构（1 条 PLE 加 41 层 x 3 张量），只把分层依据从人工挑选换成
脚本输出。

### `tools/quant_graded.bat`

复用 `quant_B4.bat` 的框架，参数改成：

```bat
--pure --allow-requantize --imatrix --tensor-type-file tools/graded_rules.txt
```

再加一步 dry-run，先把各层的目标张量类型打出来核对。

### `tools/check_graded.py`（可选）

校验 rules 是否覆盖全部 41 层，防止漏行。

## 四、脚本分工

| 脚本 | 职责 | 依赖 |
| --- | --- | --- |
| `auto_grade.py` | 读 ranking、算冷热、出 rules | json |
| `quant_graded.bat` | 调用 llama-quantize.exe | PATH |
| `check_graded.py` | 验证 rules 覆盖 41 层 | json |

## 五、已知风险点

1. 内存：量化峰值 5 到 8 GB，测试机的物理空闲只有 1 GB 左右，必须等训练进程
   退出之后再跑。
2. llama.cpp 版本：`--tensor-type-file` 的稳定性要按版本确认，b12189 已知可用。
3. blk.40：热度数据只覆盖 0 到 39 层，blk.40 没有数据，先归温档，脚本里显式处理。
4. `per_layer_token_embd.weight` 的 ncols 是 128，低于 K-quant 的要求，最低只能
   Q4_0，属固定成本，没法再压。

## 六、后续

1. 补完 `auto_grade.py` 的逐层专家映射，在真实模型上核对输出。
2. 补 `quant_graded.bat` 和 dry-run。
3. 跑通之后把体积和 PPL 记进 README。
