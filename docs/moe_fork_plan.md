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

## 六、实测数据

数据源 `results/v5/raw/expert_counts_by_layer.json`，Qwen4-35B-A3B-MoE。
40 层有激活统计（blk.0 到 blk.39），每层 256 个专家，三个投影的行和相加后
按层归一化，再按降序求累计占比。

| 指标 | 最小 | 中位 | 最大 |
| --- | --- | --- | --- |
| 有激活的专家数（每层 256 个） | 233 | 245 | 255 |
| 前 25% 专家占总激活 | 52.8% | 67.2% | 81.2% |
| 前 50% 专家占总激活 | 79.5% | 89.4% | 95.2% |
| 前 75% 专家占总激活 | 94.9% | 98.5% | 99.5% |
| 归一化熵 | 0.804 | 0.887 | 0.944 |
| 变异系数 | 0.84 | 1.40 | 2.14 |

从这张表能直接读出四件事：

1. 几乎每个专家都会被激活。最少的一层也有 233 个非零专家，中位 245 个，
   占满 256 的九成五以上。所以这里的稀疏是权重不均，不是有专家完全不用。
   排后面的专家不是死的，压它们的精度是拿权重换体积，不是删掉没用的东西。
2. 后 50% 的专家只承担 4.8% 到 20.5% 的激活，中位 10.6%。这是把冷档压到
   IQ1_M 的核心依据：一半的参数只换来一成左右的流量。
3. 层间差异很大。blk.3 的前 25% 就吃掉 75.9% 的激活，blk.0 只有 54.3%，
   变异系数从 0.84 拉到 2.14。全局统一排名会牺牲掉这些层的细粒度，
   逐层分档（`--counts-by-layer`）才是正解，全局模式只当兜底。
4. blk.40 没有激活数据，脚本里回退到全局排名，归在温档，交给
   `check_graded.py` 在跑量化前确认覆盖完整。

按默认 25 / 25 / 50 切，40 层加 blk.40 一共出 31488 行规则，热 2624、
温 2624、冷 5248，`check_graded.py` 报告全覆盖。

## 七、后续

1. 逐层专家映射已接入，`--counts-by-layer` 用 40 层真实激活数据跑通，输出
   31488 行，`check_graded.py` 报全覆盖。
2. `quant_graded.bat` 已建，dry-run 那一步还没加。量化器有 `--dry-run` 能先
   算体积，等训练进程退出、内存腾出来再补上并核对。
3. 量化跑通之后把体积和 PPL 记进 README。现在 README 里只有激活分布，没有
   量化后的实测结果，这一块空着就是没验证过，别当成结论。
