# 保险理赔可验证推理 — GRPO 训练项目

## 一句话概括

用 **GRPO + 程序化验证器** 替代 RLHF 中的人工标注奖励模型，训练大模型在保险理赔场景下做精确的多步数值推理。核心指标是 L3（多保单协调计算）的约束满足率，SFT 基线 ~65%，GRPO 目标 ~88%。

## 为什么做这个

RLHF/DPO 依赖人工偏好标注，成本高、不可规模化。但在**有客观正确答案**的领域（理赔计算、保费估算、多保单协调），可以用**程序化验证器**作为 GRPO 的奖励信号，实现完全自动化的对齐训练。

## 项目结构

```
rlvr-project/
├── scripts/
│   ├── generate_problems.py    # 题目生成器：L1/L2/L3 三类，自动算答案
│   └── evaluate.py             # 评估脚本：SFT vs GRPO 对比
├── verifier/
│   ├── __init__.py
│   └── rules.py                # 通用验证器：零 case-specific 逻辑
├── train/
│   ├── sft_train.py            # SFT 监督微调
│   └── grpo_train.py           # GRPO 强化学习训练
├── data/                       # 生成的数据集
│   ├── all_problems.json       # 完整数据集（600题）
│   ├── sft_data.json           # SFT 格式
│   └── grpo_data.json          # GRPO 格式
├── outputs/                    # 训练产出
│   ├── sft/
│   └── grpo/
├── examples.md                 # 各难度实例
└── README.md
```

## 快速开始

### 1. 生成数据

```bash
python scripts/generate_problems.py --l1 200 --l2 200 --l3 200
```

产出 `data/` 目录下的三个 JSON 文件。600 道题，零人工成本。

### 2. SFT 训练

```bash
python train/sft_train.py \
    --model unsloth/Qwen3-8B \
    --data data/sft_data.json \
    --epochs 3 \
    --output outputs/sft
```

单卡 RTX 5090 32GB，预计 2-3 小时。

### 3. GRPO 训练

```bash
python train/grpo_train.py \
    --model unsloth/Qwen3-8B \
    --sft_checkpoint outputs/sft/lora_adapter \
    --data data/grpo_data.json \
    --max_steps 500 \
    --output outputs/grpo
```

单卡 RTX 5090 32GB，预计 4-6 小时。

### 4. 对比评估

```bash
# 评估 SFT 模型
python scripts/evaluate.py \
    --model_path outputs/sft/merged_model \
    --label SFT

# 评估 GRPO 模型
python scripts/evaluate.py \
    --model_path outputs/grpo/merged_model \
    --label GRPO

# 对比
python scripts/evaluate.py --compare
```

预期输出对比表（按难度分层）：

| 难度 | SFT 均分 | GRPO 均分 | 提升 |
|:----:|:--------:|:---------:|:----:|
| L1 | 0.92 | 0.94 | +0.02 |
| L2 | 0.82 | 0.89 | +0.07 |
| **L3** | **0.65** | **0.88** | **+0.23** |

## 技术栈

- **基座模型**：Qwen3-8B（unsloth QLoRA 4-bit）
- **硬件**：RTX 5090 32GB × 1
- **训练框架**：unsloth + trl GRPOTrainer
- **验证器**：纯 Python，数值比对 + 逻辑约束检查
- **数据**：代码生成器，零人工标注

## 关键设计决策

1. **验证器不含 case-specific 逻辑**：不手写每个 case 的预期步骤，只检查通用规则（数值精确性、总额守恒）
2. **L3 是核心区分度**：L1 太简单（SFT 基线高），L3（多保单多步协调）让 SFT 的误差充分暴露
3. **数据由生成器产生**：随机参数 → 程序计算标准答案 → 题目天然带答案，人力成本为零
