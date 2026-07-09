"""
GRPO 训练脚本 — 用程序化验证器替代人工标注作为奖励信号。

核心思路:
  1. 加载 SFT checkpoint（或裸基座模型）
  2. 每步生成 K 个候选答案
  3. 验证器对每个候选打分（0-1）
  4. GRPO 用组内相对优势做梯度更新

用法:
    # 自动从 ModelScope 下载（默认，国内快）
    python train/grpo_train.py

    # 从 SFT checkpoint 继续训练
    python train/grpo_train.py --sft_checkpoint outputs/sft/lora_adapter

    # 跳过 SFT，直接对基座做 GRPO
    python train/grpo_train.py --skip_sft

    # 从 HuggingFace 下载
    python train/grpo_train.py --no_modelscope
"""

import json
import os
import sys
import argparse
from datetime import datetime

import torch
from datasets import Dataset
from unsloth import FastLanguageModel
from unsloth import is_bfloat16_supported
from trl import GRPOConfig, GRPOTrainer

# 把项目根目录加入 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verifier import compute_reward


# ============================================================
# ModelScope 下载工具
# ============================================================

# HuggingFace 模型名 → ModelScope 模型 ID 映射
MODELSCOPE_MAP = {
    "unsloth/Qwen3-4B":      "Qwen/Qwen3-4B-Instruct",
    "unsloth/Qwen3-8B":      "Qwen/Qwen3-8B-Instruct",
    "Qwen/Qwen3-4B":         "Qwen/Qwen3-4B-Instruct",
    "Qwen/Qwen3-8B":         "Qwen/Qwen3-8B-Instruct",
    "Qwen/Qwen3-4B-Instruct": "Qwen/Qwen3-4B-Instruct",
    "Qwen/Qwen3-8B-Instruct": "Qwen/Qwen3-8B-Instruct",
}


def download_from_modelscope(model_name: str, cache_dir: str = "./models") -> str:
    """
    从 ModelScope 下载模型，返回本地路径。

    首次运行会下载（4B 模型约 8GB），之后缓存复用。
    """
    model_id = MODELSCOPE_MAP.get(model_name, model_name)

    local_dir = os.path.join(cache_dir, model_id.replace("/", "--"))
    lock_file = os.path.join(local_dir, ".download_done")

    if os.path.exists(lock_file):
        print(f"[ModelScope] 模型已缓存: {local_dir}")
        return local_dir

    print(f"[ModelScope] 正在从 ModelScope 下载 {model_id} ...")

    try:
        from modelscope import snapshot_download
    except ImportError:
        print("请先安装 modelscope: pip install modelscope")
        raise

    snapshot_download(
        model_id,
        cache_dir=cache_dir,
        local_dir=local_dir,
    )

    # 标记下载完成
    os.makedirs(local_dir, exist_ok=True)
    with open(lock_file, "w") as f:
        f.write("ok")

    print(f"[ModelScope] 下载完成: {local_dir}")
    return local_dir


# ============================================================
# GRPO 模板
# ============================================================

SYSTEM_PROMPT = """你是一个保险理赔计算助手。请根据提供的保单信息和费用明细，计算各保险产品的赔付金额。

你必须严格按照以下JSON格式输出，不要添加任何额外文字：

{
  "计算过程": {
    "步骤说明": "公式和中间值"
  },
  "计算结果": {
    "字段名": 数值
  }
}

注意：
- 所有金额保留到分（小数点后两位）
- 多保单按提示中的顺序计算（社保 -> 补充医疗 -> 商业险）
- 如果触发保额上限或免赔额，在计算过程中说明
- 直接输出JSON，不要有"好的，我来计算"之类的前言"""


def apply_chat_template(prompt: str, tokenizer) -> str:
    """对 prompt 应用 chat template"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


# ============================================================
# 训练
# ============================================================

def train(args):
    # ---- 解析模型路径（ModelScope / 本地 / HF） ----
    model_path = args.model
    if args.modelscope:
        model_path = download_from_modelscope(args.model, cache_dir=args.modelscope_dir)

    print(f"=== GRPO 训练 ===")
    print(f"模型: {args.model}")
    print(f"本地路径: {model_path}")
    print(f"SFT checkpoint: {args.sft_checkpoint}")
    print(f"数据: {args.data}")
    print(f"输出: {args.output}")
    print(f"K (num_generations): {args.num_generations}")
    print(f"Steps: {args.max_steps}")

    # ---- 加载数据 ----
    with open(args.data, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # GRPO 需要的格式: prompt + ground_truth
    # ground_truth 会作为 kwarg 传给 reward 函数
    grpo_records = []
    for ex in raw_data:
        grpo_records.append({
            "prompt": ex["prompt"],
            "ground_truth": ex["ground_truth"],
        })

    hf_dataset = Dataset.from_list(grpo_records)

    # 可选: 只用 L3 数据训练（因为 L3 区分度最大）
    if args.l3_only:
        l3_records = [r for r in grpo_records if r.get("difficulty") == "L3"]
        hf_dataset = Dataset.from_list(l3_records)
        print(f"仅使用 L3 数据: {len(hf_dataset)} 条")
    else:
        print(f"全部数据: {len(hf_dataset)} 条")

    # ---- 加载模型 ----
    if args.sft_checkpoint and os.path.exists(args.sft_checkpoint):
        print(f"加载 SFT LoRA 适配器: {args.sft_checkpoint}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
            dtype=None,
        )
        # 加载 LoRA adapter
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.sft_checkpoint)
    else:
        print("加载裸基座模型（无 SFT）")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_path,
            max_seq_length=args.max_seq_length,
            load_in_4bit=True,
            dtype=None,
        )
        # 即使没有 SFT，也加一层 LoRA 用于 GRPO
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_rank,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )

    # ---- 对 prompt 应用 chat template ----
    def format_with_template(examples):
        """批量应用 chat template"""
        return {
            "prompt": [
                apply_chat_template(p, tokenizer)
                for p in examples["prompt"]
            ],
            "ground_truth": examples["ground_truth"],
        }

    hf_dataset = hf_dataset.map(format_with_template, batched=True)

    # ---- GRPO 配置 ----
    training_args = GRPOConfig(
        output_dir=args.output,

        # 生成
        num_generations=args.num_generations,          # K: 每个 prompt 生成几个候选
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,                   # 采样温度（>0 确保多样性）

        # 训练
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,

        # 精度
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),

        # 显存优化
        gradient_checkpointing=True,
        use_vllm=False,                                # 单卡 5090 不需要 vLLM

        # 日志
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to="wandb" if args.wandb else "none",
        run_name=f"grpo-{datetime.now().strftime('%m%d-%H%M')}" if args.wandb else None,

        # GRPO 特有
        beta=args.beta,                                # KL 散度系数
        epsilon=args.epsilon,                          # PPO clipping
    )

    # ---- 创建 Trainer ----
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=compute_reward,                    # ← 核心：我们的验证器
        args=training_args,
        train_dataset=hf_dataset,
    )

    # ---- 开始训练 ----
    print("\n开始 GRPO 训练...")
    trainer.train()

    # ---- 保存 ----
    adapter_path = os.path.join(args.output, "lora_adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"\nGRPO LoRA 适配器已保存到: {adapter_path}")

    if args.save_merged:
        print("合并模型权重...")
        merged_path = os.path.join(args.output, "merged_model")
        model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
        print(f"合并模型已保存到: {merged_path}")

    print("\n=== GRPO 训练完成 ===")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GRPO 强化学习训练")

    # 模型
    parser.add_argument("--model", type=str, default="unsloth/Qwen3-4B",
                        help="基座模型")
    parser.add_argument("--modelscope", action="store_true", default=True,
                        help="从 ModelScope 下载模型（默认开启，国内快）")
    parser.add_argument("--no_modelscope", action="store_false", dest="modelscope",
                        help="从 HuggingFace 下载模型")
    parser.add_argument("--modelscope_dir", type=str, default="./models",
                        help="ModelScope 模型缓存目录")
    parser.add_argument("--sft_checkpoint", type=str, default="outputs/sft/lora_adapter",
                        help="SFT 的 LoRA 适配器路径（设为空则跳过 SFT）")
    parser.add_argument("--skip_sft", action="store_true",
                        help="跳过 SFT，直接对基座模型做 GRPO")

    # 数据
    parser.add_argument("--data", type=str, default="data/grpo_data.json",
                        help="GRPO 训练数据")
    parser.add_argument("--l3_only", action="store_true",
                        help="仅使用 L3 数据（区分度最大）")

    # 生成
    parser.add_argument("--num_generations", type=int, default=8,
                        help="每个 prompt 生成的候选数 K — 4090 24GB 显存充裕")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="采样温度 — 略高保证候选多样性")
    parser.add_argument("--max_prompt_length", type=int, default=2048,
                        help="prompt 最大长度")
    parser.add_argument("--max_completion_length", type=int, default=1024,
                        help="completion 最大长度")

    # LoRA
    parser.add_argument("--lora_rank", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha")

    # 训练
    parser.add_argument("--max_steps", type=int, default=500,
                        help="最大训练步数")
    parser.add_argument("--lr", type=float, default=2e-5,
                        help="GRPO 学习率 — 4B 模型可以略高")
    parser.add_argument("--warmup_ratio", type=float, default=0.05,
                        help="warmup 比例")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="每卡 batch size — 4090 显存充裕")
    parser.add_argument("--grad_accum", type=int, default=4,
                        help="梯度累积步数")
    parser.add_argument("--max_seq_length", type=int, default=4096,
                        help="最大序列长度 — 4B 显存充裕可以拉长")

    # GRPO 超参
    parser.add_argument("--beta", type=float, default=0.04,
                        help="KL 散度系数")
    parser.add_argument("--epsilon", type=float, default=0.2,
                        help="PPO clipping epsilon")

    # 输出
    parser.add_argument("--output", type=str, default="outputs/grpo",
                        help="输出目录")
    parser.add_argument("--save_steps", type=int, default=100,
                        help="保存间隔")
    parser.add_argument("--logging_steps", type=int, default=10,
                        help="日志间隔")
    parser.add_argument("--save_total_limit", type=int, default=2,
                        help="最多保留 checkpoint 数")
    parser.add_argument("--save_merged", action="store_true",
                        help="保存合并模型")
    parser.add_argument("--wandb", action="store_true",
                        help="启用 WandB 日志")

    args = parser.parse_args()

    if args.skip_sft:
        args.sft_checkpoint = None

    train(args)
