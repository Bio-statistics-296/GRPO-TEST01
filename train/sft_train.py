"""
SFT 训练脚本 — QLoRA 监督微调。

用法:
    # 自动从 ModelScope 下载（默认，国内快）
    python train/sft_train.py

    # 从 HuggingFace 下载
    python train/sft_train.py --no_modelscope

    # 使用已下载的本地模型
    python train/sft_train.py --model ./models/Qwen3-4B-Instruct --no_modelscope
"""

import json
import os
import argparse
from datetime import datetime

import torch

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
from datasets import Dataset
from unsloth import FastLanguageModel
from unsloth import is_bfloat16_supported
from trl import SFTTrainer, SFTConfig


# ============================================================
# 配置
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
- 如果触发保额上限或免赔额，在计算过程中说明"""


def format_sft_example(example: dict) -> str:
    """将一条数据格式化为 SFT 训练文本"""
    prompt = example["prompt"]
    completion = example["completion"]

    # unsloth 的 chat template 格式
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": completion},
    ]
    return {"text": messages}  # unsloth 用 messages 格式


# ============================================================
# 训练
# ============================================================

def train(args):
    # ---- 解析模型路径（ModelScope / 本地 / HF） ----
    model_path = args.model
    if args.modelscope:
        model_path = download_from_modelscope(args.model, cache_dir=args.modelscope_dir)

    print(f"=== SFT 训练 ===")
    print(f"基座模型: {args.model}")
    print(f"本地路径: {model_path}")
    print(f"数据: {args.data}")
    print(f"输出: {args.output}")
    print(f"Epochs: {args.epochs}, LR: {args.lr}")

    # ---- 加载数据 ----
    with open(args.data, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 格式化
    formatted = [format_sft_example(ex) for ex in raw_data]
    hf_dataset = Dataset.from_list(formatted)

    # 拆分训练/验证集
    split = hf_dataset.train_test_split(test_size=0.05, seed=42)
    train_ds = split["train"]
    eval_ds = split["test"]

    print(f"训练集: {len(train_ds)} 条, 验证集: {len(eval_ds)} 条")

    # ---- 加载模型 ----
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,  # 自动选择 bf16 或 fp16
    )

    # LoRA
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_rank,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    # ---- 训练配置 ----
    training_args = SFTConfig(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=10,
        save_steps=100,
        eval_steps=100,
        eval_strategy="steps",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        optim="adamw_8bit",
        seed=42,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        report_to="wandb" if args.wandb else "none",
        run_name=f"sft-{datetime.now().strftime('%m%d-%H%M')}" if args.wandb else None,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
    )

    # ---- 开始训练 ----
    print("\n开始训练...")
    trainer.train()

    # ---- 保存 ----
    adapter_path = os.path.join(args.output, "lora_adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"\nLoRA 适配器已保存到: {adapter_path}")

    # 保存合并后的完整模型（可选，用于推理）
    if args.save_merged:
        print("合并模型权重...")
        merged_path = os.path.join(args.output, "merged_model")
        model.save_pretrained_merged(merged_path, tokenizer, save_method="merged_16bit")
        print(f"合并模型已保存到: {merged_path}")

    print("\n=== SFT 训练完成 ===")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT 监督微调")

    # 模型
    parser.add_argument("--model", type=str, default="unsloth/Qwen3-4B",
                        help="基座模型（HuggingFace ID 或本地路径）")
    parser.add_argument("--modelscope", action="store_true", default=True,
                        help="从 ModelScope 下载模型（默认开启，国内快）")
    parser.add_argument("--no_modelscope", action="store_false", dest="modelscope",
                        help="从 HuggingFace 下载模型")
    parser.add_argument("--modelscope_dir", type=str, default="./models",
                        help="ModelScope 模型缓存目录")
    parser.add_argument("--max_seq_length", type=int, default=3072,
                        help="最大序列长度 — 4B 模型显存充裕")

    # 数据
    parser.add_argument("--data", type=str, default="data/sft_data.json",
                        help="SFT 训练数据路径")

    # LoRA
    parser.add_argument("--lora_rank", type=int, default=16,
                        help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha")

    # 训练
    parser.add_argument("--epochs", type=int, default=3,
                        help="训练轮数")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="学习率")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="每卡 batch size — 4090 24GB 显存充裕")
    parser.add_argument("--grad_accum", type=int, default=2,
                        help="梯度累积步数")
    parser.add_argument("--output", type=str, default="outputs/sft",
                        help="输出目录")
    parser.add_argument("--save_merged", action="store_true",
                        help="同时保存合并后的完整模型")
    parser.add_argument("--wandb", action="store_true",
                        help="启用 WandB 日志")

    args = parser.parse_args()
    train(args)
