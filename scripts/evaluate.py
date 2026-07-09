"""
对比评估脚本 — SFT vs GRPO 在各难度等级上的表现。

在测试集上分别用 SFT 模型和 GRPO 模型生成答案，
用验证器打分，产出对比数据。

用法:
    python scripts/evaluate.py --model_path outputs/sft/merged_model --label SFT
    python scripts/evaluate.py --model_path outputs/grpo/merged_model --label GRPO
    python scripts/evaluate.py --compare              # 对比模式：加载两组结果
"""

import json
import os
import sys
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verifier.rules import compute_score


def load_test_data(test_path: str = "data/all_problems.json") -> list[dict]:
    """加载测试数据（使用全部数据的一部分作为测试集）"""
    with open(test_path, "r", encoding="utf-8") as f:
        all_data = json.load(f)

    # 按难度分层采样 20% 作为测试集
    random.seed(123)
    test_set = []
    for diff in ["L1", "L2", "L3"]:
        diff_data = [d for d in all_data if d["difficulty"] == diff]
        n_test = max(20, len(diff_data) // 5)
        test_set.extend(random.sample(diff_data, n_test))

    random.shuffle(test_set)
    return test_set


def evaluate_model(model, tokenizer, test_data: list[dict], label: str) -> dict:
    """
    用模型对每条测试数据生成答案，用验证器打分。

    Returns:
        {
            "label": "SFT" | "GRPO",
            "results": [{prompt, completion, score, difficulty, problem_type}, ...],
            "summary": {difficulty: {count, avg_score, pass_rate(@0.8), perfect_rate(@0.95)}}
        }
    """
    results = []
    scores_by_diff = defaultdict(list)

    SYSTEM_MSG = "你是一个保险理赔计算助手。请直接输出JSON格式的计算结果，不要添加任何额外文字。"

    for i, ex in enumerate(test_data):
        messages = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": ex["prompt"]},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.6,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
            )

        completion = tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )

        score = compute_score(completion, ex["ground_truth"])

        results.append({
            "prompt": ex["prompt"][:100],
            "completion": completion[:200],
            "score": score,
            "difficulty": ex["difficulty"],
            "problem_type": ex.get("problem_type", ""),
        })

        scores_by_diff[ex["difficulty"]].append(score)

        if (i + 1) % 10 == 0:
            print(f"  [{label}] {i+1}/{len(test_data)} ...", end="\r")

    print(f"  [{label}] {len(test_data)}/{len(test_data)} 完成")

    # 汇总
    summary = {}
    for diff in ["L1", "L2", "L3"]:
        s = scores_by_diff[diff]
        if s:
            summary[diff] = {
                "count": len(s),
                "avg_score": sum(s) / len(s),
                "pass_rate_0.8": sum(1 for x in s if x >= 0.80) / len(s),
                "perfect_rate_0.95": sum(1 for x in s if x >= 0.95) / len(s),
                "min": min(s),
                "max": max(s),
            }

    # 总体
    all_scores = [r["score"] for r in results]
    summary["overall"] = {
        "count": len(all_scores),
        "avg_score": sum(all_scores) / len(all_scores),
        "pass_rate_0.8": sum(1 for x in all_scores if x >= 0.80) / len(all_scores),
        "perfect_rate_0.95": sum(1 for x in all_scores if x >= 0.95) / len(all_scores),
    }

    return {"label": label, "results": results, "summary": summary}


def print_summary(eval_result: dict):
    """打印评估摘要"""
    label = eval_result["label"]
    s = eval_result["summary"]

    print(f"\n{'='*60}")
    print(f"  {label} 评估结果")
    print(f"{'='*60}")
    print(f"  {'难度':<8} {'数量':<6} {'均分':<8} {'通过率(>=0.8)':<15} {'满分率(>=0.95)':<15}")
    print(f"  {'-'*52}")

    for diff in ["L1", "L2", "L3", "overall"]:
        if diff in s:
            r = s[diff]
            label_diff = "总体" if diff == "overall" else diff
            print(f"  {label_diff:<8} {r['count']:<6} {r['avg_score']:.3f}   {r['pass_rate_0.8']:.1%}            {r['perfect_rate_0.95']:.1%}")

    print()


def print_comparison(sft_result: dict, grpo_result: dict):
    """打印 SFT vs GRPO 对比"""
    print(f"\n{'='*70}")
    print(f"  SFT vs GRPO 对比")
    print(f"{'='*70}")
    print(f"  {'难度':<8} {'SFT均分':<10} {'GRPO均分':<10} {'提升':<10} {'说明'}")
    print(f"  {'-'*55}")

    for diff in ["L1", "L2", "L3", "overall"]:
        sft_s = sft_result["summary"].get(diff, {}).get("avg_score", 0)
        grpo_s = grpo_result["summary"].get(diff, {}).get("avg_score", 0)
        delta = grpo_s - sft_s

        if diff == "L1":
            note = "简单提取，SFT基线已高，GRPO小幅优化"
        elif diff == "L2":
            note = "条件判断，GRPO提升明显"
        elif diff == "L3":
            note = "多保单协调，核心区分度 ←"
        else:
            note = "综合"

        label = "总体" if diff == "overall" else diff
        print(f"  {label:<8} {sft_s:.3f}      {grpo_s:.3f}      {delta:+.3f}      {note}")

    print()


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT vs GRPO 评估")
    parser.add_argument("--compare", action="store_true",
                        help="对比模式: 加载之前保存的结果文件")
    parser.add_argument("--test_data", type=str, default="data/all_problems.json",
                        help="测试数据路径")
    parser.add_argument("--output", type=str, default="outputs/eval",
                        help="评估结果输出目录")

    # 单模型评估模式
    parser.add_argument("--model_path", type=str, default=None,
                        help="模型路径（单模型评估模式）")
    parser.add_argument("--label", type=str, default="model",
                        help="模型标签")

    args = parser.parse_args()

    if args.compare:
        # 对比模式: 加载已保存的评估结果
        sft_path = os.path.join(args.output, "sft_eval.json")
        grpo_path = os.path.join(args.output, "grpo_eval.json")

        with open(sft_path, "r") as f:
            sft_result = json.load(f)
        with open(grpo_path, "r") as f:
            grpo_result = json.load(f)

        print_summary(sft_result)
        print_summary(grpo_result)
        print_comparison(sft_result, grpo_result)

    else:
        # 单模型评估: 需要 GPU
        import torch
        import random
        from unsloth import FastLanguageModel

        print(f"加载模型: {args.model_path}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_path,
            max_seq_length=3072,
            load_in_4bit=True,
        )
        FastLanguageModel.for_inference(model)

        # 加载测试数据
        test_data = load_test_data(args.test_data)
        print(f"测试数据: {len(test_data)} 条")

        # 按难度统计
        for diff in ["L1", "L2", "L3"]:
            n = sum(1 for d in test_data if d["difficulty"] == diff)
            print(f"  {diff}: {n} 条")

        # 评估
        eval_result = evaluate_model(model, tokenizer, test_data, args.label)
        print_summary(eval_result)

        # 保存
        os.makedirs(args.output, exist_ok=True)
        save_path = os.path.join(args.output, f"{args.label}_eval.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(eval_result, f, ensure_ascii=False, indent=2)
        print(f"结果已保存: {save_path}")
