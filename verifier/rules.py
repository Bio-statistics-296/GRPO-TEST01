"""
保险理赔可验证推理 — 通用验证器。

设计原则:
  验证器不包含任何 case-specific 的逻辑。
  不根据 case_id 做分支判断。
  只检查"对所有理赔计算题都成立的通用规则"。

评分维度（满分 10 分）:
  JSON 合法性:       2.0 分 — 能否解析出合法 JSON
  答案字段精确性:     5.0 分 — ground_truth 中的每个字段是否正确 ← 核心
  总额守恒:          1.5 分 — 多笔支付+自付是否等于总费用（通用逻辑约束）
  输出结构:          1.5 分 — 是否有 '计算结果' 等结构化字段

ground_truth 格式:
  只包含"模型需要计算/判断出来的答案字段"。
  例如: {"赔付金额": 9904.00}
  例如: {"补充医疗赔付": 11610, "商业险赔付": 52800, "被保险人最终自付": 14490}
  布尔字段如: {"等待期已过": true, "赔付金额": 0}

用法（GRPO reward 函数）:
  from verifier import compute_reward
  trainer = GRPOTrainer(reward_funcs=compute_reward, ...)
"""

import json
import re
from typing import Any


# ============================================================
# JSON 提取
# ============================================================

def extract_json(text: str) -> dict | None:
    """
    从模型输出中提取 JSON。
    按优先级尝试三种策略:
      1. 直接解析
      2. 提取 markdown 代码块
      3. 正则匹配最大 JSON 对象
    """
    if not text or not isinstance(text, str):
        return None

    # 策略1: 直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 策略2: markdown 代码块
    for pattern in [r'```json\s*([\s\S]*?)```', r'```\s*([\s\S]*?)```']:
        for match in re.findall(pattern, text):
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue

    # 策略3: 找最大的合法 JSON 对象
    best = None
    best_len = 0
    depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == '{':
            if depth == 0:
                start = i
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0 and start >= 0:
                candidate = text[start:i+1]
                try:
                    obj = json.loads(candidate)
                    if len(candidate) > best_len:
                        best = obj
                        best_len = len(candidate)
                except json.JSONDecodeError:
                    pass
                start = -1

    return best


# ============================================================
# 字段值提取
# ============================================================

def get_field(data: dict, key: str) -> Any | None:
    """
    从模型输出的 dict 中提取字段值。
    先在 '计算结果' 子对象中找，然后在根级别找。
    支持中文字段名。
    """
    # 在'计算结果'中找
    if "计算结果" in data and isinstance(data["计算结果"], dict):
        if key in data["计算结果"]:
            return data["计算结果"][key]

    # 在根级别找
    if key in data:
        return data[key]

    return None


# ============================================================
# 评分函数
# ============================================================

def score_answer_accuracy(data: dict, ground_truth: dict) -> tuple[float, list[str]]:
    """
    答案字段精确性评分（核心维度，满分 5.0）。

    遍历 ground_truth 中的每个字段:
      - 数值字段: 相对误差 < 2% 算正确
      - 布尔字段: 精确匹配
      - 字符串字段: 精确匹配或包含

    每个字段权重均等。
    """
    total_weight = 5.0
    keys = list(ground_truth.keys())

    if not keys:
        return total_weight, []

    weight_per_key = total_weight / len(keys)
    earned = 0.0
    details = []

    for key in keys:
        expected = ground_truth[key]
        actual = get_field(data, key)

        if actual is None:
            details.append(f"[缺失] {key}")
            continue

        # --- 布尔字段 ---
        if isinstance(expected, bool):
            if isinstance(actual, bool):
                if actual == expected:
                    earned += weight_per_key
                else:
                    details.append(f"[布尔错误] {key}: 期望{expected}, 实际{actual}")
            elif isinstance(actual, str):
                # 中文布尔值: "是"/"否", "true"/"false"
                actual_bool = actual.strip().lower() in ("是", "true", "yes", "1", "已过", "在保障范围内")
                if actual_bool == expected:
                    earned += weight_per_key
                else:
                    details.append(f"[布尔错误] {key}: 期望{expected}, 实际'{actual}'")
            else:
                details.append(f"[类型错误] {key}: 期望bool, 实际{type(actual).__name__}")

        # --- 数值字段 ---
        elif isinstance(expected, (int, float)):
            try:
                actual_num = float(actual)
            except (ValueError, TypeError):
                details.append(f"[类型错误] {key}: 无法转为数值 '{actual}'")
                continue

            if expected == 0:
                if abs(actual_num) < 1.0:
                    earned += weight_per_key
                else:
                    details.append(f"[数值错误] {key}: 期望0, 实际{actual_num}")
            else:
                rel_error = abs(actual_num - expected) / abs(expected)
                if rel_error < 0.02:
                    earned += weight_per_key
                elif rel_error < 0.10:
                    earned += weight_per_key * 0.5
                    details.append(f"[近似] {key}: 期望{expected}, 实际{actual_num} (误差{rel_error*100:.1f}%)")
                else:
                    details.append(f"[数值错误] {key}: 期望{expected}, 实际{actual_num} (误差{rel_error*100:.1f}%)")

        # --- 字符串字段 ---
        elif isinstance(expected, str):
            actual_str = str(actual)
            if actual_str.strip() == expected.strip():
                earned += weight_per_key
            elif expected.strip() in actual_str:
                earned += weight_per_key * 0.5
                details.append(f"[近似] {key}: 期望'{expected}', 实际'{actual_str[:30]}'")
            else:
                details.append(f"[字符串错误] {key}: 期望'{expected}', 实际'{actual_str[:30]}'")

        else:
            # null / None
            if actual is None or actual == expected:
                earned += weight_per_key

    return earned, details


def score_total_conservation(data: dict, ground_truth: dict) -> tuple[float, str]:
    """
    总额守恒检查（满分 1.5）。

    通用逻辑约束:
      如果输出包含多笔支付（社保、补充医疗、商业险），
      则: 各支付方 + 被保险人自付 ≈ 总费用

    不依赖任何 case 特定信息。
    """
    # 尝试找到支付方金额
    payer_keys = ["社保统筹支付", "补充医疗赔付", "商业险赔付", "被保险人最终自付"]
    payer_values = {}

    for key in payer_keys:
        val = get_field(data, key)
        if val is not None:
            try:
                payer_values[key] = float(val)
            except (ValueError, TypeError):
                pass

    # 少于 3 个支付方 → 不是多保单场景，跳过
    if len(payer_values) < 3:
        return 1.5, "跳过（非多保单场景）"

    # 尝试找总费用
    total_cost = get_field(data, "总费用")
    if total_cost is None:
        # 回退: 用 ground_truth 中可能存在的总额校验字段
        # 但 ground_truth 现在不包含这个字段了
        # 所以如果模型没输出总费用，我们跳过
        return 0.75, "跳过（模型未输出总费用，无法校验守恒）"

    try:
        total_cost = float(total_cost)
    except (ValueError, TypeError):
        return 0.75, "跳过（总费用非数值）"

    payouts_sum = sum(payer_values.values())

    if total_cost > 0:
        diff = abs(payouts_sum - total_cost) / total_cost
        if diff < 0.02:
            return 1.5, f"通过 (偏差{diff*100:.2f}%)"
        elif diff < 0.05:
            return 0.75, f"近似通过 (偏差{diff*100:.2f}%)"
        else:
            return 0.0, f"不通过 (合计{payouts_sum:.0f} ≠ 总费用{total_cost:.0f}, 偏差{diff*100:.1f}%)"

    return 0.5, "信息不足"


def score_structure(data: dict) -> tuple[float, str]:
    """输出结构评分（满分 1.5）"""
    has_result = "计算结果" in data
    has_process = "计算过程" in data

    if has_result and has_process:
        return 1.5, "完整"
    elif has_result:
        return 1.0, "有计算结果"
    elif has_process:
        return 0.75, "仅有计算过程"
    else:
        return 0.25, "无结构化字段"


# ============================================================
# 主评分入口
# ============================================================

def compute_score(completion: str, ground_truth: dict) -> float:
    """
    对单条模型输出进行综合评分。

    Args:
        completion: 模型生成的文本（可以是纯 JSON、markdown 包裹的 JSON、
                    或夹杂自由文本的 JSON）
        ground_truth: 该题的标准答案（来自数据生成器），
                      只包含"模型应该计算出来的答案字段"

    Returns:
        float: 0.0-1.0 的综合分数

    评分权重:
        JSON合法性:     2.0 分
        答案字段精确性: 5.0 分  ← 核心
        总额守恒:       1.5 分
        输出结构:       1.5 分
        ─────────────────
        满分:          10.0 分 → 归一化
    """
    max_score = 10.0

    # 1. JSON 提取
    data = extract_json(completion)
    if data is None:
        return 0.0  # 无法解析 JSON，直接 0 分

    # 2. JSON 合法性（已解析成功）
    validity = 2.0

    # 3. 答案字段精确性（核心）
    accuracy, accuracy_details = score_answer_accuracy(data, ground_truth)

    # 4. 总额守恒（通用逻辑约束）
    conservation, conservation_detail = score_total_conservation(data, ground_truth)

    # 5. 输出结构
    structure, structure_detail = score_structure(data)

    total = validity + accuracy + conservation + structure

    return min(total / max_score, 1.0)


# ============================================================
# GRPO reward 函数入口
# ============================================================

def compute_reward(completions: list[str], ground_truth: list[dict], **kwargs) -> list[float]:
    """
    GRPO trainer 的标准 reward 函数入口。

    直接传给 GRPOTrainer:
        trainer = GRPOTrainer(
            reward_funcs=compute_reward,
            train_dataset=dataset,  # dataset 需包含 'ground_truth' 列
            ...
        )
    """
    scores = []
    for completion, gt in zip(completions, ground_truth):
        if isinstance(gt, str):
            gt = json.loads(gt)
        score = compute_score(completion, gt)
        scores.append(score)

    return scores


# ============================================================
# 自测
# ============================================================

if __name__ == "__main__":
    import sys
    # 修复 Windows GBK 终端编码
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    def test(label, completion, ground_truth, expect_range):
        s = compute_score(completion, ground_truth)
        lo, hi = expect_range
        status = "PASS" if lo <= s <= hi else "FAIL"
        print(f"[{status}] {label}: {s:.3f} (期望 {lo}-{hi})")

    # --- L1 单步计算 ---
    test(
        "L1 完美输出",
        json.dumps({"计算过程": "12380 x 80% = 9904元", "计算结果": {"赔付金额": 9904.0}}, ensure_ascii=False),
        {"赔付金额": 9904.00},
        (0.88, 1.0),
    )

    test(
        "L1 数值错误",
        json.dumps({"计算结果": {"赔付金额": 8000.0}}, ensure_ascii=False),
        {"赔付金额": 9904.00},
        (0.40, 0.75),
    )

    # --- L2 等待期边界 ---
    test(
        "L2 等待期+计算正确",
        json.dumps({"计算结果": {"等待期已过": True, "赔付金额": 9904.0}}, ensure_ascii=False),
        {"等待期已过": True, "赔付金额": 9904.00},
        (0.88, 1.0),
    )

    test(
        "L2 等待期判断错误",
        json.dumps({"计算结果": {"等待期已过": False, "赔付金额": 9904.0}}, ensure_ascii=False),
        {"等待期已过": True, "赔付金额": 9904.00},
        (0.50, 0.80),
    )

    # --- L3 多保单 ---
    gt_l3 = {"补充医疗赔付": 11610.00, "商业险赔付": 44800.00, "被保险人最终自付": 22490.00}

    test(
        "L3 完美输出",
        json.dumps({"计算过程": "...", "计算结果": {
            "补充医疗赔付": 11610.0, "商业险赔付": 44800.0, "被保险人最终自付": 22490.0
        }}, ensure_ascii=False),
        gt_l3,
        (0.88, 1.0),
    )

    test(
        "L3 两错一对",
        json.dumps({"计算结果": {
            "补充医疗赔付": 11610.0, "商业险赔付": 30000.0, "被保险人最终自付": 10000.0
        }}, ensure_ascii=False),
        gt_l3,
        (0.30, 0.65),
    )

    # --- JSON 包裹在文本中 ---
    test(
        "markdown包裹",
        '好的，计算如下：\n```json\n{"计算结果": {"赔付金额": 9904.0}}\n```',
        {"赔付金额": 9904.00},
        (0.80, 1.0),
    )

    # --- JSON 完全非法 ---
    test(
        "纯文本无JSON",
        "赔付金额是九千九百零四元整",
        {"赔付金额": 9904.00},
        (0.0, 0.05),
    )

    print("\nDone.")
