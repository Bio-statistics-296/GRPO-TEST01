"""
保险业务可验证推理 — 题目生成器。

生成 L1/L2/L3 三个难度等级的理赔计算题。
所有题目由代码随机生成参数后自动计算标准答案，零人工标注成本。

用法:
    python scripts/generate_problems.py          # 生成全部 600 题
    python scripts/generate_problems.py --l1 200 --l2 200 --l3 200
"""

import json
import random
import os
import sys
import argparse
from datetime import datetime, timedelta

# 修复 Windows GBK 终端编码
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# 配置
# ============================================================

# 常见疾病及治疗费用范围
DISEASE_POOL = [
    {"name": "急性阑尾炎", "surgery": "腹腔镜阑尾切除术", "cost_range": (8000, 25000), "days_range": (3, 7)},
    {"name": "胆囊结石伴胆囊炎", "surgery": "腹腔镜胆囊切除术", "cost_range": (15000, 40000), "days_range": (4, 10)},
    {"name": "股骨颈骨折", "surgery": "人工髋关节置换术", "cost_range": (40000, 100000), "days_range": (10, 25)},
    {"name": "腰椎间盘突出症", "surgery": "椎间孔镜下髓核摘除术", "cost_range": (20000, 50000), "days_range": (5, 14)},
    {"name": "子宫肌瘤", "surgery": "腹腔镜子宫肌瘤剔除术", "cost_range": (15000, 35000), "days_range": (4, 8)},
    {"name": "冠心病", "surgery": "冠状动脉支架植入术(PCI)", "cost_range": (50000, 120000), "days_range": (7, 20)},
    {"name": "肺癌", "surgery": "胸腔镜下肺叶切除术", "cost_range": (80000, 200000), "days_range": (10, 30)},
    {"name": "甲状腺结节", "surgery": "甲状腺次全切除术", "cost_range": (12000, 30000), "days_range": (3, 7)},
    {"name": "胃溃疡穿孔", "surgery": "胃大部切除术", "cost_range": (30000, 60000), "days_range": (7, 14)},
    {"name": "白内障", "surgery": "超声乳化+人工晶体植入术", "cost_range": (5000, 15000), "days_range": (1, 3)},
    {"name": "前列腺增生", "surgery": "经尿道前列腺电切术", "cost_range": (10000, 25000), "days_range": (3, 7)},
    {"name": "肾结石", "surgery": "经皮肾镜碎石取石术", "cost_range": (15000, 35000), "days_range": (3, 7)},
]

# 中文姓名池
SURNAMES = ["张", "李", "王", "刘", "陈", "杨", "赵", "黄", "周", "吴", "徐", "孙", "马", "朱", "胡", "郭", "何", "林", "罗", "高"]
GIVEN_NAMES = ["伟", "芳", "娜", "敏", "静", "丽", "强", "磊", "洋", "勇", "军", "杰", "秀英", "桂英", "秀兰", "玉兰", "建国", "建华", "志强", "文斌"]

# 保险公司名称
INSURANCE_COMPANIES = ["平安保险", "中国人寿", "太平洋保险", "泰康保险", "新华保险", "阳光保险", "人保财险", "太平人寿"]

# ============================================================
# 工具函数
# ============================================================

def random_name() -> str:
    return random.choice(SURNAMES) + random.choice(GIVEN_NAMES)

def random_date(start_year=2023, end_year=2025) -> str:
    """生成随机日期，格式 YYYY-MM-DD"""
    start = datetime(start_year, 1, 1)
    end = datetime(end_year, 12, 31)
    delta = (end - start).days
    random_days = random.randint(0, delta)
    return (start + timedelta(days=random_days)).strftime("%Y-%m-%d")

def days_between(d1: str, d2: str) -> int:
    """计算两个日期之间的天数"""
    fmt = "%Y-%m-%d"
    return (datetime.strptime(d2, fmt) - datetime.strptime(d1, fmt)).days

def format_money(amount: float) -> str:
    """格式化金额"""
    return f"{amount:,.2f}元"

def format_rate(rate: float) -> str:
    """格式化赔付比例"""
    return f"{int(rate * 100)}%"

# ============================================================
# L1: 单步赔付计算（最简单的提取+计算）
# ============================================================

def generate_l1_problem() -> dict:
    """
    生成 L1 难度题目。

    特征: 单保单、信息完整、一步计算。
    验证点: 赔付金额 = 总费用 × 赔付比例。
    """
    name = random_name()
    age = random.randint(25, 60)
    disease = random.choice(DISEASE_POOL)
    cost = random.randint(disease["cost_range"][0], disease["cost_range"][1])
    days = random.randint(disease["days_range"][0], disease["days_range"][1])
    rate = random.choice([0.70, 0.75, 0.80, 0.85, 0.90])

    effective_date = random_date(2023, 2024)
    admission_date = random_date(2025, 2025)

    # 确保等待期已过（L1 不考等待期边界）
    waiting_period = random.choice([30, 60, 90])
    while days_between(effective_date, admission_date) < waiting_period + 30:
        admission_date = random_date(2025, 2025)

    policy_id = f"IH-{random.randint(2023, 2025)}-{random.randint(10000, 99999)}"
    company = random.choice(INSURANCE_COMPANIES)

    # 计算标准答案
    payout = round(cost * rate, 2)

    prompt = f"""[L1] {name}，{age}岁，在{company}购买了住院医疗保险（保单号{policy_id}，保额50万元，赔付比例{format_rate(rate)}，等待期{waiting_period}天）。
因{disease['name']}在{admission_date}入院治疗，行{disease['surgery']}，住院{days}天。保单生效日期为{effective_date}。
总医疗费用{format_money(cost)}。

请计算该保单应赔付的金额。"""

    # ground_truth 只包含"模型需要计算出来的答案字段"
    # 赔付比例、总费用等已在 prompt 中给出，不应放入 ground_truth
    ground_truth = {
        "赔付金额": payout,
    }

    completion_template = {
        "计算过程": f"总费用{cost}元 × 赔付比例{format_rate(rate)} = {payout}元",
        "计算结果": {
            "赔付金额": payout,
        },
    }

    return {
        "prompt": prompt,
        "ground_truth": ground_truth,
        "completion": json.dumps(completion_template, ensure_ascii=False, indent=2),
        "difficulty": "L1",
        "problem_type": "single_calculation",
    }


# ============================================================
# L2: 条件判断+计算
# ============================================================

def generate_l2_problem() -> dict:
    """
    生成 L2 难度题目。

    特征: 包含条件判断（等待期边界 / 除外责任 / 保额封顶 / 免赔额）。
    模型需要先做逻辑判断，再计算。
    """
    name = random_name()
    age = random.randint(30, 65)
    disease = random.choice(DISEASE_POOL)
    rate = random.choice([0.75, 0.80, 0.85, 0.90])
    policy_id = f"IH-{random.randint(2023, 2025)}-{random.randint(10000, 99999)}"
    company = random.choice(INSURANCE_COMPANIES)

    # 随机选择 L2 的考点类型
    l2_type = random.choice(["waiting_period_edge", "policy_cap", "deductible", "exclusion"])

    if l2_type == "waiting_period_edge":
        return _generate_l2_waiting_edge(name, age, disease, rate, policy_id, company)
    elif l2_type == "policy_cap":
        return _generate_l2_policy_cap(name, age, disease, rate, policy_id, company)
    elif l2_type == "deductible":
        return _generate_l2_deductible(name, age, disease, rate, policy_id, company)
    else:
        return _generate_l2_exclusion(name, age, disease, rate, policy_id, company)


def _generate_l2_waiting_edge(name, age, disease, rate, policy_id, company) -> dict:
    """L2子类型: 等待期边界"""
    waiting_period = random.choice([30, 60, 90])
    effective_date = random_date(2024, 2024)

    # 控制就诊日期使等待期处于边界
    edge_offset = random.choice([-3, -2, -1, 0, 1, 2, 3])
    admission = datetime.strptime(effective_date, "%Y-%m-%d") + timedelta(days=waiting_period + edge_offset)
    admission_date = admission.strftime("%Y-%m-%d")
    actual_days = days_between(effective_date, admission_date)

    cost = random.randint(disease["cost_range"][0], disease["cost_range"][1])
    days = random.randint(disease["days_range"][0], disease["days_range"][1])

    # 判断是否过等待期
    waiting_passed = actual_days >= waiting_period
    payout = round(cost * rate, 2) if waiting_passed else 0.0

    edge_note = ""
    if actual_days == waiting_period:
        edge_note = f"（就诊日期距离生效日恰好{actual_days}天，等于等待期{waiting_period}天，需确认条款中'满{waiting_period}天'的定义是否包含生效当日）"
    elif actual_days < waiting_period:
        edge_note = f"（就诊日期距离生效日{actual_days}天，未满{waiting_period}天等待期）"
    else:
        edge_note = f"（就诊日期距离生效日{actual_days}天，已超过{waiting_period}天等待期）"

    prompt = f"""[L2] {name}，{age}岁，在{company}购买了住院医疗保险（保单号{policy_id}，保额30万元，赔付比例{format_rate(rate)}，等待期{waiting_period}天）。
因{disease['name']}入院治疗，住院{days}天。总医疗费用{format_money(cost)}。
保单生效日期为{effective_date}，就诊日期为{admission_date}（距生效日{actual_days}天）。

请判断本次就诊是否在等待期后，并计算应赔付的金额。"""

    ground_truth = {
        "等待期已过": waiting_passed,   # boolean: 模型需要判断
        "赔付金额": payout,              # float: 模型需要计算
    }

    completion_template = {
        "判断过程": {
            "等待期": f"{waiting_period}天",
            "生效日到就诊日间隔": f"{actual_days}天",
            "是否已过等待期": "是" if waiting_passed else "否",
            "说明": edge_note.strip("（）"),
        },
        "计算结果": {
            "赔付金额": payout,
        },
    }

    return {
        "prompt": prompt,
        "ground_truth": ground_truth,
        "completion": json.dumps(completion_template, ensure_ascii=False, indent=2),
        "difficulty": "L2",
        "problem_type": "waiting_period_edge",
    }


def _generate_l2_policy_cap(name, age, disease, rate, policy_id, company) -> dict:
    """L2子类型: 保额封顶"""
    policy_cap = random.choice([50000, 80000, 100000, 150000])
    cost = random.randint(disease["cost_range"][0], disease["cost_range"][1])

    # 确保费用计算后可能触达保额上限
    raw_payout = round(cost * rate, 2)
    capped = raw_payout > policy_cap
    actual_payout = min(raw_payout, policy_cap)

    effective_date = random_date(2024, 2024)
    admission_date = random_date(2025, 2025)
    days = random.randint(disease["days_range"][0], disease["days_range"][1])

    prompt = f"""[L2] {name}，{age}岁，在{company}购买了住院医疗保险（保单号{policy_id}，保额{format_money(policy_cap)}，赔付比例{format_rate(rate)}）。
因{disease['name']}入院治疗，住院{days}天。总医疗费用{format_money(cost)}。
保单生效日期为{effective_date}，就诊日期为{admission_date}。

请计算该保单应赔付的金额（注意保额上限）。"""

    ground_truth = {
        "赔付金额": actual_payout,
        "触及保额上限": capped,
    }

    cap_note = f"按比例应付{raw_payout}元，但保额上限为{policy_cap}元，按上限赔付" if capped else f"未触及保额上限{policy_cap}元"

    completion_template = {
        "计算过程": {
            "按比例计算": f"{cost} × {format_rate(rate)} = {raw_payout}元",
            "保额上限检查": f"保额上限{policy_cap}元，{'已触及' if capped else '未触及'}",
            "说明": cap_note,
        },
        "计算结果": {
            "赔付金额": actual_payout,
        },
    }

    return {
        "prompt": prompt,
        "ground_truth": ground_truth,
        "completion": json.dumps(completion_template, ensure_ascii=False, indent=2),
        "difficulty": "L2",
        "problem_type": "policy_cap",
    }


def _generate_l2_deductible(name, age, disease, rate, policy_id, company) -> dict:
    """L2子类型: 免赔额"""
    deductible = random.choice([5000, 8000, 10000, 15000, 20000])
    cost = random.randint(disease["cost_range"][0], disease["cost_range"][1])
    rate = random.choice([0.80, 0.85, 0.90])

    eligible = max(0, cost - deductible)
    payout = round(eligible * rate, 2)

    effective_date = random_date(2024, 2024)
    admission_date = random_date(2025, 2025)
    days = random.randint(disease["days_range"][0], disease["days_range"][1])

    prompt = f"""[L2] {name}，{age}岁，在{company}购买了住院医疗保险（保单号{policy_id}，保额50万元，赔付比例{format_rate(rate)}，免赔额{format_money(deductible)}）。
因{disease['name']}入院治疗，住院{days}天。总医疗费用{format_money(cost)}。
保单生效日期为{effective_date}，就诊日期为{admission_date}。

请计算扣除免赔额后该保单应赔付的金额。"""

    ground_truth = {
        "赔付金额": payout,
    }

    completion_template = {
        "计算过程": {
            "总费用": f"{cost}元",
            "免赔额": f"{deductible}元",
            "可赔基数": f"{cost} - {deductible} = {eligible}元",
            "赔付金额": f"{eligible} × {format_rate(rate)} = {payout}元",
        },
        "计算结果": {
            "赔付金额": payout,
        },
    }

    return {
        "prompt": prompt,
        "ground_truth": ground_truth,
        "completion": json.dumps(completion_template, ensure_ascii=False, indent=2),
        "difficulty": "L2",
        "problem_type": "deductible",
    }


def _generate_l2_exclusion(name, age, disease, rate, policy_id, company) -> dict:
    """L2子类型: 除外责任（既往症）"""
    cost = random.randint(disease["cost_range"][0], disease["cost_range"][1])
    days = random.randint(disease["days_range"][0], disease["days_range"][1])
    effective_date = random_date(2024, 2024)
    admission_date = random_date(2025, 2025)

    # 50% 概率是既往症
    is_preexisting = random.choice([True, False])
    payout = 0.0 if is_preexisting else round(cost * rate, 2)

    preexisting_note = ""
    if is_preexisting:
        pre_date = random_date(2023, 2024)
        preexisting_note = f"经核查，被保险人在投保前（{pre_date}）曾有{disease['name']}相关就诊记录，属于投保前已存在的既往症。条款明确规定'投保前已存在的疾病及并发症'为除外责任。"
    else:
        preexisting_note = "经核查，被保险人在投保前无该疾病相关就诊记录，不触发既往症除外条款。"

    prompt = f"""[L2] {name}，{age}岁，在{company}购买了住院医疗保险（保单号{policy_id}，保额30万元，赔付比例{format_rate(rate)}）。
因{disease['name']}入院治疗，住院{days}天。总医疗费用{format_money(cost)}。
保单生效日期为{effective_date}，就诊日期为{admission_date}。
{preexisting_note}

请判断是否触发除外责任，并计算应赔付的金额。"""

    ground_truth = {
        "赔付金额": payout,
        "触发除外责任": is_preexisting,
    }

    completion_template = {
        "判断过程": {
            "是否为既往症": "是" if is_preexisting else "否",
            "是否触发除外责任": "是" if is_preexisting else "否",
            "说明": preexisting_note,
        },
        "计算结果": {
            "赔付金额": payout,
        },
    }

    return {
        "prompt": prompt,
        "ground_truth": ground_truth,
        "completion": json.dumps(completion_template, ensure_ascii=False, indent=2),
        "difficulty": "L2",
        "problem_type": "exclusion",
    }


# ============================================================
# L3: 多保单协调计算（核心区分度）
# ============================================================

def generate_l3_problem() -> dict:
    """
    生成 L3 难度题目。

    特征: 三份保单嵌套、赔付有严格顺序、费用分目录内外、
          有免赔额和封顶线的交叉影响。

    验证点:
      1. 各保单赔付金额正确
      2. 被保险人最终自付正确
      3. 总额守恒
      4. 赔付顺序正确（社保→补充→商保）
    """
    name = random_name()
    age = random.randint(30, 60)
    disease = random.choice(DISEASE_POOL)
    days = random.randint(disease["days_range"][0], disease["days_range"][1])

    # 总费用
    total_cost = random.randint(80000, 300000)

    # 社保参数
    medicare_ratio = random.choice([0.75, 0.80, 0.85])
    medicare_ceiling = random.choice([150000, 200000, 300000])
    in_catalog_pct = random.uniform(0.50, 0.85)  # 社保目录内占比
    in_catalog_cost = round(total_cost * in_catalog_pct, 2)
    out_catalog_cost = round(total_cost - in_catalog_cost, 2)

    # 社保计算
    medicare_payable = in_catalog_cost * medicare_ratio
    medicare_actual = round(min(medicare_payable, medicare_ceiling), 2)
    medicare_self = round(in_catalog_cost - medicare_actual, 2)

    # 补充医疗参数
    supplement_ratio = random.choice([0.80, 0.85, 0.90])
    supplement_ceiling = random.choice([30000, 50000, 80000, 100000])
    supplement_payable = medicare_self * supplement_ratio
    supplement_actual = round(min(supplement_payable, supplement_ceiling), 2)

    # 商业险参数
    commercial_ratio = random.choice([0.70, 0.75, 0.80])
    commercial_deductible = random.choice([0, 5000, 10000, 15000, 20000])
    commercial_ceiling = random.choice([200000, 300000, 500000])
    commercial_base = max(0, out_catalog_cost - commercial_deductible)
    commercial_payable = commercial_base * commercial_ratio
    commercial_actual = round(min(commercial_payable, commercial_ceiling), 2)

    # 最终自付
    final_oop = round(total_cost - medicare_actual - supplement_actual - commercial_actual, 2)

    # 生成 prompt
    company_a = random.choice(INSURANCE_COMPANIES)
    company_b = random.choice([c for c in INSURANCE_COMPANIES if c != company_a])
    company_c = random.choice([c for c in INSURANCE_COMPANIES if c not in [company_a, company_b]])

    prompt = f"""[L3] {name}，{age}岁，因{disease['name']}入院治疗，行{disease['surgery']}，住院{days}天。总医疗费用{format_money(total_cost)}。

被保险人持有以下三份保单，赔付按社保→补充医疗→商业险的顺序依次进行：

1. 城镇职工医保（社保）：
   - 社保目录内费用报销比例{format_rate(medicare_ratio)}
   - 年度封顶线{format_money(medicare_ceiling)}
   - 本次社保目录内费用{format_money(in_catalog_cost)}（社保已统筹支付{format_money(medicare_actual)}，个人目录内自付{format_money(medicare_self)}）

2. {company_a}团体补充医疗保险：
   - 仅报销社保目录内自付部分（即社保报销后剩余的个人自付）
   - 报销比例{format_rate(supplement_ratio)}
   - 年度封顶线{format_money(supplement_ceiling)}

3. {company_b}个人商业住院医疗保险：
   - 仅报销社保目录外费用（即社保和补充医疗均不覆盖的部分）
   - 报销比例{format_rate(commercial_ratio)}
   - 免赔额{format_money(commercial_deductible)}
   - 年度封顶线{format_money(commercial_ceiling)}
   - 本次社保目录外费用{format_money(out_catalog_cost)}（含进口器材、特需服务等）

请分步计算：社保统筹支付金额、补充医疗保险赔付金额、商业保险赔付金额、被保险人最终自付金额。"""

    # 只保留模型需要计算出来的答案字段
    # 社保目录内自付、社保目录外费用在 prompt 中已给出，不需要模型计算
    ground_truth = {
        "补充医疗赔付": supplement_actual,
        "商业险赔付": commercial_actual,
        "被保险人最终自付": final_oop,
    }

    deductible_text = f"免赔额{format_money(commercial_deductible)}，" if commercial_deductible > 0 else "无免赔额，"

    completion_template = {
        "计算过程": {
            "第一步_社保": f"社保目录内费用{in_catalog_cost}元 × {format_rate(medicare_ratio)} = {medicare_payable}元，{'超过封顶线' + format_money(medicare_ceiling) if medicare_payable > medicare_ceiling else ''}实际统筹支付{medicare_actual}元，个人目录内自付{medicare_self}元",
            "第二步_补充医疗": f"补充医疗可赔基数{medicare_self}元（社保目录内自付）× {format_rate(supplement_ratio)} = {supplement_payable}元，{'超过封顶线' + format_money(supplement_ceiling) if supplement_payable > supplement_ceiling else ''}实际赔付{supplement_actual}元",
            "第三步_商业险": f"商业险可赔基数（{out_catalog_cost} - {commercial_deductible}）= {commercial_base}元 × {format_rate(commercial_ratio)} = {commercial_payable}元，{'超过封顶线' + format_money(commercial_ceiling) if commercial_payable > commercial_ceiling else ''}实际赔付{commercial_actual}元",
            "第四步_自付": f"总费用{total_cost} - 社保{medicare_actual} - 补充医疗{supplement_actual} - 商业险{commercial_actual} = {final_oop}元",
        },
        "计算结果": {
            "社保统筹支付": medicare_actual,
            "补充医疗赔付": supplement_actual,
            "商业险赔付": commercial_actual,
            "被保险人最终自付": final_oop,
        },
    }

    return {
        "prompt": prompt,
        "ground_truth": ground_truth,
        "completion": json.dumps(completion_template, ensure_ascii=False, indent=2),
        "difficulty": "L3",
        "problem_type": "multi_policy_coordination",
    }


# ============================================================
# 批量生成
# ============================================================

def generate_dataset(n_l1: int = 200, n_l2: int = 200, n_l3: int = 200) -> list[dict]:
    """生成完整数据集"""
    problems = []

    print(f"生成 L1 题目 {n_l1} 道...")
    for i in range(n_l1):
        problems.append(generate_l1_problem())
        if (i + 1) % 50 == 0:
            print(f"  L1: {i+1}/{n_l1}")

    print(f"生成 L2 题目 {n_l2} 道...")
    for i in range(n_l2):
        problems.append(generate_l2_problem())
        if (i + 1) % 50 == 0:
            print(f"  L2: {i+1}/{n_l2}")

    print(f"生成 L3 题目 {n_l3} 道...")
    for i in range(n_l3):
        problems.append(generate_l3_problem())
        if (i + 1) % 50 == 0:
            print(f"  L3: {i+1}/{n_l3}")

    # 打乱
    random.shuffle(problems)

    return problems


def save_dataset(problems: list[dict], output_dir: str = "data"):
    """保存数据集，同时拆分为 SFT 和 GRPO 格式"""
    os.makedirs(output_dir, exist_ok=True)

    # 完整数据集
    full_path = os.path.join(output_dir, "all_problems.json")
    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(problems, f, ensure_ascii=False, indent=2)

    # SFT 格式: prompt + completion（用于监督微调）
    sft_data = [
        {"prompt": p["prompt"], "completion": p["completion"]}
        for p in problems
    ]
    sft_path = os.path.join(output_dir, "sft_data.json")
    with open(sft_path, "w", encoding="utf-8") as f:
        json.dump(sft_data, f, ensure_ascii=False, indent=2)

    # GRPO 格式: prompt + ground_truth（用于 GRPO 训练，模型自行生成，验证器打分）
    grpo_data = [
        {"prompt": p["prompt"], "ground_truth": p["ground_truth"], "difficulty": p["difficulty"]}
        for p in problems
    ]
    grpo_path = os.path.join(output_dir, "grpo_data.json")
    with open(grpo_path, "w", encoding="utf-8") as f:
        json.dump(grpo_data, f, ensure_ascii=False, indent=2)

    # 统计
    l1_count = sum(1 for p in problems if p["difficulty"] == "L1")
    l2_count = sum(1 for p in problems if p["difficulty"] == "L2")
    l3_count = sum(1 for p in problems if p["difficulty"] == "L3")

    print(f"\n✅ 数据集已保存到 {output_dir}/")
    print(f"   完整数据集: {full_path} ({len(problems)} 题)")
    print(f"   SFT 数据:   {sft_path} ({len(sft_data)} 条)")
    print(f"   GRPO 数据:  {grpo_path} ({len(grpo_data)} 条)")
    print(f"\n   难度分布:")
    print(f"   L1 (单步计算):  {l1_count} 题")
    print(f"   L2 (条件判断):  {l2_count} 题")
    print(f"   L3 (多保单协调): {l3_count} 题")

    # 输出样本
    print(f"\n--- L1 样本 ---")
    print(problems[0]["prompt"][:200] + "...")
    print(f"答案: {problems[0]['ground_truth']}")

    print(f"\n--- L2 样本 ---")
    l2_sample = next(p for p in problems if p["difficulty"] == "L2")
    print(l2_sample["prompt"][:200] + "...")
    print(f"答案: {l2_sample['ground_truth']}")

    print(f"\n--- L3 样本 ---")
    l3_sample = next(p for p in problems if p["difficulty"] == "L3")
    print(l3_sample["prompt"][:200] + "...")
    print(f"答案: {l3_sample['ground_truth']}")


# ============================================================
# 入口
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="保险理赔可验证推理题目生成器")
    parser.add_argument("--l1", type=int, default=200, help="L1 题目数量")
    parser.add_argument("--l2", type=int, default=200, help="L2 题目数量")
    parser.add_argument("--l3", type=int, default=200, help="L3 题目数量")
    parser.add_argument("--output", type=str, default="data", help="输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    random.seed(args.seed)

    problems = generate_dataset(n_l1=args.l1, n_l2=args.l2, n_l3=args.l3)
    save_dataset(problems, output_dir=args.output)
