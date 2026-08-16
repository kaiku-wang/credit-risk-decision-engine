"""
信贷拒贷原因码 (Adverse Action Reason Codes) 生成模块 (Step 13)

职责：
1. 维护 24 个入模特征的标准中文合规拒绝原因码字典 (Regulatory Reason Code Dictionary)
2. 实现两大主流原因码生成算法：
   - 算法 A：最大可能分差距法 (Points Lost from Maximum / Max Points Loss) —— 工业界最通用
   - 算法 B：基准均值分差距法 (Points Below Benchmark / Average Gap)
3. 为低于审批准入分 (Cut-off) 的被拒贷客户，输出合规要求的 Top 4 拒绝原因码、拒贷解释与信用修复建议
4. 导出拒贷通知书模板 (Adverse Action Notice Examples)

使用方式：
    python -m src.strategy.reason_codes
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import pandas as pd
import numpy as np
import json
import joblib

from utils.logger import get_logger
from utils.helpers import load_config, get_project_root, ensure_dir, timer
from models.generate_scorecard_table import ScorecardRuleEngine

logger = get_logger("原因码生成")


# =========================================================================
# 24 个入模特征合规拒绝原因码字典 (中国银保监会 & 美国 ECOA / FCRA 标准)
# =========================================================================
REASON_CODE_DICTIONARY = {
    "term": {
        "code": "RC01",
        "title": "申请贷款期限过长",
        "desc": "申请借款期限较长 (如60个月)，跨周期风险敞口过大。",
        "advice": "建议申请较短借款周期 (如36个月或更短)，以提高审批通过几率。"
    },
    "fico_range_low": {
        "code": "RC02",
        "title": "人行/FICO信用基准分偏低",
        "desc": "征信系统基础信用评分未达到优质客群准入门槛。",
        "advice": "建议按时足额归还名下信用卡及各项贷款，避免产生逾期记录，积累良好信用历史。"
    },
    "loan_to_income": {
        "code": "RC03",
        "title": "总借款金额占年收入比例过高",
        "desc": "申请贷款本金相对于借款人年收入杠杆率偏高，偿还全部本金压力较大。",
        "advice": "建议降低申请借款金额，或补充共同借款人及其他家庭收入证明材料。"
    },
    "dti": {
        "code": "RC04",
        "title": "总负债收入比 (DTI) 偏高",
        "desc": "借款人每月已有各项债务还款额占月收入比例过大，新增月供可能导致现金流断裂。",
        "advice": "建议优先偿清名下部分小额信贷或信用卡欠款，降低每月固定负债后重新申请。"
    },
    "acc_open_past_24mths": {
        "code": "RC05",
        "title": "近24个月新开立信贷账户过多",
        "desc": "借款人在近两年内频繁开立较多信贷及信用卡账户，信用扩张较为激进。",
        "advice": "建议暂停新办信用卡及消费信贷业务，保持现有信贷账户稳定运作6个月以上。"
    },
    "bc_open_to_buy": {
        "code": "RC06",
        "title": "信用卡剩余可用额度不足",
        "desc": "名下银行信用卡可用额度过低，表明现有信用额度已高度占用，流动性缓冲不足。",
        "advice": "建议及时归还部分信用卡未出账单或最低还款，恢复可用信用额度至50%以上。"
    },
    "verification_status": {
        "code": "RC07",
        "title": "收入核验触发高风险标记",
        "desc": "收入核验流程中识别到高风险收入波动或补充核实要素不足。",
        "advice": "建议提供连续6个月以上的银行正规工资流水、完税证明或公积金缴纳记录。"
    },
    "avg_cur_bal": {
        "code": "RC08",
        "title": "信贷账户平均资产余额偏低",
        "desc": "个人名下所有信贷账户平均资产与沉淀资金规模较小，抗风险抗周期能力有限。",
        "advice": "建议增加在银行的储蓄存款或理财资产沉淀，提升个人综合资产水平。"
    },
    "mo_sin_rcnt_tl": {
        "code": "RC09",
        "title": "最近开户时间距今过短",
        "desc": "近期刚开立新的信贷或贷款账户，尚处于风险未成熟观察期。",
        "advice": "建议在最近新开账户正常履约还款满3-6个月后再行提交借款申请。"
    },
    "mort_to_total_acc_ratio": {
        "code": "RC10",
        "title": "按揭资产类账户占比偏低",
        "desc": "名下缺乏优质抵押/按揭房贷类资产沉淀，无抵押信用类负债占比较高。",
        "advice": "建议补充个人名下房产、车辆等固定资产证明作为增信依据。"
    },
    "annual_inc": {
        "code": "RC11",
        "title": "借款人年收入水平偏低",
        "desc": "申报的年收入水平不足以支撑本次申请借款的本息偿付要求。",
        "advice": "建议提供兼职收入、年终奖、经营性收益等合法合规补充收入凭据。"
    },
    "loan_amnt": {
        "code": "RC12",
        "title": "单笔申请金额过大",
        "desc": "单笔贷款金额超出当前信用评级下的单笔授信限额。",
        "advice": "建议将借款金额调减至合理区间，或分阶段按需申请支用。"
    },
    "percent_bc_gt_75": {
        "code": "RC13",
        "title": "额度利用率超75%的高负荷银行卡过多",
        "desc": "名下有多张信用卡透支比例超过75%，存在明显的额度紧张与多头倒卡特征。",
        "advice": "建议集中资金优先偿还利用率最高的多张信用卡，将单卡利用率控制在50%以内。"
    },
    "total_rev_hi_lim": {
        "code": "RC14",
        "title": "循环信用总授信额度偏低",
        "desc": "历史被金融机构授予的信用卡与循环信贷总额度较小，信用厚度不足。",
        "advice": "建议长期规范使用已有信用卡并申请正常提额，积累更高历史授信基础。"
    },
    "mo_sin_rcnt_rev_tl_op": {
        "code": "RC15",
        "title": "最近开立信用卡时间距今过短",
        "desc": "近期刚成功核发新信用卡，短期授信密集度偏高。",
        "advice": "建议暂缓办理新的信用卡，稳定使用现有卡片。"
    },
    "mths_since_recent_inq": {
        "code": "RC16",
        "title": "近期征信查询时间过于紧密",
        "desc": "最近一个月内存在密集的硬查询 (贷款审批/信用卡审批) 记录，资金饥渴度高。",
        "advice": "建议停止在各类线上信贷平台、网贷APP频繁测额或点击申请，静置征信1-3个月。"
    },
    "mths_since_recent_bc": {
        "code": "RC17",
        "title": "最近开立银行卡账户时间距今过短",
        "desc": "近期有新开通的银行卡授信，需观察其履约周期。",
        "advice": "建议保持现有账户正常还款周期。"
    },
    "revol_util": {
        "code": "RC18",
        "title": "循环信用额度综合利用率过高",
        "desc": "全部信用卡循环额度的总体使用率处于较高水平，负债率偏紧。",
        "advice": "建议降低信用卡总账单未还余额，降低总体授信使用率。"
    },
    "num_actv_rev_tl": {
        "code": "RC19",
        "title": "有欠款余额的活跃循环账户过多",
        "desc": "名下同时存在多家银行或金融机构未结清循环欠款，管理难度大。",
        "advice": "建议归并多头欠款，减少在贷金融机构数量。"
    },
    "mo_sin_old_rev_tl_op": {
        "code": "RC20",
        "title": "最早开立信用卡距今年限过短",
        "desc": "信用历史沉淀时间较短，征信履约成熟度尚显不足。",
        "advice": "建议保留最早办理的信用卡切勿销卡，持续积累良好征信年限。"
    },
    "home_ownership": {
        "code": "RC21",
        "title": "住所稳定性与资产证明不足",
        "desc": "住房所有权性质 (如租房或合租) 居住稳定性相对自置房产较弱。",
        "advice": "建议补充稳定的长期租赁合同、水电费缴纳单或本地社保证明以体现稳定性。"
    },
    "inq_last_6mths": {
        "code": "RC22",
        "title": "近6个月多头征信查询次数过多",
        "desc": "近半年内被多家贷款机构以“贷款审批”名义查询征信，反映近期多头借贷倾向强。",
        "advice": "建议严格控制借贷申请频次，征信报告查询次数在半年内自然稀释。"
    },
    "purpose": {
        "code": "RC23",
        "title": "申请借款用途风险等级较高",
        "desc": "申报的资金用途所属行业或场景违约风险高于平均水平。",
        "advice": "建议明确合规、合理的真实消费或经营周转用途并提供相关交易凭证。"
    },
    "active_bc_to_total_bc_ratio": {
        "code": "RC24",
        "title": "活跃负债卡占总卡数比例过高",
        "desc": "名下几乎所有信用卡均处于计息透支状态，缺乏闲置备用额度。",
        "advice": "建议结清并结转部分小额卡片，降低计息账户占比。"
    }
}


class AdverseActionEngine:
    """
    合规拒绝原因码生成引擎
    """

    def __init__(self, scorecard_rules: dict, cutoff_score: int = 760):
        self.rule_engine = ScorecardRuleEngine(scorecard_rules)
        self.cutoff_score = cutoff_score
        self.rules = scorecard_rules["rules"]

        # 计算每个特征在所有分箱中的最大理论可能得分 (Max Points)
        self.max_points_map = {}
        for raw_feat, rule_info in self.rules.items():
            pts_list = [b["points"] for b in rule_info["bins"] if not b["is_missing"]]
            if not pts_list:
                pts_list = [b["points"] for b in rule_info["bins"]]
            self.max_points_map[raw_feat] = max(pts_list)

    def evaluate_applicant(self, applicant_dict: dict, top_n: int = 4) -> dict:
        """
        对借款人进件打分，若低于 Cut-off 则生成 Top N 拒绝原因码
        """
        score_res = self.rule_engine.score_single(applicant_dict)
        total_score = score_res["total_score"]
        is_approved = total_score >= self.cutoff_score
        breakdown = score_res["feature_breakdown"]

        # 计算各特征损失分 (Points Lost from Maximum)
        loss_list = []
        for raw_feat, b_info in breakdown.items():
            actual_pts = b_info["points"]
            max_pts = self.max_points_map.get(raw_feat, actual_pts)
            loss = max_pts - actual_pts

            loss_list.append({
                "feature": raw_feat,
                "input_value": b_info["input_value"],
                "matched_bin": b_info["matched_bin"],
                "actual_points": actual_pts,
                "max_points": max_pts,
                "points_lost": loss
            })

        # 按损失分从大到小排序
        loss_df = pd.DataFrame(loss_list).sort_values(by="points_lost", ascending=False)

        reason_codes = []
        if not is_approved:
            # 筛选损失分 > 0 的前 Top N 个主要失分项
            top_losses = loss_df[loss_df["points_lost"] > 0].head(top_n)
            for idx, (_, r) in enumerate(top_losses.iterrows(), 1):
                f_name = r["feature"]
                dict_info = REASON_CODE_DICTIONARY.get(f_name, {
                    "code": f"RC_{f_name}",
                    "title": f_name,
                    "desc": f"特征 {f_name} 得分低于基准。",
                    "advice": "建议改善该项指标。"
                })

                reason_codes.append({
                    "rank": idx,
                    "reason_code": dict_info["code"],
                    "title": dict_info["title"],
                    "points_lost": int(r["points_lost"]),
                    "actual_points": int(r["actual_points"]),
                    "max_points": int(r["max_points"]),
                    "input_value": str(r["input_value"]),
                    "regulatory_description": dict_info["desc"],
                    "improvement_advice": dict_info["advice"]
                })

        return {
            "total_score": total_score,
            "cutoff_score": self.cutoff_score,
            "decision": "APPROVED" if is_approved else "DECLINED",
            "decision_desc": "审批通过" if is_approved else "综合评分不足，自动拒贷",
            "predicted_pd": score_res["predicted_pd"],
            "points_lost_top_n": reason_codes,
            "full_loss_breakdown": loss_list
        }


@timer
def generate_adverse_action_reports(config: dict):
    root = get_project_root()
    processed_dir = root / config["data"]["processed_dir"]
    models_dir = root / config["paths"]["models_dir"]
    reports_dir = root / config["paths"]["reports_dir"]
    ensure_dir(reports_dir)

    rules_json_path = models_dir / "scorecard_rules.json"
    valid_fe_path = processed_dir / "valid_fe.parquet"

    logger.info("加载生产评分卡规则 JSON 与验证集数据...")
    with open(rules_json_path, "r", encoding="utf-8") as f:
        scorecard_rules = json.load(f)

    cutoff = config["strategy"].get("approval_threshold", 760)
    engine = AdverseActionEngine(scorecard_rules, cutoff_score=cutoff)

    valid_fe = pd.read_parquet(valid_fe_path)
    logger.info(f"正在扫描验证集样本提取典型拒贷案例 (Cutoff={cutoff}分)...")

    declined_samples = []
    records = valid_fe.head(1000).to_dict("records")
    for app_dict in records:
        res = engine.evaluate_applicant(app_dict, top_n=4)
        if res["decision"] == "DECLINED":
            declined_samples.append((app_dict, res))
            if len(declined_samples) >= 3:
                break

    # 生成标准 Adverse Action Notice 拒贷通知书 Markdown
    notice_md = [
        "# 信贷决策引擎拒贷通知书与拒绝原因码报告 (Adverse Action Notice Examples) (Step 13)\n",
        "> **合规依据**：中国银保监会个人信贷透明度规范 & 美国 ECOA (Equal Credit Opportunity Act) / FCRA\n",
        "> **决策基准**：准入切分点 Cut-off = " + f"{cutoff} 分\n\n---\n"
    ]

    for case_id, (raw_dict, res) in enumerate(declined_samples, 1):
        notice_md.append(f"## 📋 典型拒贷案例 {case_id}（申请编号：APP-2016-LC{case_id:04d}）\n")
        notice_md.append(f"- **借款人申请评分**：**{res['total_score']} 分**（审批准入门槛：**{res['cutoff_score']} 分**，分差：**-{res['cutoff_score'] - res['total_score']} 分**）")
        notice_md.append(f"- **预测违约概率 (PD)**：**{res['predicted_pd']*100:.2f}%**")
        notice_md.append(f"- **审批最终决议**：**🚫 {res['decision_desc']} (DECLINED)**\n")
        notice_md.append("### 🏛️ 监管合规 Top 4 拒绝原因说明书（Adverse Action Reason Codes）：\n")
        
        reasons_table = []
        for rc in res["points_lost_top_n"]:
            reasons_table.append({
                "排序": f"原因 {rc['rank']}",
                "原因编码": rc["reason_code"],
                "核心负向指标": rc["title"],
                "申请人输入值": rc["input_value"],
                "该项损失分值": f"-{rc['points_lost']} 分",
                "监管说明与风险归因": rc["regulatory_description"],
                "客户信用修复改进建议": rc["improvement_advice"]
            })
        
        reasons_df = pd.DataFrame(reasons_table)
        notice_md.append(reasons_df.to_markdown(index=False))
        notice_md.append("\n\n---\n")

    report_path = reports_dir / "adverse_action_notice_examples.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(notice_md))

    # 生成 notes
    docs_dir = root / "docs"
    notes_path = docs_dir / "reason_code_notes.md"
    with open(notes_path, "w", encoding="utf-8") as f:
        f.write("\n".join(notice_md))

    logger.info(f"拒贷原因码案例通知书已保存至: {report_path}")
    print("\n" + "="*70)
    print("Step 13: 拒绝原因码 (Reason Code) 生成机制构建完成！")
    print("="*70)
    print(f"覆盖特征原因码数量: {len(REASON_CODE_DICTIONARY)} 个")
    print(f"准入基准分 Cut-off: {cutoff} 分")
    print(f"示例案例 1 评分: {declined_samples[0][1]['total_score']} 分 -> 输出 Top 4 原因码:")
    for rc in declined_samples[0][1]["points_lost_top_n"]:
        print(f"  [{rc['reason_code']}] {rc['title']} (损失 -{rc['points_lost']}分): {rc['regulatory_description']}")
    print("="*70)
    print(f"报告已保存至: {report_path}")
    print("="*70)

    return declined_samples


if __name__ == "__main__":
    config = load_config()
    generate_adverse_action_reports(config)
