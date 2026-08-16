"""
生成 151 个全量字段审查与清理报告
"""
import json
from pathlib import Path
import pandas as pd

def main():
    root = Path(__file__).resolve().parent.parent.parent
    json_path = root / "artifacts" / "reports" / "feature_audit_151.json"
    md_path = root / "artifacts" / "reports" / "feature_audit_151.md"
    
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    data_dict = {item['col']: item for item in data}
    
    field_explanations = {
        # 贷后表现
        'total_pymnt': '迄今已还总金额。客户在放款后还了多少钱，T0审批时根本不存在，是典型的未来函数。',
        'total_pymnt_inv': '投资人已收到的还款总额。属于贷后资金结算数据。',
        'total_rec_prncp': '已回收本金。放款后客户实际偿还的本金数额，直接决定是否违约，严重泄露。',
        'total_rec_int': '已回收利息。贷后产生的利息收入数据。',
        'total_rec_late_fee': '已收取的逾期滞纳金罚款。只要大于0说明已经逾期，直接剧透违约标签。',
        'recoveries': '坏账催收/核销后回收金额。只有发生坏账被催收的客户才有值，直接剧透坏账事实。',
        'collection_recovery_fee': '催收服务费用支出。与 recoveries 同理，属于贷后催收产物。',
        'last_pymnt_d': '最后一次还款月份。放款后的履约行为时间点。',
        'last_pymnt_amnt': '最后一次还款金额。放款后的履约金额。',
        'last_credit_pull_d': '平台最后一次拉取征信的月份。属于贷后风险跟踪或催收时的征信查询时间。',
        'last_fico_range_high': '贷后最新拉取的 FICO 评分上限。贷后跟踪分，非申请时的初始评分。',
        'last_fico_range_low': '贷后最新拉取的 FICO 评分下限。同上。',
        'out_prncp': '当前剩余未还本金。放款后的账户结余状态。',
        'out_prncp_inv': '投资人对应的剩余未还本金。同上。',
        'next_pymnt_d': '下一期应还款日期。贷款还款计划流转中的贷后状态。',
        'pymnt_plan': '是否加入还款计划方案（y/n）。属于贷后困难客户延期方案。',
        
        # 困难救济与债务重组
        'hardship_flag': '是否触发还款困难救济标志。仅当借款人无力还款申请救济时触发。',
        'hardship_type': '困难救济类型。贷后救济明细。',
        'hardship_reason': '申请困难救济的原因（如失业、生病等）。',
        'hardship_status': '困难救济协议执行状态（Active/Completed等）。',
        'deferral_term': '救济延期月数。',
        'hardship_amount': '困难救济期间每月减免/调整还款额。',
        'hardship_start_date': '救济方案生效开始日期。',
        'hardship_end_date': '救济方案结束日期。',
        'payment_plan_start_date': '还款计划变更起始日期。',
        'hardship_length': '救济持续时长。',
        'hardship_dpd': '申请救济时的逾期天数（Days Past Due）。',
        'hardship_loan_status': '救济时的贷款状态。',
        'orig_projected_additional_accrued_interest': '困难救济期间预计新增利息。',
        'hardship_payoff_balance_amount': '救济方案偿清余额。',
        'hardship_last_payment_amount': '救济期间最后一笔还款金额。',
        'debt_settlement_flag': '是否有债务减免/重组协议标志（y/n）。严重坏账后债务打折处理的标志。',
        'debt_settlement_flag_date': '签署债务重组协议的日期。',
        'settlement_status': '债务重组状态（如 COMPLETE, ACTIVE, BROKEN）。',
        'settlement_date': '债务重组生效日期。',
        'settlement_amount': '重组协议商定的还款总额（通常大幅打折）。',
        'settlement_percentage': '重组还款比例（如原债务的 50%）。',
        'settlement_term': '重组还款约定期限。',
        
        # 内生性与平台审批结果
        'grade': 'LendingClub 平台评定的信用等级 (A-G)。系平台规则与既有模型的输出结果，直接入模等同抄袭平台答案，造成严重内生性。',
        'sub_grade': 'LendingClub 细分信用等级 (A1-G5)。同上。',
        'int_rate': '贷款年化利率(%)。利率是由 LendingClub 根据风险等级定价出来的，风险越高利率越高，属于审批定价产物，非借款人原始资质。',
        'funded_amnt': '平台最终实际批准放款的金额。借款人申请 10000 可能只批 8000，这是审批决策后的结果。',
        'funded_amnt_inv': '投资人最终实际出资额度。同上，属于平台撮合结果。',
        
        # 标识符与无用文本
        'id': '每笔贷款的唯一业务编号。无统计规律，高基数 ID，入模会导致严重过拟合。',
        'member_id': '借款人唯一会员编号。在全量数据集中缺失率为 100.0%（全空列），无任何信息量。',
        'url': '贷款详情网页 URL 链接。系统元数据，无风控业务含义。',
        'desc': '借款人自填的贷款补充文字说明。非结构化自由文本且缺失率高（>85%），申请评分卡通常不入模。',
        'title': '借款人自填的贷款简题。与结构化字段 purpose（贷款用途）完全重叠，且为自由输入的高噪声文本。'
    }

    md = []
    md.append('# LendingClub 151 个全量字段审查与清理清单 (Feature Audit Report)\n')
    md.append('> **审查背景与原则**：\n> 在信贷风控申请评分（PD A-Card）建模中，字段可用性必须满足两个铁律：\n> 1. **时间线原则（$T_0$ 可知性）**：所有特征必须在借款人提交申请、触发系统审批打分的那一刻（$T_0$）就已经发生且可以采集。放款后产生的数据属于**“未来函数（数据泄露）”**，一律剔除。\n> 2. **外生性原则（非平台产物）**：特征必须是借款人本身的客观资质（收入、征信、负债），而非平台审批、评级、定价产生的**“内生性结果”**。\n')
    md.append('## 📊 总体审查统计\n')
    md.append('| 类别 | 字段数 | 占比 | 核心说明 |')
    md.append('|---|---|---|---|')
    md.append('| **原始总字段数** | **151** | 100.0% | LendingClub 2007-2018 全量数据列 |')
    md.append('| **🚫 清理/剔除字段** | **48** | 31.8% | 包含 16个贷后表现 + 22个困难重组 + 5个内生审批 + 5个标识与文本 |')
    md.append('| **✅ 保留可用字段** | **103** | 68.2% | **101 个纯净贷前特征** + 1 个目标标签 (`loan_status`) + 1 个切分字段 (`issue_d`) |\n')

    md.append('---\n')
    md.append('## 🚫 一、48 个被剔除字段详细清单与原因分析\n')

    categories = {
        '1. 贷后表现变量（未来函数/数据泄露）- 严禁在申请评分卡使用': [
            'total_pymnt', 'total_pymnt_inv', 'total_rec_prncp', 'total_rec_int',
            'total_rec_late_fee', 'recoveries', 'collection_recovery_fee',
            'last_pymnt_d', 'last_pymnt_amnt', 'last_credit_pull_d',
            'last_fico_range_high', 'last_fico_range_low', 'out_prncp', 'out_prncp_inv',
            'next_pymnt_d', 'pymnt_plan'
        ],
        '2. 贷后困难救济与债务重组变量（后向标签泄露，仅严重坏客户触发）': [
            'hardship_flag', 'hardship_type', 'hardship_reason', 'hardship_status',
            'deferral_term', 'hardship_amount', 'hardship_start_date', 'hardship_end_date',
            'payment_plan_start_date', 'hardship_length', 'hardship_dpd',
            'hardship_loan_status', 'orig_projected_additional_accrued_interest',
            'hardship_payoff_balance_amount', 'hardship_last_payment_amount',
            'debt_settlement_flag', 'debt_settlement_flag_date', 'settlement_status',
            'settlement_date', 'settlement_amount', 'settlement_percentage', 'settlement_term'
        ],
        '3. 内生性变量与平台审批结果（平台模型评级与风险定价产物）': [
            'grade', 'sub_grade', 'int_rate', 'funded_amnt', 'funded_amnt_inv'
        ],
        '4. 无效标识符与自由文本（全空、无意义 ID 或高噪声文本）': [
            'id', 'member_id', 'url', 'desc', 'title'
        ]
    }

    for cat_name, col_list in categories.items():
        md.append(f'### {cat_name} (共 {len(col_list)} 个)\n')
        md.append('| 字段名 | 类型 | 缺失率 | 业务含义与为什么必须剔除 |')
        md.append('|---|---|---|---|')
        for c in col_list:
            if c in data_dict:
                item = data_dict[c]
                reason = field_explanations.get(c, item['reason'])
                md.append(f'| `{c}` | `{item["dtype"]}` | {item["missing_pct"]}% | {reason} |')
        md.append('\n')

    md.append('---\n')
    md.append('## ✅ 二、103 个保留字段清单（纯净贷前特征池）\n')
    md.append('| 序号 | 字段名 | 数据类型 | 缺失率 | 业务含义与风控分类 |')
    md.append('|---|---|---|---|---|')

    kept_items = [item for item in data if item['status'] == 'KEPT']
    for idx, item in enumerate(kept_items, 1):
        c = item['col']
        dtype = item['dtype']
        mpct = item['missing_pct']
        if c == 'loan_status':
            desc = '🎯 **目标标签 (Y)**：借款人最终好坏还款状态（用于 Step 5 构造二分类标签）'
        elif c == 'issue_d':
            desc = '📅 **时间切分基准**：放款年月（用于划分 Train 训练集 / OOT 跨时间验证集）'
        elif c in ['annual_inc', 'emp_length', 'home_ownership', 'verification_status', 'dti', 'annual_inc_joint', 'dti_joint', 'application_type']:
            desc = '👤 **借款人基本面/偿债能力**：收入、工龄、住房性质、收入验证、负债收入比'
        elif c in ['loan_amnt', 'term', 'installment', 'purpose', 'addr_state', 'zip_code', 'initial_list_status', 'disbursement_method']:
            desc = '📋 **贷款申请信息**：申请金额、借款期限、月供、借款用途、借款人省份与邮编'
        elif 'fico' in c:
            desc = '⭐ **信用评分基准**：借款人申请时的 FICO 评分区间（信用局基础分）'
        elif 'delinq' in c or 'mths_since_last_delinq' in c:
            desc = '⚠️ **历史逾期行为**：过往逾期次数、距上次逾期月数等负面信用记录'
        elif 'inq' in c:
            desc = '🔍 **多头借贷/征信查询**：近期征信硬查询次数（资金饥渴度与多头借贷指标）'
        elif 'pub_rec' in c or 'bankruptcies' in c or 'tax_liens' in c:
            desc = '🚨 **公共不良与破产**：法院执行、破产清算、税务留置等重大违约信号'
        elif 'revol' in c or 'bc' in c or 'tot_cur_bal' in c or 'total_rev_hi_lim' in c or 'total_bal_ex_mort' in c:
            desc = '💳 **信用卡与循环授信使用**：信用卡额度利用率、循环余额、未结清账户数、总负债'
        elif 'num_' in c or 'pct_tl' in c or 'total_acc' in c or 'open_acc' in c or 'mort_acc' in c:
            desc = '📊 **征信账户细分与履约结构**：各类账户总数、正常账户占比、按揭账户数等深度征信衍生指标'
        else:
            desc = '📌 **征信与资质特征**：征信历史长度及多维度信用衍生特征'
            
        md.append(f'| {idx} | `{c}` | `{dtype}` | {mpct}% | {desc} |')

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))
        
    print(f"Report generated at: {md_path}")

if __name__ == "__main__":
    main()
