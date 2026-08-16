# LendingClub 数据字典

> 本文档对 LendingClub 数据集的核心字段进行分类与详细解释。
> 字段按业务含义分为四大类，并标注每个字段在不同模型中的可用性。

## 字段可用性标记说明

| 标记 | 含义 |
|---|---|
| PD-Y | 可用于 PD（违约概率）模型 |
| PD-N | 不可用于 PD 模型（贷后泄露或内生性问题） |
| LGD | 可用于 LGD（违约损失率）模型 |
| EAD | 可用于 EAD（违约风险暴露）模型 |
| LABEL | 标签字段 |
| SPLIT | 用于样本时间切分 |

---

## 一、借款人基本信息（Borrower Profile）

| 字段 | 类型 | 业务含义 | 可用性 |
|---|---|---|---|
| annual_inc | 数值 | 年收入（美元） | PD-Y |
| emp_title | 文本 | 工作职称 | PD-Y（需处理） |
| emp_length | 类别 | 工作年限 | PD-Y |
| home_ownership | 类别 | 住房状况（RENT/OWN/MORTGAGE） | PD-Y |
| verification_status | 类别 | 收入验证状态 | PD-Y |
| zip_code | 文本 | 邮编前3位 | PD-Y（需处理） |
| addr_state | 类别 | 所在州 | PD-Y |
| dti | 数值 | 负债收入比（%） | PD-Y |
| application_type | 类别 | 申请类型（个人/联合） | PD-Y |
| title | 文本 | 贷款标题 | PD-Y（需处理） |
| annual_inc_joint | 数值 | 联合申请人年收入 | PD-Y |
| dti_joint | 数值 | 联合申请人DTI | PD-Y |

## 二、贷款特征信息（Loan Characteristics）

| 字段 | 类型 | 业务含义 | 可用性 |
|---|---|---|---|
| loan_amnt | 数值 | 借款金额 | PD-Y, EAD |
| funded_amnt | 数值 | 实际放款金额 | PD-N（平台决定） |
| funded_amnt_inv | 数值 | 投资人投资金额 | PD-N |
| term | 类别 | 贷款期限（36/60个月） | PD-Y |
| int_rate | 数值 | 年化利率（%） | PD-N（内生性） |
| installment | 数值 | 月还款额 | PD-Y（需注意） |
| grade | 类别 | 贷款等级（A-G） | PD-N（平台模型输出） |
| sub_grade | 类别 | 贷款子等级 | PD-N（平台模型输出） |
| purpose | 类别 | 借款目的 | PD-Y |
| issue_d | 日期 | 放款日期 | SPLIT |
| initial_list_status | 类别 | 上线方式 | PD-N |
| url | 文本 | 详情页链接 | 不入模 |
| desc | 文本 | 贷款描述 | 不入模 |

## 三、征信报告信息（Credit Bureau Data）

| 字段 | 类型 | 业务含义 | 可用性 |
|---|---|---|---|
| fico_range_low | 数值 | FICO分下限 | PD-Y |
| fico_range_high | 数值 | FICO分上限 | PD-Y |
| earliest_cr_line | 日期 | 最早信用记录日期 | PD-Y（衍生特征） |
| open_acc | 数值 | 当前未结清账户数 | PD-Y |
| total_acc | 数值 | 总账户数 | PD-Y |
| pub_rec | 数值 | 公共不良记录数 | PD-Y |
| pub_rec_bankruptcies | 数值 | 公共破产记录数 | PD-Y |
| revol_bal | 数值 | 循环信用余额 | PD-Y |
| revol_util | 数值 | 循环信用利用率（%） | PD-Y |
| delinq_2yrs | 数值 | 近2年逾期次数 | PD-Y |
| inq_last_6mths | 数值 | 近6个月征信查询次数 | PD-Y |
| mths_since_last_delinq | 数值 | 距上次逾期月数 | PD-Y |
| mths_since_last_record | 数值 | 距上次不良记录月数 | PD-Y |
| collections_12_mths_ex_med | 数值 | 近12个月催收次数 | PD-Y |
| acc_now_delinq | 数值 | 当前逾期账户数 | PD-Y |
| tot_coll_amt | 数值 | 催收总金额 | PD-Y |
| tot_cur_bal | 数值 | 所有账户当前余额合计 | PD-Y |
| total_rev_hi_lim | 数值 | 循环信用总额度 | PD-Y |
| mort_acc | 数值 | 按揭账户数 | PD-Y |
| num_accts_ever_120_pd | 数值 | 逾期120天+的账户数 | PD-Y |
| num_actv_bc_tl | 数值 | 活跃银行卡数 | PD-Y |
| num_actv_rev_tl | 数值 | 活跃循环信用账户数 | PD-Y |
| num_bc_sats | 数值 | 正常银行卡数 | PD-Y |
| num_bc_tl | 数值 | 银行卡总数 | PD-Y |
| num_il_tl | 数值 | 分期贷款账户总数 | PD-Y |
| num_op_rev_tl | 数值 | 开放循环信用账户数 | PD-Y |
| num_rev_accts | 数值 | 循环信用账户总数 | PD-Y |
| num_rev_tl_bal_gt_0 | 数值 | 余额>0的循环信用账户数 | PD-Y |
| num_sats | 数值 | 正常账户数 | PD-Y |
| num_tl_120dpd_2m | 数值 | 近2月逾期120天+账户数 | PD-Y |
| num_tl_30dpd | 数值 | 当前逾期30天+账户数 | PD-Y |
| num_tl_90g_dpd_24m | 数值 | 近24月逾期90天+账户数 | PD-Y |
| num_tl_op_past_12m | 数值 | 近12月新开账户数 | PD-Y |
| pct_tl_nvr_dlq | 数值 | 从未逾期的账户占比（%） | PD-Y |
| percent_bc_gt_75 | 数值 | 信用卡利用率>75%的比例 | PD-Y |
| tax_liens | 数值 | 税收留置权数 | PD-Y |
| total_bal_ex_mort | 数值 | 除按揭外总余额 | PD-Y |
| total_bc_limit | 数值 | 信用卡总额度 | PD-Y |
| total_il_high_credit_limit | 数值 | 分期贷款总授信额度 | PD-Y |

## 四、贷后表现信息（Post-Origination Data）

> ⚠️ 以下字段在 PD 建模中 **绝对禁止使用**（数据泄露）

| 字段 | 类型 | 业务含义 | 可用性 |
|---|---|---|---|
| loan_status | 类别 | 贷款状态 | LABEL |
| total_pymnt | 数值 | 总还款金额 | PD-N, LGD |
| total_pymnt_inv | 数值 | 投资人收到的还款总额 | PD-N |
| total_rec_prncp | 数值 | 已回收本金 | PD-N, LGD |
| total_rec_int | 数值 | 已回收利息 | PD-N, LGD |
| total_rec_late_fee | 数值 | 逾期罚金 | PD-N |
| recoveries | 数值 | 核销后回收金额 | PD-N, LGD |
| collection_recovery_fee | 数值 | 催收费用 | PD-N |
| last_pymnt_d | 日期 | 最后还款日期 | PD-N |
| last_pymnt_amnt | 数值 | 最后还款金额 | PD-N |
| last_credit_pull_d | 日期 | 最后征信查询日期 | PD-N |
| last_fico_range_high | 数值 | 最近FICO分上限 | PD-N |
| last_fico_range_low | 数值 | 最近FICO分下限 | PD-N |
| out_prncp | 数值 | 剩余未还本金 | PD-N, EAD |
| out_prncp_inv | 数值 | 投资人对应剩余未还本金 | PD-N |
