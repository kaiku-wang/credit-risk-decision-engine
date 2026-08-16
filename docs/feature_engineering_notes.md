# 信贷特征工程与衍生变量技术说明书 (Step 7)

> **文档版本**：v1.0 | **生成时间**：2026-08-16 19:58:06

## 一、衍生特征清单与业务构建逻辑

| 衍生特征名 | 数据类型 | 原始来源字段 | 业务含义与风控逻辑 |
|---|---|---|---|
| `emp_length_years` | `float64` | `emp_length` | 借款人工龄连续数值化（0~10年），衡量工作稳定性 |
| `term_months` | `float64` | `term` | 贷款期限数值化（36 或 60 个月），衡量还款周期长短 |
| `credit_hist_months` | `float64` | `issue_d`, `earliest_cr_line` | **信用历史长度（月数）**：放款时刻与最早开户日期的月份跨度，历史越长信用沉淀越稳 |
| `fico_avg` | `float64` | `fico_range_low`, `fico_range_high` | **FICO 综合信用评分**：申请时信用分上下限均值 |
| `installment_to_income` | `float64` | `installment`, `annual_inc` | **月偿债收入比**：每月月供占月收入比例，衡量月度现金流断裂风险 |
| `loan_to_income` | `float64` | `loan_amnt`, `annual_inc` | **总借款年收入比**：借款本金占总年收入比例，衡量宏观杠杆率 |
| `revol_bal_to_income` | `float64` | `revol_bal`, `annual_inc` | **循环负债年收入比**：信用卡等短期循环负债占年收入比 |
| `revol_util_derived` | `float64` | `revol_bal`, `total_rev_hi_lim` | **自算循环额度利用率**：实际未还余额 / 授信总额度 |
| `open_to_total_acc_ratio`| `float64` | `open_acc`, `total_acc` | **未结清账户占比**：当前在贷账户数占历史总账户数比例，衡量当前信用活跃负荷 |
| `active_bc_to_total_bc_ratio`| `float64` | `num_actv_bc_tl`, `num_bc_tl` | **活跃银行卡占比**：活跃信用卡账户占总信用卡账户比例 |
| `inq_to_open_acc_ratio` | `float64` | `inq_last_6mths`, `open_acc` | **单账户查询饥渴度**：近期硬查询次数与已开立账户比，识别急剧恶化的多头借贷 |
| `mort_to_total_acc_ratio`| `float64` | `mort_acc`, `total_acc` | **按揭资产账户占比**：按揭贷款占总账户比，衡量优质抵押资产占比 |
| `log_annual_inc` | `float64` | `annual_inc` | 年收入对数变换，消除长尾偏态分布对线性模型的影响 |
| `log_revol_bal` | `float64` | `revol_bal` | 循环信用余额对数变换 |
| `log_tot_cur_bal` | `float64` | `tot_cur_bal` | 总资产余额对数变换 |

## 二、数据集处理前后维度对照

- **处理前维度**：104 列
- **新增衍生特征数**：15 个
- **处理后总维度**：119 列
- **持久化文件**：`train_fe.parquet` (826,606 条), `valid_fe.parquet` (293,105 条), `oot_fe.parquet` (225,639 条)
