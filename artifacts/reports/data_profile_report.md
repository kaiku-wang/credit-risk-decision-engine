# LendingClub 数据集概况报告

> 自动生成于 2026-08-12 01:24:06


## 基本信息

| 指标 | 值 |
|---|---|
| 总行数 | 2,260,701 |
| 总列数 | 151 |
| 内存占用 | 3138.4 MB |
| 生成时间 | 2026-08-12 01:24:06 |

## 数据类型分布

| 指标 | 值 |
|---|---|
| 数值型 (float64/int64) | 113 |
| 文本型 (object) | 38 |
| 其他类型 | 0 |

## 缺失值概况

| 指标 | 值 |
|---|---|
| 有缺失值的列数 | 150 |
| 完全无缺失的列数 | 1 |
| 缺失率超过50%的列数 | 44 |
| 缺失率超过80%的列数 | 39 |

## 标签字段 (loan_status)

| 指标 | 值 |
|---|---|
| Fully Paid | 1,076,751 (47.6%) |
| Current | 878,317 (38.9%) |
| Charged Off | 268,559 (11.9%) |
| Late (31-120 days) | 21,467 (0.9%) |
| In Grace Period | 8,436 (0.4%) |
| Late (16-30 days) | 4,349 (0.2%) |
| Does not meet the credit policy. Status:Fully Paid | 1,988 (0.1%) |
| Does not meet the credit policy. Status:Charged Off | 761 (0.0%) |
| Default | 40 (0.0%) |

## 时间范围

| 指标 | 值 |
|---|---|
| 最早放款日期 | 2007-06-01 |
| 最晚放款日期 | 2018-12-01 |

## 缺失率 Top 20 字段

| 指标 | 值 |
|---|---|
| member_id | 100.0% |
| orig_projected_additional_accrued_interest | 99.6% |
| hardship_reason | 99.5% |
| hardship_payoff_balance_amount | 99.5% |
| hardship_last_payment_amount | 99.5% |
| payment_plan_start_date | 99.5% |
| hardship_type | 99.5% |
| hardship_status | 99.5% |
| hardship_start_date | 99.5% |
| deferral_term | 99.5% |
| hardship_amount | 99.5% |
| hardship_dpd | 99.5% |
| hardship_loan_status | 99.5% |
| hardship_length | 99.5% |
| hardship_end_date | 99.5% |
| settlement_status | 98.5% |
| debt_settlement_flag_date | 98.5% |
| settlement_term | 98.5% |
| settlement_percentage | 98.5% |
| settlement_date | 98.5% |