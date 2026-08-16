# 信贷风控四轮变量筛选 (Variable Selection) 报告 (Step 8)

> **筛选体系**：IV 信息量初筛 $\to$ 相关性截断 $\to$ VIF 迭代共线性剔除 $\to$ 业务合规审查

## 📊 四轮筛选漏斗概览

- **初始候选特征数**：97 个
- **第 1 轮 (IV >= 0.02 筛选后)**：39 个 (淘汰 58 个弱特征)
- **第 2 轮 (相关性 |r| <= 0.70 筛选后)**：24 个 (淘汰 15 个冗余特征)
- **第 3 轮 (VIF <= 5.0 迭代筛选后)**：24 个 (淘汰 0 个多重共线性特征)
- **最终通过审查入模的核心特征数**：**24 个**

## 🏆 最终入选评分卡的核心特征清单 (Top Features)

| woe_feature                     | raw_feature                 |     iv |
|:--------------------------------|:----------------------------|-------:|
| term_woe                        | term                        | 0.2394 |
| fico_range_low_woe              | fico_range_low              | 0.1329 |
| loan_to_income_woe              | loan_to_income              | 0.1253 |
| dti_woe                         | dti                         | 0.0791 |
| acc_open_past_24mths_woe        | acc_open_past_24mths        | 0.0757 |
| bc_open_to_buy_woe              | bc_open_to_buy              | 0.0624 |
| verification_status_woe         | verification_status         | 0.0535 |
| avg_cur_bal_woe                 | avg_cur_bal                 | 0.0486 |
| mo_sin_rcnt_tl_woe              | mo_sin_rcnt_tl              | 0.0407 |
| mort_to_total_acc_ratio_woe     | mort_to_total_acc_ratio     | 0.0376 |
| annual_inc_woe                  | annual_inc                  | 0.0358 |
| loan_amnt_woe                   | loan_amnt                   | 0.0346 |
| percent_bc_gt_75_woe            | percent_bc_gt_75            | 0.0333 |
| total_rev_hi_lim_woe            | total_rev_hi_lim            | 0.0332 |
| mo_sin_rcnt_rev_tl_op_woe       | mo_sin_rcnt_rev_tl_op       | 0.0305 |
| mths_since_recent_inq_woe       | mths_since_recent_inq       | 0.0305 |
| mths_since_recent_bc_woe        | mths_since_recent_bc        | 0.0302 |
| revol_util_woe                  | revol_util                  | 0.0271 |
| num_actv_rev_tl_woe             | num_actv_rev_tl             | 0.027  |
| mo_sin_old_rev_tl_op_woe        | mo_sin_old_rev_tl_op        | 0.0265 |
| home_ownership_woe              | home_ownership              | 0.0234 |
| inq_last_6mths_woe              | inq_last_6mths              | 0.0218 |
| purpose_woe                     | purpose                     | 0.0205 |
| active_bc_to_total_bc_ratio_woe | active_bc_to_total_bc_ratio | 0.0201 |


---

## 🚫 第 2 轮及第 3 轮淘汰特征原因明细 (部分)

| 淘汰特征 | IV 值 | 淘汰原因说明 |
|---|---|---|
| `term_months_woe` | 0.2394 | 与已保留特征 `term_woe` (IV=0.2394) 高度相关 (|r|=1.00 > 0.7) |
| `fico_range_high_woe` | 0.1329 | 与已保留特征 `fico_range_low_woe` (IV=0.1329) 高度相关 (|r|=1.00 > 0.7) |
| `fico_avg_woe` | 0.1329 | 与已保留特征 `fico_range_low_woe` (IV=0.1329) 高度相关 (|r|=1.00 > 0.7) |
| `installment_to_income_woe` | 0.0854 | 与已保留特征 `loan_to_income_woe` (IV=0.1253) 高度相关 (|r|=0.92 > 0.7) |
| `num_tl_op_past_12m_woe` | 0.0553 | 与已保留特征 `acc_open_past_24mths_woe` (IV=0.0757) 高度相关 (|r|=0.71 > 0.7) |
| `tot_hi_cred_lim_woe` | 0.0467 | 与已保留特征 `avg_cur_bal_woe` (IV=0.0486) 高度相关 (|r|=0.81 > 0.7) |
| `total_bc_limit_woe` | 0.0441 | 与已保留特征 `bc_open_to_buy_woe` (IV=0.0624) 高度相关 (|r|=0.77 > 0.7) |
| `log_tot_cur_bal_woe` | 0.0428 | 与已保留特征 `avg_cur_bal_woe` (IV=0.0486) 高度相关 (|r|=0.79 > 0.7) |
| `tot_cur_bal_woe` | 0.0427 | 与已保留特征 `avg_cur_bal_woe` (IV=0.0486) 高度相关 (|r|=0.82 > 0.7) |
| `log_annual_inc_woe` | 0.0358 | 与已保留特征 `annual_inc_woe` (IV=0.0358) 高度相关 (|r|=1.00 > 0.7) |