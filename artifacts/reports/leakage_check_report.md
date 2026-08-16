# 数据泄露排查报告

> 总字段数: 151 | 总行数: 2,260,701


## 一、字段分类汇总

| 分类 | 数量 | 说明 |
|---|---|---|
| USABLE（可用） | 79 | 贷前合法可用，进入特征工程 |
| LEAKED_POST（贷后泄露） | 38 | 贷后数据，PD 建模禁用 |
| LEAKED_MODEL（模型输出泄露） | 7 | 平台模型输出，PD 建模禁用 |
| DROP_ID（无信息量） | 8 | ID / 文本 / 单值字段 |
| DROP_QUALITY（缺失率过高） | 17 | 缺失率 > 80% |
| LABEL（标签） | 1 | 目标变量 |
| SPLIT（切分） | 1 | 时间切分字段 |

## 二、可用字段清单（USABLE）

| # | 字段名 | 缺失率 |
|---|---|---|
| 1 | `acc_open_past_24mths` | 2.2% |
| 2 | `addr_state` | 0.0% |
| 3 | `all_util` | 38.3% |
| 4 | `annual_inc` | 0.0% |
| 5 | `application_type` | 0.0% |
| 6 | `avg_cur_bal` | 3.1% |
| 7 | `bc_open_to_buy` | 3.3% |
| 8 | `bc_util` | 3.4% |
| 9 | `chargeoff_within_12_mths` | 0.0% |
| 10 | `collections_12_mths_ex_med` | 0.0% |
| 11 | `delinq_2yrs` | 0.0% |
| 12 | `delinq_amnt` | 0.0% |
| 13 | `disbursement_method` | 0.0% |
| 14 | `dti` | 0.1% |
| 15 | `earliest_cr_line` | 0.0% |
| 16 | `emp_length` | 6.5% |
| 17 | `fico_range_high` | 0.0% |
| 18 | `fico_range_low` | 0.0% |
| 19 | `home_ownership` | 0.0% |
| 20 | `il_util` | 47.3% |
| 21 | `inq_fi` | 38.3% |
| 22 | `inq_last_12m` | 38.3% |
| 23 | `inq_last_6mths` | 0.0% |
| 24 | `loan_amnt` | 0.0% |
| 25 | `max_bal_bc` | 38.3% |
| 26 | `mo_sin_old_il_acct` | 6.2% |
| 27 | `mo_sin_old_rev_tl_op` | 3.1% |
| 28 | `mo_sin_rcnt_rev_tl_op` | 3.1% |
| 29 | `mo_sin_rcnt_tl` | 3.1% |
| 30 | `mort_acc` | 2.2% |
| 31 | `mths_since_last_delinq` | 51.2% |
| 32 | `mths_since_last_major_derog` | 74.3% |
| 33 | `mths_since_rcnt_il` | 40.3% |
| 34 | `mths_since_recent_bc` | 3.2% |
| 35 | `mths_since_recent_bc_dlq` | 77.0% |
| 36 | `mths_since_recent_inq` | 13.1% |
| 37 | `mths_since_recent_revol_delinq` | 67.3% |
| 38 | `num_accts_ever_120_pd` | 3.1% |
| 39 | `num_actv_bc_tl` | 3.1% |
| 40 | `num_actv_rev_tl` | 3.1% |
| 41 | `num_bc_sats` | 2.6% |
| 42 | `num_bc_tl` | 3.1% |
| 43 | `num_il_tl` | 3.1% |
| 44 | `num_op_rev_tl` | 3.1% |
| 45 | `num_rev_accts` | 3.1% |
| 46 | `num_rev_tl_bal_gt_0` | 3.1% |
| 47 | `num_sats` | 2.6% |
| 48 | `num_tl_120dpd_2m` | 6.8% |
| 49 | `num_tl_30dpd` | 3.1% |
| 50 | `num_tl_90g_dpd_24m` | 3.1% |
| 51 | `num_tl_op_past_12m` | 3.1% |
| 52 | `open_acc` | 0.0% |
| 53 | `open_acc_6m` | 38.3% |
| 54 | `open_act_il` | 38.3% |
| 55 | `open_il_12m` | 38.3% |
| 56 | `open_il_24m` | 38.3% |
| 57 | `open_rv_12m` | 38.3% |
| 58 | `open_rv_24m` | 38.3% |
| 59 | `pct_tl_nvr_dlq` | 3.1% |
| 60 | `percent_bc_gt_75` | 3.3% |
| 61 | `pub_rec` | 0.0% |
| 62 | `pub_rec_bankruptcies` | 0.1% |
| 63 | `purpose` | 0.0% |
| 64 | `pymnt_plan` | 0.0% |
| 65 | `revol_bal` | 0.0% |
| 66 | `revol_util` | 0.1% |
| 67 | `tax_liens` | 0.0% |
| 68 | `term` | 0.0% |
| 69 | `tot_coll_amt` | 3.1% |
| 70 | `tot_cur_bal` | 3.1% |
| 71 | `tot_hi_cred_lim` | 3.1% |
| 72 | `total_acc` | 0.0% |
| 73 | `total_bal_ex_mort` | 2.2% |
| 74 | `total_bal_il` | 38.3% |
| 75 | `total_bc_limit` | 2.2% |
| 76 | `total_cu_tl` | 38.3% |
| 77 | `total_il_high_credit_limit` | 3.1% |
| 78 | `total_rev_hi_lim` | 3.1% |
| 79 | `verification_status` | 0.0% |

## 三、泄露字段清单

### 贷后数据泄露（LEAKED_POST）

- `acc_now_delinq`
- `collection_recovery_fee`
- `debt_settlement_flag`
- `debt_settlement_flag_date`
- `deferral_term`
- `hardship_amount`
- `hardship_dpd`
- `hardship_end_date`
- `hardship_flag`
- `hardship_last_payment_amount`
- `hardship_length`
- `hardship_loan_status`
- `hardship_payoff_balance_amount`
- `hardship_reason`
- `hardship_start_date`
- `hardship_status`
- `hardship_type`
- `last_credit_pull_d`
- `last_fico_range_high`
- `last_fico_range_low`
- `last_pymnt_amnt`
- `last_pymnt_d`
- `next_pymnt_d`
- `orig_projected_additional_accrued_interest`
- `out_prncp`
- `out_prncp_inv`
- `payment_plan_start_date`
- `recoveries`
- `settlement_amount`
- `settlement_date`
- `settlement_percentage`
- `settlement_status`
- `settlement_term`
- `total_pymnt`
- `total_pymnt_inv`
- `total_rec_int`
- `total_rec_late_fee`
- `total_rec_prncp`

### 平台模型输出泄露（LEAKED_MODEL）

- `funded_amnt`
- `funded_amnt_inv`
- `grade`
- `initial_list_status`
- `installment`
- `int_rate`
- `sub_grade`

## 四、缺失率过高排除的字段（DROP_QUALITY）

| 字段名 | 缺失率 |
|---|---|
| `sec_app_mths_since_last_major_derog` | 98.4% |
| `sec_app_revol_util` | 95.3% |
| `revol_bal_joint` | 95.2% |
| `sec_app_chargeoff_within_12_mths` | 95.2% |
| `sec_app_collections_12_mths_ex_med` | 95.2% |
| `sec_app_earliest_cr_line` | 95.2% |
| `sec_app_fico_range_high` | 95.2% |
| `sec_app_fico_range_low` | 95.2% |
| `sec_app_inq_last_6mths` | 95.2% |
| `sec_app_mort_acc` | 95.2% |
| `sec_app_num_rev_accts` | 95.2% |
| `sec_app_open_acc` | 95.2% |
| `sec_app_open_act_il` | 95.2% |
| `verification_status_joint` | 94.9% |
| `dti_joint` | 94.7% |
| `annual_inc_joint` | 94.7% |
| `mths_since_last_record` | 84.1% |

## 五、单变量 AUC 异常检测

> 未发现异常高 AUC 的可用字段，泄露风险低。
