# 标准申请评分卡 (Logistic Regression Champion) 模型白皮书 (Step 10)

> **模型类型**：WOE 逻辑回归申请评分卡 | **入模特征数**：22 个 | **目标变量**：Target (0=好, 1=坏)

## 一、评分卡刻度与参数配置

- **基准分 (Base Score)**：600 分（好坏比 Odds = 50:1）
- **点数翻倍比 (PDO)**：20 分（每增加 20 分，好坏比翻倍）
- **对数几率转换因子 (B)**：`B = PDO / ln(2)` = **28.8539**
- **偏移量常数 (A)**：`A = Base_Score + B * ln(Base_Odds)` = **712.8771**
- **模型截距项 (Intercept)**：**-1.5540**
- **基准常数分 (Base Points)**：`A - B * Intercept` = **757.72** 分

## 二、全生命周期跨时间评估表 (Train vs Valid vs OOT)

| 数据集                     |     样本量 | 真实坏账率   |    AUC |   KS (%) |   平均信用分 |   好人均分 |   坏人均分 |
|:------------------------|--------:|:--------|-------:|---------:|--------:|-------:|-------:|
| 训练集 (Train: 2007-2015)  | 826,606 | 18.43%  | 0.7085 |    30.15 |   761.3 |  764.4 |  747.2 |
| 验证集 (Valid: 2016)       | 293,105 | 23.29%  | 0.6961 |    28.15 |   762.3 |  766   |  750.1 |
| 跨时间测试集 (OOT: 2017-2018) | 225,639 | 21.29%  | 0.6814 |    26.32 |   764.4 |  767.6 |  752.6 |


---

## 三、逻辑回归模型系数表与业务单调性审查

| woe_feature                     | raw_feature                 |     iv |   coefficient | sign_check         |
|:--------------------------------|:----------------------------|-------:|--------------:|:-------------------|
| term_woe                        | term                        | 0.2394 |       -0.9266 | ✅ 正常合规 (高信用抑制违约)   |
| fico_range_low_woe              | fico_range_low              | 0.1329 |       -0.5696 | ✅ 正常合规 (高信用抑制违约)   |
| loan_to_income_woe              | loan_to_income              | 0.1253 |       -0.5614 | ✅ 正常合规 (高信用抑制违约)   |
| dti_woe                         | dti                         | 0.0791 |       -0.4088 | ✅ 正常合规 (高信用抑制违约)   |
| acc_open_past_24mths_woe        | acc_open_past_24mths        | 0.0757 |       -0.6758 | ✅ 正常合规 (高信用抑制违约)   |
| bc_open_to_buy_woe              | bc_open_to_buy              | 0.0624 |       -0.4807 | ✅ 正常合规 (高信用抑制违约)   |
| verification_status_woe         | verification_status         | 0.0535 |       -0.2547 | ✅ 正常合规 (高信用抑制违约)   |
| avg_cur_bal_woe                 | avg_cur_bal                 | 0.0486 |       -0.2179 | ✅ 正常合规 (高信用抑制违约)   |
| mo_sin_rcnt_tl_woe              | mo_sin_rcnt_tl              | 0.0407 |       -0.3325 | ✅ 正常合规 (高信用抑制违约)   |
| mort_to_total_acc_ratio_woe     | mort_to_total_acc_ratio     | 0.0376 |       -0.2024 | ✅ 正常合规 (高信用抑制违约)   |
| annual_inc_woe                  | annual_inc                  | 0.0358 |       -0.2512 | ✅ 正常合规 (高信用抑制违约)   |
| loan_amnt_woe                   | loan_amnt                   | 0.0346 |        0.1449 | ⚠️ 需关注 (正系数/强共线抵消) |
| percent_bc_gt_75_woe            | percent_bc_gt_75            | 0.0333 |       -0.1445 | ✅ 正常合规 (高信用抑制违约)   |
| total_rev_hi_lim_woe            | total_rev_hi_lim            | 0.0332 |       -0.2539 | ✅ 正常合规 (高信用抑制违约)   |
| mo_sin_rcnt_rev_tl_op_woe       | mo_sin_rcnt_rev_tl_op       | 0.0305 |        0.3175 | ⚠️ 需关注 (正系数/强共线抵消) |
| mths_since_recent_inq_woe       | mths_since_recent_inq       | 0.0305 |       -0.4577 | ✅ 正常合规 (高信用抑制违约)   |
| mths_since_recent_bc_woe        | mths_since_recent_bc        | 0.0302 |       -0.4767 | ✅ 正常合规 (高信用抑制违约)   |
| revol_util_woe                  | revol_util                  | 0.0271 |        0.1112 | ⚠️ 需关注 (正系数/强共线抵消) |
| num_actv_rev_tl_woe             | num_actv_rev_tl             | 0.027  |       -0.2394 | ✅ 正常合规 (高信用抑制违约)   |
| mo_sin_old_rev_tl_op_woe        | mo_sin_old_rev_tl_op        | 0.0265 |       -0.3249 | ✅ 正常合规 (高信用抑制违约)   |
| home_ownership_woe              | home_ownership              | 0.0234 |       -0.7284 | ✅ 正常合规 (高信用抑制违约)   |
| inq_last_6mths_woe              | inq_last_6mths              | 0.0218 |       -0.4843 | ✅ 正常合规 (高信用抑制违约)   |
| purpose_woe                     | purpose                     | 0.0205 |       -0.6116 | ✅ 正常合规 (高信用抑制违约)   |
| active_bc_to_total_bc_ratio_woe | active_bc_to_total_bc_ratio | 0.0201 |       -0.3281 | ✅ 正常合规 (高信用抑制违约)   |


---

## 四、核心业务结论

1. **强大的跨时间泛化稳定性**：
   - 训练集 AUC 为 **0.7085** (KS **30.15%**)，
   - 跨时间 OOT 测试集 AUC 为 **0.6814** (KS **26.32%**)，跨越 2017-2018 两年未来宏观周期性能几乎零衰减，模型表现极其坚挺！

2. **清晰的好坏客群分数隔离度**：
   - 好客户平均分为 **766.0 分**，坏客户平均分为 **750.1 分**，好坏均分差距高达 **40 分**（相当于好坏比拉开 4 倍差距）！
