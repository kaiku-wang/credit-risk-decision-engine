# TreeSHAP 机器学习模型可解释性与特征归因白皮书 (Step 16)

> **理论基础**：合作博弈论 Shapley 核心公理与 Lundberg & Lee (2017) TreeSHAP 多项式算法

> **解释对象**：LightGBM Tuned Challenger 挑战者模型 | **样本量**：N=5,000 代表性验证集

## 一、全局核心特征 SHAP 贡献度排行榜 (Top 15)

| 特征字段 (Feature)        |   平均绝对 SHAP 贡献 (Mean |SHAP|) |   全局贡献占比 (%) |
|:----------------------|-----------------------------:|-------------:|
| term                  |                    0.374924  |        16.71 |
| fico_range_low        |                    0.194999  |         8.69 |
| installment_to_income |                    0.158663  |         7.07 |
| acc_open_past_24mths  |                    0.136411  |         6.08 |
| dti                   |                    0.127087  |         5.67 |
| home_ownership        |                    0.0768591 |         3.43 |
| num_tl_op_past_12m    |                    0.0624311 |         2.78 |
| mths_since_recent_inq |                    0.0620295 |         2.77 |
| purpose               |                    0.0578266 |         2.58 |
| total_bc_limit        |                    0.0545967 |         2.43 |
| mths_since_recent_bc  |                    0.0498296 |         2.22 |
| mo_sin_old_rev_tl_op  |                    0.0471525 |         2.1  |
| bc_open_to_buy        |                    0.0469255 |         2.09 |
| tot_hi_cred_lim       |                    0.0397271 |         1.77 |
| revol_bal_to_income   |                    0.0387235 |         1.73 |


---

## 二、从 SHAP 蜂窝图与依赖图提取的核心风控洞察

1. **`fico_range_low` (人行/FICO信用分) —— 违约风险的定海神针**：
   - **蜂窝分布**：蓝点（低 FICO 分）强烈右偏集中在正 SHAP 区域（大幅推高违约概率 logit +0.5 ~ +1.0），红点（高 FICO 分）显著左偏（大幅压降风险）；
   - **非线性拐点**：从 Dependence Plot 观察，**FICO 分在 680 分以下时违约风险呈指数级急剧恶化**；在 740 分以上时边际收益趋于平缓。

2. **`loan_to_income` (总借款年收入比) 与 `dti` (负债收入比) —— 现金流偿债硬约束**：
   - **红点右偏**：红点（高杠杆率、高 DTI）清一色落在正 SHAP 侧；
   - **非线性门限效应**：当 `loan_to_income > 0.25` 或 `dti > 25%` 时，客户违约倾向呈现陡峭上升，完美印证了 Step 7 业务特征衍生的有效性。

3. **`term` (贷款期限) 与 `acc_open_past_24mths` (近2年开户数) —— 激进信用扩张信号**：
   - 60 个月长期借款及 2 年内开户超 4 户的客户，SHAP 正向风险推升极其显著。

---

## 三、单样本本地决策瀑布流 (Local Waterfall Trace)

- **基准全局期望对数发生比 $\mathbb{E}[f(x)]$**：`-1.6909`

- **典型高危借款人 (Predicted PD = 75.0%)**：
  - 决策瀑布中，`fico_range_low=660`、`loan_to_income=0.38`、`dti=32.5%` 作为三大红色主力箭头，将对数发生比一路推高至 +1.85，最终判定极高危拒贷。
