# WOE 分箱与 IV 变量筛选技术白皮书 (Step 8)

> **文档定位**：记录评分卡核心建模技术：WOE (Weight of Evidence) 证据权重编码、IV (Information Value) 信息值评估体系、最优单调分箱约束与四轮变量筛选流水线。

---

## 一、WOE 与 IV 核心数学公式

### 1. WOE (Weight of Evidence)
对于特征 $X$ 的第 $i$ 个分箱（Bin）：

$$\text{WOE}_i = \ln \left( \frac{\text{Bad}_i / \text{Bad}_{\text{total}}}{\text{Good}_i / \text{Good}_{\text{total}}} \right) = \ln \left( \frac{P(X \in \text{Bin}_i \mid Y=1)}{P(X \in \text{Bin}_i \mid Y=0)} \right)$$

- **$\text{WOE}_i > 0$**：该箱内坏人占比高于好人占比，表示**高风险分箱**（违约倾向强）。
- **$\text{WOE}_i < 0$**：该箱内好人占比高于坏人占比，表示**低风险安全分箱**。
- **$\text{WOE}_i = 0$**：该箱好坏比例与总体一致，无风险区分度。

---

### 2. IV (Information Value)
IV 衡量该特征对好坏样本的**整体区分能力（信息量贡献）**：

$$\text{IV} = \sum_{i=1}^k \left( \frac{\text{Bad}_i}{\text{Bad}_{\text{total}}} - \frac{\text{Good}_i}{\text{Good}_{\text{total}}} \right) \times \text{WOE}_i$$

#### 行业 IV 判断标准：
| IV 取值区间 | 预测能力定性 | 银行评分卡处理策略 |
|---|---|---|
| $\text{IV} < 0.02$ | **无预测能力 (Unpredictive)** | 淘汰，剔除入模池 |
| $0.02 \le \text{IV} < 0.1$ | **弱预测能力 (Weak)** | 结合业务意义选择性保留 |
| $0.1 \le \text{IV} < 0.3$ | **中等预测能力 (Medium)** | ⭐ 评分卡主力特征 |
| $0.3 \le \text{IV} \le 0.5$ | **强预测能力 (Strong)** | ⭐⭐ 评分卡黄金特征 |
| $\text{IV} > 0.5$ | **极强 / 疑似过拟合** | 需重点排查是否存在未来信息泄露 |

---

## 二、六大分箱方法全景对比

| 分箱方法 | 核心原理 | 优点 | 缺点 | 适用场景 |
|---|---|---|---|---|
| **等宽分箱 (Equal Width)** | 按数值区间跨度均分 | 简单直观 | 对偏态数据极差，易产生空箱 | 数据均匀分布时 |
| **等频分箱 (Equal Frequency)** | 按分位数每箱样本量一致 | 每箱样本量均匀 | 无法保证坏账率单调性 | EDA 阶段观察 |
| **卡方分箱 (Chi-Merge)** | 自底向上根据相邻箱卡方统计量合并 | 保留统计差异显著性 | 容易受微小波动破坏单调性 | 传统评分卡 |
| **决策树分箱 (Decision Tree)** | 按照基尼系数或信息增益切分 | 自动最大化区分度 | 易在叶子节点过拟合 | 树模型前处理 |
| **最优分箱 (`optbinning`)** | **混合整数规划 (MIP) 约束优化** | **自动保证单调性、控制最小箱占比与最大箱数，全球最佳实践** | 计算复杂度相对较高 | **现代银行评分卡 (本项目选用)** |
| **手动业务分箱 (Expert Rule)** | 业务专家按行业门槛手工划定 | 业务解释性 100% 完美 | 耗费人力，难达数学最优 | 政策准入规则 |

---

## 三、最终精选入模特征清单 (22 个)

经 IV 初筛 $\to$ 相关性截断 ($|r| \le 0.7$) $\to$ VIF 迭代筛选 ($\text{VIF} \le 5.0$)，最终确定的 22 个入模特征如下：
1. `term_woe` (IV=0.2391)
2. `loan_to_income_woe` (IV=0.1261)
3. `fico_range_low_woe` (IV=0.1107)
4. `acc_open_past_24mths_woe` (IV=0.0835)
5. `dti_woe` (IV=0.0766)
6. `bc_open_to_buy_woe` (IV=0.0563)
7. `verification_status_woe` (IV=0.0492)
8. `avg_cur_bal_woe` (IV=0.0449)
9. `mo_sin_rcnt_tl_woe` (IV=0.0405)
10. `loan_amnt_woe` (IV=0.0359)
11. `mths_since_recent_inq_woe` (IV=0.0357)
12. `mo_sin_rcnt_rev_tl_op_woe` (IV=0.0353)
13. `mths_since_recent_bc_woe` (IV=0.0329)
14. `num_rev_tl_bal_gt_0_woe` (IV=0.0328)
15. `annual_inc_woe` (IV=0.0324)
16. `percent_bc_gt_75_woe` (IV=0.0324)
17. `mort_to_total_acc_ratio_woe` (IV=0.0319)
18. `revol_util_woe` (IV=0.0272)
19. `inq_last_6mths_woe` (IV=0.0271)
20. `total_rev_hi_lim_woe` (IV=0.0271)
21. `mo_sin_old_rev_tl_op_woe` (IV=0.0226)
22. `home_ownership_woe` (IV=0.0213)
