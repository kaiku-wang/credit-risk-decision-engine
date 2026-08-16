# 个人信贷风控决策引擎 — 学习日志与执行铁律

> **【核心执行铁律与防错记忆（最高优先级）】**：
> 1. **严禁省略任何计划内容**：每个 Step 必须严格执行 `implementation_plan.md` 中规划的每一个技术点、深度数学推导、工程实现与交付物（如 Notebook、图表、报告）。
> 2. **动手前逐项核对（Pre-check）**：在开始每个 Step 前，必须先完整读取计划中对应章节的所有要求，逐条拉出 Checklist。
> 3. **9 大标准讲义模块强制成型**：
>    - 🏦 行业真实场景（银行/消金日常 SOP）
>    - 📖 业务知识讲解（业务逻辑与背景）
>    - 🔧 技术知识讲解（通用方法论与对比）
>    - 🔬 深度知识扩展（算法原理、严格数学公式推导、代码底层实现）
>    - 💻 代码实现与实操验证
>    - 📊 产出与验证
>    - 🎤 面试讲法与答题模板
>    - ❓ 知识自检题
>    - 🔗 与下一步逻辑衔接
> 4. **先执行数据获取真实事实，再输出讲义**：确保讲义中所有数据点均由代码真实计算得出。

---

## 阶段一：业务认知与数据基础（Phase 1: Step 1 ~ Step 5）

### Step 1: 信贷风控业务全景与项目定位（已完成）
- 学习了信贷生命周期的 7 个环节（获客 → 申请 → 审批 → 放款 → 贷中 → 催收 → 核销）
- 掌握了 A/B/C 三张评分卡的区别与生命周期定位
- 掌握了风控核心矛盾：通过率 vs 坏账率（Risk-Return Trade-off）
- 深入理解了巴塞尔协议 II/III 对银行资本充足率与 PD/LGD/EAD 的监管要求
- 明确了贷前审批系统四层决策链（反欺诈 → 准入规则 → 信用评分卡 → 额度与定价策略引擎）

### Step 2: 项目初始化与结构搭建（已完成）
- 搭建了企业级 `src` layout 项目架构与 8 大模块
- 实现了统一集中式 YAML 配置管理系统 (`configs/config.yaml`)
- 实现了工业级彩色控制台与按日期分流的文件日志系统 (`src/utils/logger.py`)
- 完成了 PEP 621 规范的 `pyproject.toml` 元数据与基础依赖环境构建

### Step 3: LendingClub 数据集深度解读（已完成）
- 深入剖析了 LendingClub P2P 商业模式与平台评级机制
- 建立了全量 151 字段的四大类标准数据字典 (`docs/data_dictionary.md`)
- 实现了大数据集 CSV 到 Parquet 的 5 倍压缩存储与高速读取 (`load_credit_data.py`)
- 生成了全量 226 万条样本的数据质量概况报告 (`artifacts/reports/data_profile_report.md`)

### Step 4: 贷前可用性分析与数据泄露排查（已完成）
- 建立了业务时间线原则（$T_0$ 原则）
- 剔除了 48 个高危未来函数变量、贷后还款催收字段、平台内生性定价字段（`grade`, `int_rate`）与全空列
- 深度掌握了数据泄露三大学术流派（Target Leakage / Train-Test Contamination / Temporal Leakage）与 5 步排查 SOP
- 产出了 151 字段全量审查报告与纯净数据集 `lending_club_cleaned_no_leakage.parquet` (103 个安全可用字段)

### Step 5: Bad Label 定义与样本设计（已完成）
- 深入掌握了信贷样本定义三大分析工具：**迁徙率分析 (Roll Rate)**、**账龄分析 (Vintage)** 与 **表现期 (Performance Window)**
- 彻底搞懂了为什么在贷中未结清客户（`Current`）存在右删失，必须从 A 卡训练集中排除
- 掌握了跨时间切分（OOT）的业务必要性，完成了 Train (2007-2015, 82.6W)、Valid (2016, 29.3W)、OOT (2017-2018, 22.5W) 的切分与持久化
- 深度推导了**样本选择偏差（Selection Bias）**与**拒绝推断（Reject Inference）**的 5 大核心方法（Hard Cutoff、Parcelling、Fuzzy Augmentation、Heckman Two-Stage 逆米尔斯比率数学推导、半监督伪标签法）

---

## 阶段二：探索性分析与特征工程（Phase 2: Step 6 ~ Step 9）

### Step 6: 信贷数据探索性分析 EDA（已完成）
- 在 82.6 万训练集上完成了缺失值机制归因（MCAR / MAR / MNAR）、好坏客群分布差异与 IQR 盖帽分析
- 揭秘了信贷风控经典的“收入验证（`verification_status`）逆选择现象”
- 完成了历年宏观周期时间漂移分析（2007-2015 放款规模与坏账率演化）
- **严格推导了方差膨胀因子（VIF）数学公式（$VIF_j = \frac{1}{1-R_j^2}$）**，并对核心变量进行了多重共线性严格诊断
- 交付了交互式 Jupyter Notebook (`notebooks/01_credit_eda.ipynb`) 与全套 6 张高清可视化图表
