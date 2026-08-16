# 🏦 FinRisk AI: 企业级信贷风控决策中枢与全生命周期量化计量系统
> **An End-to-End Production-Grade Credit Risk Decisioning, Basel Capital Analytics & MLOps Engine**

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Basel III & IFRS 9](https://img.shields.io/badge/Compliance-Basel%20III%20%7C%20IFRS%209-success.svg)](https://www.bis.org/bcbs/)
[![ML Frameworks](https://img.shields.io/badge/Algorithms-LightGBM%20%7C%20XGBoost%20%7C%20Optuna%20%7C%20TreeSHAP-orange.svg)](https://lightgbm.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📖 项目全景概览 (Project Overview)

**FinRisk AI** 是一个按照国际商业银行新巴塞尔协议（Basel II/III）及国际财务报告准则第 9 号（IFRS 9）工业标准打造的**企业级信贷智能风控决策中枢与资产计量系统**。

本项目基于全量 **134.4 万笔真实信贷资产样本（42.4 亿美元总规模）**，完整攻坚并打通了从底层数据清洗、特征工程、传统合规评分卡、前沿 GBDT 树模型竞技、TreeSHAP 黑盒可解释性、巴塞尔三要素（PD/LGD/EAD）量化建模、预期信用损失（ECL）计量、授信审批双切点策略、千人千面 RAROC 风险定价，到毫秒级决策流水线与 Streamlit 交互式管理驾驶舱的**全流程商业闭环**。

```
                                  FinRisk AI 端到端系统架构图
                                  
  ┌─────────────────────────────────────────────────────────────────────────────────────────────┐
  │ 1. 数据与特征工程层 (Data & Feature Layer)                                                  │
  │    - 134.4W 真实样本时间截断划分 (82.6W Train / 29.3W Valid / 22.5W OOT)                    │
  │    - 15 个业务衍生特征 + 混合整数规划 (MIP) 最优分箱 + 4 轮严格变量筛选 (IV/Corr/VIF/单调性) │
  └──────────────────────────────────────────────┬──────────────────────────────────────────────┘
                                                 │
  ┌──────────────────────────────────────────────┴──────────────────────────────────────────────┐
  │ 2. 多模型竞技与可解释性层 (Modeling & Explainability Layer)                                  │
  │    - Baseline: 24 维逻辑回归千分制白盒评分卡 + 24 维 Adverse Action 合规拒绝原因码          │
  │    - Challenger: LightGBM / XGBoost / CatBoost 全量竞技 + Optuna TPE 贝叶斯超参数调优        │
  │    - Explainability: 基于博弈论 Shapley 四大公理的 TreeSHAP 全局依赖与单样本决策瀑布流归因  │
  └──────────────────────────────────────────────┬──────────────────────────────────────────────┘
                                                 │
  ┌──────────────────────────────────────────────┴──────────────────────────────────────────────┐
  │ 3. 巴塞尔资本协议与 IFRS 9 计量层 (Basel III & IFRS 9 Regulatory Capital)                   │
  │    - PD 模型: 保序回归绝对校准 + 10 级巴塞尔评级主标尺 (AAA ~ D) + Vasicek ASRF 监管资本公式 │
  │    - LGD 模型: 26.8W 违约已结清样本净清收率 + Two-Stage Hurdle 双阶段回归模型 (MAE 0.1480)   │
  │    - EAD 模型: 等额本息未还本金衰减曲线 + LightGBM 违约风险暴露率估计 (CCF)                  │
  │    - 预期损失全流程: 42.4 亿美元全行资产 IFRS 9 ECL 拨备 ($450.5M) 与 8% 核心资本 ($312.7M)  │
  └──────────────────────────────────────────────┬──────────────────────────────────────────────┘
                                                 │
  ┌──────────────────────────────────────────────┴──────────────────────────────────────────────┐
  │ 4. 商业策略与千人千面定价层 (Credit Policy & Risk-Based Pricing)                            │
  │    - 准入一票否决硬卡 (Knock-Out) + 边际利润最大化双切点软切点 (Auto-Approve/Review/Decline) │
  │    - 风险定价: Approved APR = FTP(3.5%) + OPEX(1.5%) + EL% + 12% * K (RAROC 资本精算)       │
  │    - 额度分配: 收入倍数阶梯法 × DSR 40% 偿债能力硬约束                                      │
  └──────────────────────────────────────────────┬──────────────────────────────────────────────┘
                                                 │
  ┌──────────────────────────────────────────────┴──────────────────────────────────────────────┐
  │ 5. 生产决策流水线与 MLOps 监控层 (Production Pipeline & Streamlit Dashboard)                 │
  │    - DAG 状态机决策流水线封装 (单笔 P50 延迟 14.95 ms, QPS 66+)                             │
  │    - MLOps 监控: 基于对称 KL 散度的跨期稳定性监控 (评分卡 PSI 0.0176 极稳) + 三色预警 SOP    │
  │    - Streamlit 交互式管理驾驶舱 (实时审批模拟器 / 主标尺大盘 / 策略前沿 / PSI 监控大屏)     │
  └─────────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 🏆 核心性能与业务指标对账表 (Key Benchmark Metrics)

| 核心模块 | 监控评估指标 | 实测数值 | 行业业务基准 / 意义说明 |
|---|---|---|---|
| **全量资产数据** | 样本总量 / 资产规模 | **1,344,418 笔 / $4,240.36 Million** | 82.6W 训练 + 29.3W 验证 + 22.5W OOT，行业级超大数据规模 |
| **基线评分卡** | 评分卡 AUC (Train / Valid / OOT) | **0.7085 / 0.6961 / 0.6814** | 1000 分制，MIP 最优分箱，单调性严格无翻转 |
| **GBDT 树模型** | LightGBM Tuned (Valid / OOT AUC) | **0.7163 / 0.7041** (Optuna 调优) | 显著击败线性基线，跨期泛化能力强 |
| **IFRS 9 拨备** | 组合预期信用损失准备金 (ECL) | **$450.50 Million (组合平均 EL% 10.62%)** | 10 级主标尺 AAA 级 1.31% 陡峭攀升至 D 级 29.36% |
| **巴塞尔资本** | 99.9% 风险加权资产 / 8% 核心资本 | **RWA $3,908.97M / 资本占用 $312.72M** | 基于 Vasicek ASRF 资本公式精算计提 |
| **授信策略收益** | Champion 平衡型策略净利润 | **$171.03 Million (增利 +$87.75M)** | 自动通过率 51.99%，复核率 23.36%，坏账率 25.19% |
| **单笔决策性能** | 端到端响应延迟 (Latency) | **P50 14.95 ms / P99 18.43 ms (QPS 66+)** | 零内存碎片化，满足银行业 < 50ms 严苛 SLA |
| **MLOps 稳定性** | 评分卡模型分跨期 PSI | **`0.0176` (🟢 极度稳定)** | 远低于 0.10 安全红线，21/24 个特征完全绿灯健康 |

---

## 🖥️ 交互式风控管理驾驶舱 (Streamlit Dashboard Showcase)

本项目提供了企业级 **Streamlit 交互式管理驾驶舱 (`app.py`)**，涵盖四大业务板块：

1. **🎯 实时信贷审批与智能决策模拟器**：支持一键加载超优、灰色临界、恶性拒贷典型进件，毫秒级输出评分卡分值、五维风险雷达图、评级、核准额度、APR 利率及 Adverse Action 合规拒绝原因码；
2. **🏛️ 巴塞尔 10 级资产主标尺与资本大盘**：集中呈现 42.4 亿美元资产大盘的违约率、损失率、利差净收益（NIM）与 IFRS 9 拨备分布；
3. **📈 授信审批策略矩阵与有效前沿回测**：展示保守型、平衡型与激进型策略的三分流占比与利润对比；
4. **🛡️ MLOps 群体稳定性 (PSI) 与特征漂移监控**：监控基准期与生产期的模型分与 24 个入模特征 CSI 漂移。

---

## 📂 项目模块与代码目录树 (Repository Structure)

```text
credit-risk-decision-engine/
├── app.py                          # 🚀 Streamlit 企业级交互式风控管理驾驶舱
├── configs/                        # ⚙️ 配置文件目录
│   ├── config.yaml                 # 全局项目参数与路径配置
│   ├── policy_rules.json           # 生产审批策略规则配置
│   └── pricing_rules.json          # 千人千面风险定价与额度规则配置
├── src/                            # 📦 核心算法与业务代码库
│   ├── data/                       # 数据预处理与样本切分
│   ├── features/                   # MIP 最优分箱与 WOE 变量筛选
│   ├── models/                     # 评分卡 / GBDT / PD / LGD / EAD 核心模型
│   │   ├── train_scorecard.py      # 白盒逻辑回归评分卡
│   │   ├── train_challengers.py    # LightGBM / XGBoost / CatBoost 竞技
│   │   ├── hyperparameter_tuning.py# Optuna 贝叶斯超参优化
│   │   ├── pd_model.py             # 违约概率 PD 校准与主标尺
│   │   ├── train_lgd_model.py      # Two-Stage Hurdle LGD 双模型
│   │   └── train_ead_model.py      # EAD 敞口与本金衰减模型
│   ├── interpretability/           # TreeSHAP 可解释性与因果归因
│   ├── evaluation/                 # Expected Loss 预期损失与巴塞尔资本计量
│   ├── strategy/                   # 授信审批策略 / RAROC 风险定价 / 决策流水线
│   │   ├── credit_policy.py        # 规则集与双切点策略
│   │   ├── pricing_and_limit.py    # 千人千面定价与 DSR 额度约束
│   │   ├── reason_codes.py         # 24 维合规 Adverse Action 原因码
│   │   └── decision_pipeline.py    # 生产级 DAG 决策流水线 (Sub-20ms)
│   ├── monitoring/                 # MLOps PSI/CSI 稳定性监控体系
│   └── utils/                      # 日志、计时器与通用辅助函数
├── artifacts/                      # 📊 训练产出物 (全量追踪)
│   ├── figures/                    # 20+ 高清可视化全景图表 (PNG)
│   ├── models/                     # 序列化持久化模型 (Joblib / JSON)
│   └── reports/                    # 30+ 数据分析、回测与技术白皮书 (CSV / Markdown)
├── docs/                           # 📚 深度技术文档与简历模板
├── tests/                          # 🧪 单元测试与基准压测
├── requirements.txt                # 依赖清单
└── README.md                       # 项目主文档
```

---

## 🚀 快速启动与本地运行指南 (Quick Start)

### 1. 克隆代码仓库并创建虚拟环境
```bash
git clone https://github.com/kaiku-wang/credit-risk-decision-engine.git
cd credit-risk-decision-engine

# 创建并激活 Python 虚拟环境
python -m venv venv
# Windows 激活:
.\venv\Scripts\activate
# Linux/Mac 激活:
# source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 启动 Streamlit 交互式风控管理驾驶舱
```bash
streamlit run app.py
```
终端将输出访问地址（默认 `http://localhost:8501`），在浏览器中即可体验完整的信贷风控决策模拟与资产监控！

### 3. 单笔实时决策流水线快速调用示例
```python
from src.strategy.decision_pipeline import CreditDecisionPipeline

# 初始化决策引擎流水线
pipeline = CreditDecisionPipeline(policy_mode="balanced")

# 模拟进件数据
applicant = {
    "loan_amnt": 30000.0,
    "term": " 36 months",
    "installment": 850.0,
    "annual_inc": 120000.0,
    "dti": 12.5,
    "fico_range_low": 760.0,
    "fico_range_high": 764.0,
    "acc_open_past_24mths": 2.0,
    "revol_bal": 8000.0,
    "tot_hi_cred_lim": 350000.0,
    "total_bc_limit": 45000.0,
    "purpose": "debt_consolidation"
}

# 运行实时审批决策
decision_result = pipeline.decide_single(applicant)
print("审批决策:", decision_result["decision"])
print("评分卡得分:", decision_result["scorecard"]["score"])
print("巴塞尔评级:", decision_result["risk_assessment"]["basel_rating"])
print("核准额度:", decision_result["commercial_terms"]["approved_limit"])
print("核准年化利率:", decision_result["commercial_terms"]["approved_apr_pct"], "%")
print("响应延迟:", decision_result["latency_ms"], "ms")
```

---

## 📄 开源许可证 (License)

本项目采用 [MIT License](LICENSE) 开源许可证。

---

## 👨‍💻 作者与联系方式 (Author & Contact)

- **作者**：Wang Pengkai (Kaiku Wang)
- **GitHub**：[@kaiku-wang](https://github.com/kaiku-wang)
- **Email**：wpk03wpk@gmail.com
- **专业领域**：量化风控算法 / 数据科学 / 机器学习 / 金融科技 (FinTech)
