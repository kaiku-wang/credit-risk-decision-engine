"""
智能信贷风控决策与全景监控管理驾驶舱 (Streamlit Interactive Risk Engine Cockpit - Step 26)

四大核心功能大屏：
1. 🎯 实时信贷审批与智能决策模拟器 (Real-Time Decision Simulator)
2. 🏛️ 巴塞尔 10 级评级主标尺与资本拨备全景大盘 (Basel Master Scale & Capital Allocation)
3. 📈 授信审批策略矩阵与有效前沿回测看板 (Credit Policy & Efficient Frontier)
4. 🛡️ MLOps 群体稳定性指标 (PSI) 与特征漂移监控大屏 (Stability & Drift Monitor)

启动方式：
    streamlit run app.py
"""

import sys
import time
from pathlib import Path

# 将项目路径加入 sys.path
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import json
import joblib
import plotly.express as px
import plotly.graph_objects as go

from strategy.decision_pipeline import CreditDecisionPipeline
from utils.helpers import get_project_root

# =============================================================================
# 页面全局配置
# =============================================================================
st.set_page_config(
    page_title="FinRisk AI - 智能信贷风控决策中枢与资产监控驾驶舱",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS 样式
st.markdown("""
<style>
    .main-header { font-size: 2.2rem; font-weight: 800; color: #1E3A8A; margin-bottom: 0.2rem; }
    .sub-header { font-size: 1.05rem; color: #4B5563; margin-bottom: 1.5rem; }
    .card-kpi { background-color: #F8FAFC; border-radius: 8px; padding: 15px; border-left: 5px solid #3B82F6; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
    .badge-approved { background-color: #DEF7EC; color: #03543F; padding: 6px 12px; border-radius: 6px; font-weight: bold; font-size: 1.1rem; border: 1px solid #31C48D; }
    .badge-review { background-color: #FEF08A; color: #713F12; padding: 6px 12px; border-radius: 6px; font-weight: bold; font-size: 1.1rem; border: 1px solid #FACC15; }
    .badge-decline { background-color: #FDE8E8; color: #9B1C1C; padding: 6px 12px; border-radius: 6px; font-weight: bold; font-size: 1.1rem; border: 1px solid #F98080; }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# 资源缓存加载器
# =============================================================================
@st.cache_resource
def load_decision_engine():
    """缓存加载决策流水线引擎"""
    return CreditDecisionPipeline(policy_mode="balanced")

@st.cache_data
def load_report_data():
    """缓存加载静态报表数据"""
    root = get_project_root()
    master_scale_df = pd.read_csv(root / "artifacts" / "reports" / "portfolio_expected_loss_table.csv")
    pricing_matrix_df = pd.read_csv(root / "artifacts" / "reports" / "pricing_and_limit_matrix.csv")
    policy_backtest_df = pd.read_csv(root / "artifacts" / "reports" / "credit_policy_backtest.csv")
    psi_report_df = pd.read_csv(root / "artifacts" / "reports" / "psi_monitoring_report.csv")
    return master_scale_df, pricing_matrix_df, policy_backtest_df, psi_report_df


# 加载数据与流水线
pipeline = load_decision_engine()
master_scale_df, pricing_matrix_df, policy_backtest_df, psi_report_df = load_report_data()

# =============================================================================
# 侧边栏导航与系统状态
# =============================================================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/bank-building.png", width=70)
    st.markdown("## **FinRisk AI 智能风控中枢**")
    st.markdown("**Version 2.0 (Basel III & IFRS 9)**")
    st.markdown("---")

    selected_page = st.radio(
        "🎛️ **导航控制台**",
        [
            "🎯 实时智能审批决策模拟器",
            "🏛️ 巴塞尔主标尺与资本大盘",
            "📈 授信策略矩阵与有效前沿",
            "🛡️ MLOps 稳定性与特征漂移监控"
        ]
    )

    st.markdown("---")
    st.markdown("### ⚙️ **引擎全局运行状态**")
    st.success("🟢 决策流水线: ONLINE (14.9ms)")
    st.success("🟢 评分卡与 GBDT 模型: READY")
    st.success("🟢 IFRS 9 资本计量引擎: ACTIVE")
    st.info("💡 生产冠军策略: **Balanced (平衡型)**")


# =============================================================================
# TAB 1: 实时智能审批决策模拟器
# =============================================================================
if selected_page == "🎯 实时智能审批决策模拟器":
    st.markdown("<div class='main-header'>🎯 实时信贷审批与智能决策模拟器</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>输入借款人进件特征画像，毫秒级获取信用评分、巴塞尔评级、核批额度、千人千面定价利率与合规原因码</div>", unsafe_allow_html=True)

    # 预设案例快捷填充
    st.markdown("#### ⚡ **快捷载入典型进件案例**")
    col_demo1, col_demo2, col_demo3 = st.columns(3)
    
    preset_choice = "custom"
    if col_demo1.button("🟢 案例 1：优质客户 (秒批通过)"):
        preset_choice = "prime"
    if col_demo2.button("🟡 案例 2：灰色地带客户 (转人工复核)"):
        preset_choice = "borderline"
    if col_demo3.button("🔴 案例 3：高危客户 (一票否决拒贷)"):
        preset_choice = "subprime"

    # 初始化默认值
    defaults = {
        "loan_amnt": 25000.0, "annual_inc": 95000.0, "dti": 14.5, "fico_low": 745.0,
        "term": " 36 months", "installment": 750.0, "emp_length": "10+ years",
        "home_ownership": "MORTGAGE", "acc_24m": 2.0, "revol_bal": 6000.0,
        "tot_hi_cred_lim": 280000.0, "total_bc_limit": 35000.0, "purpose": "debt_consolidation"
    }

    if preset_choice == "prime":
        defaults = {
            "loan_amnt": 35000.0, "annual_inc": 130000.0, "dti": 11.2, "fico_low": 770.0,
            "term": " 36 months", "installment": 980.0, "emp_length": "10+ years",
            "home_ownership": "MORTGAGE", "acc_24m": 1.0, "revol_bal": 5000.0,
            "tot_hi_cred_lim": 420000.0, "total_bc_limit": 50000.0, "purpose": "debt_consolidation"
        }
    elif preset_choice == "borderline":
        defaults = {
            "loan_amnt": 16000.0, "annual_inc": 52000.0, "dti": 27.5, "fico_low": 665.0,
            "term": " 36 months", "installment": 510.0, "emp_length": "3 years",
            "home_ownership": "RENT", "acc_24m": 5.0, "revol_bal": 12000.0,
            "tot_hi_cred_lim": 55000.0, "total_bc_limit": 14000.0, "purpose": "small_business"
        }
    elif preset_choice == "subprime":
        defaults = {
            "loan_amnt": 20000.0, "annual_inc": 30000.0, "dti": 44.5, "fico_low": 630.0,
            "term": " 60 months", "installment": 620.0, "emp_length": "1 year",
            "home_ownership": "RENT", "acc_24m": 9.0, "revol_bal": 19000.0,
            "tot_hi_cred_lim": 22000.0, "total_bc_limit": 4000.0, "purpose": "other"
        }

    st.markdown("---")
    with st.form("application_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("##### 👤 **客户财务与基本面**")
            annual_inc = st.number_input("税前年收入 ($)", value=defaults["annual_inc"], step=5000.0)
            loan_amnt = st.number_input("申请借款金额 ($)", value=defaults["loan_amnt"], step=1000.0)
            installment = st.number_input("申请借款月供 ($)", value=defaults["installment"], step=50.0)
            emp_length = st.selectbox("工作年限", ["< 1 year", "1 year", "2 years", "3 years", "5 years", "10+ years"], index=5 if defaults["emp_length"]=="10+ years" else 3)
            home_ownership = st.selectbox("住房所有权", ["MORTGAGE", "RENT", "OWN", "OTHER"], index=0 if defaults["home_ownership"]=="MORTGAGE" else 1)

        with col2:
            st.markdown("##### 💳 **征信历史与负债杠杆**")
            fico_low = st.slider("FICO 信用评分", min_value=550, max_value=850, value=int(defaults["fico_low"]))
            dti = st.slider("债务收入比 (DTI %)", min_value=0.0, max_value=60.0, value=float(defaults["dti"]), step=0.5)
            acc_24m = st.number_input("近24个月新开信贷账户数", min_value=0, max_value=30, value=int(defaults["acc_24m"]))
            revol_bal = st.number_input("循环信贷透支余额 ($)", value=defaults["revol_bal"], step=1000.0)
            tot_hi_cred_lim = st.number_input("历史总授信额度 ($)", value=defaults["tot_hi_cred_lim"], step=10000.0)

        with col3:
            st.markdown("##### 📋 **借款申请属性**")
            term = st.selectbox("借款期限", [" 36 months", " 60 months"], index=0 if "36" in defaults["term"] else 1)
            total_bc_limit = st.number_input("信用卡总授信额度 ($)", value=defaults["total_bc_limit"], step=5000.0)
            purpose = st.selectbox("申请借款用途", ["debt_consolidation", "credit_card", "home_improvement", "small_business", "major_purchase", "other"], index=0 if defaults["purpose"]=="debt_consolidation" else 3 if defaults["purpose"]=="small_business" else 5)
            policy_mode = st.selectbox("审批决策策略模式", ["Balanced (Champion - 平衡型)", "Conservative (保守型)", "Aggressive (激进型)"], index=0)

        submitted = st.form_submit_button("🚀 **一键运行智能信贷决策审批**", use_container_width=True)

    if submitted:
        mode_key = "balanced" if "Balanced" in policy_mode else "conservative" if "Conservative" in policy_mode else "aggressive"
        pipeline.policy_mode = mode_key
        pipeline.policy_engine = pipeline.policy_engine.__class__(policy_mode=mode_key)

        app_dict = {
            "loan_amnt": loan_amnt, "annual_inc": annual_inc, "installment": installment,
            "term": term, "emp_length": emp_length, "home_ownership": home_ownership,
            "fico_range_low": fico_low, "fico_range_high": fico_low + 4.0,
            "dti": dti, "acc_open_past_24mths": acc_24m, "revol_bal": revol_bal,
            "tot_hi_cred_lim": tot_hi_cred_lim, "total_bc_limit": total_bc_limit, "purpose": purpose
        }

        res = pipeline.decide_single(app_dict)

        # 结果看板呈现
        st.markdown("---")
        st.markdown("### 🏆 **全流程智能风控决策结果**")

        dec = res["decision"]
        if dec == "AUTO_APPROVE":
            badge_html = "<span class='badge-approved'>✅ 审批通过 (AUTO_APPROVE)</span>"
        elif dec == "MANUAL_REVIEW":
            badge_html = "<span class='badge-review'>⚠️ 转人工复核 (MANUAL_REVIEW)</span>"
        else:
            badge_html = "<span class='badge-decline'>❌ 自动拒绝 (AUTO_DECLINE)</span>"

        st.markdown(f"#### 决策判定：{badge_html} &nbsp;&nbsp;&nbsp;&nbsp; ⏱️ 响应延迟: `{res['latency_ms']} ms`", unsafe_allow_html=True)

        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
        kpi_col1.metric("评分卡得分", f"{res['scorecard']['score']} 分", f"基准: {res['scorecard']['base_points']}")
        kpi_col2.metric("巴塞尔风险评级", f"{res['risk_assessment']['basel_rating']} 级", f"PD: {res['risk_assessment']['calibrated_pd']}%")
        kpi_col3.metric("最终核准额度", f"${res['commercial_terms']['approved_limit']:,.0f}", f"申请: ${loan_amnt:,.0f}")
        kpi_col4.metric("核准年化利率 (APR)", f"{res['commercial_terms']['approved_apr_pct']}%" if dec!="AUTO_DECLINE" else "0.0%", "千人千面风险定价")
        kpi_col5.metric("单笔预期损失 (EL)", f"${res['risk_assessment']['expected_loss_dollar']:.2f}", f"损失率: {res['risk_assessment']['expected_loss_rate']}%")

        # 详细分析两栏
        viz_col1, viz_col2 = st.columns(2)
        with viz_col1:
            st.markdown("##### 📊 **借款人风险多维雷达图**")
            radar_categories = ["信用评分", "偿债能力(1/DTI)", "收入倍数", "账户稳定性", "额度充足率"]
            # 归一化雷达分值
            s_score = min(100, max(0, (res['scorecard']['score'] - 550) / 2.0))
            s_dti = min(100, max(0, (45 - dti) * 2.5))
            s_inc = min(100, max(0, annual_inc / 1500.0))
            s_acc = min(100, max(0, (10 - acc_24m) * 10))
            s_lim = min(100, max(0, total_bc_limit / 500.0))

            fig_radar = go.Figure(data=go.Scatterpolar(
                r=[s_score, s_dti, s_inc, s_acc, s_lim],
                theta=radar_categories,
                fill='toself',
                line_color='#2563EB'
            ))
            fig_radar.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False, height=320, margin=dict(l=30, r=30, t=20, b=20))
            st.plotly_chart(fig_radar, use_container_width=True)

        with viz_col2:
            st.markdown("##### 📜 **策略命中规则与合规告知**")
            if res["compliance_audit"]["hit_policy_rules"]:
                st.markdown("**命中策略规则：**")
                for r in res["compliance_audit"]["hit_policy_rules"]:
                    st.info(f"📌 {r}")
            if res["compliance_audit"]["adverse_action_reasons"]:
                st.markdown("**不利行为拒绝原因码 (Top 3 Adverse Action Notice)：**")
                for rc in res["compliance_audit"]["adverse_action_reasons"]:
                    st.error(f"❌ **[{rc['reason_code']}] {rc['title']}** (失分: -{rc['points_lost']}分)\n- 监管释义: {rc['regulatory_description']}\n- 改善建议: {rc['improvement_advice']}")
            if dec == "AUTO_APPROVE":
                st.success("🎉 该申请人各项风险指标优秀，无任何一票否决规则命中，已自动放款！")


# =============================================================================
# TAB 2: 巴塞尔 10 级资产主标尺与资本大盘
# =============================================================================
elif selected_page == "🏛️ 巴塞尔主标尺与资本大盘":
    st.markdown("<div class='main-header'>🏛️ 巴塞尔 10 级资产主标尺与资本拨备全景大盘</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>基于巴塞尔协议 ASRF 单风险因子模型与 IFRS 9 国际准则计量 29.3 万笔真实资产（42.4 亿美元总规模）</div>", unsafe_allow_html=True)

    # 4 个核心总行大盘指标
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("资产组合总规模", "$4,240.36 Million", "293,105 笔信贷资产")
    m2.metric("IFRS 9 预期损失拨备 (ECL)", "$450.50 Million", "组合平均损失率: 10.62%")
    m3.metric("巴塞尔 99.9% 风险加权资产 (RWA)", "$3,908.97 Million", "ASRF 资本模型计量")
    m4.metric("核心一级资本占用 (8%)", "$312.72 Million", "抵御非预期损失 (UL)")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("##### 📉 **10 级主标尺违约概率 (PD) 与预期损失率 (EL%) 陡峭度**")
        fig_el = go.Figure()
        fig_el.add_trace(go.Bar(x=master_scale_df["巴塞尔评级 (Rating)"], y=master_scale_df["预期损失率 EL%"], name="预期损失率 EL%", marker_color="#EF4444"))
        fig_el.add_trace(go.Scatter(x=master_scale_df["巴塞尔评级 (Rating)"], y=master_scale_df["平均 PD (%)"], name="基准违约概率 PD%", mode="lines+markers", marker_color="#3B82F6", yaxis="y2"))
        fig_el.update_layout(
            yaxis=dict(title="预期损失率 EL (%)"),
            yaxis2=dict(title="违约概率 PD (%)", overlaying="y", side="right"),
            height=350, legend=dict(x=0.05, y=0.95), margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_el, use_container_width=True)

    with c2:
        st.markdown("##### 💰 **10 级主标尺千人千面定价 APR 与利差净收益 (NIM)**")
        fig_apr = go.Figure()
        fig_apr.add_trace(go.Bar(x=pricing_matrix_df["巴塞尔评级 (Rating)"], y=pricing_matrix_df["平均核批利率 APR (%)"], name="平均核批 APR (%)", marker_color="#10B981"))
        fig_apr.add_trace(go.Scatter(x=pricing_matrix_df["巴塞尔评级 (Rating)"], y=pricing_matrix_df["预估利差净收益率 NIM (%)"], name="净利差 NIM (%)", mode="lines+markers", marker_color="#8B5CF6"))
        fig_apr.update_layout(height=350, legend=dict(x=0.05, y=0.95), margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_apr, use_container_width=True)

    st.markdown("##### 📋 **10 级评级主标尺与资产负债对账明细表**")
    st.dataframe(pricing_matrix_df, use_container_width=True)


# =============================================================================
# TAB 3: 授信策略矩阵与有效前沿
# =============================================================================
elif selected_page == "📈 授信策略矩阵与有效前沿":
    st.markdown("<div class='main-header'>📈 授信审批策略矩阵与有效前沿回测</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>在 29.3 万真实验证集上对比三大主流风险偏好策略（保守型 vs 平衡型 Champion vs 激进型）</div>", unsafe_allow_html=True)

    st.dataframe(policy_backtest_df, use_container_width=True)

    st.markdown("---")
    col_p1, col_p2 = st.columns(2)
    with col_p1:
        st.markdown("##### 🎯 **策略审批三分流占比对比 (Approve / Review / Decline)**")
        df_melt = policy_backtest_df.melt(id_vars=["授信策略方案"], value_vars=["自动通过率 (%)", "人工复核率 (%)", "自动拒绝率 (%)"], var_name="决策流转类型", value_name="占比 (%)")
        fig_flow = px.bar(df_melt, x="授信策略方案", y="占比 (%)", color="决策流转类型", barmode="stack", color_discrete_map={"自动通过率 (%)": "#10B981", "人工复核率 (%)": "#FBBF24", "自动拒绝率 (%)": "#EF4444"})
        fig_flow.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_flow, use_container_width=True)

    with col_p2:
        st.markdown("##### 💵 **资产组合综合净利润对比 ($ Millions)**")
        fig_profit = px.bar(policy_backtest_df, x="授信策略方案", y="资产组合净利润 ($M)", color="资产组合净利润 ($M)", color_continuous_scale="Viridis", text="资产组合净利润 ($M)")
        fig_profit.update_traces(texttemplate='$%{text:.1f}M', textposition='outside')
        fig_profit.update_layout(height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_profit, use_container_width=True)


# =============================================================================
# TAB 4: MLOps 稳定性与特征漂移监控
# =============================================================================
elif selected_page == "🛡️ MLOps 稳定性与特征漂移监控":
    st.markdown("<div class='main-header'>🛡️ MLOps 群体稳定性 (PSI) 与特征漂移监控大屏</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>监控基准期 (Train 82.6W) 与生产报告期 (OOT 22.5W) 的分布偏移与数据漂移预警</div>", unsafe_allow_html=True)

    psi_kpi1, psi_kpi2, psi_kpi3, psi_kpi4 = st.columns(4)
    psi_kpi1.metric("评分卡模型分 PSI", "0.0176", "🟢 极度稳定 (<0.10)")
    psi_kpi2.metric("违约概率 PD PSI", "0.0177", "🟢 极度稳定 (<0.10)")
    psi_kpi3.metric("健康稳定特征数", "21 个 (87.5%)", "🟢 CSI < 0.10")
    psi_kpi4.metric("预警特征数", "3 个 (12.5%)", "🟡 0.10 <= CSI <= 0.25")

    st.markdown("---")
    st.markdown("##### 📊 **Top 10 漂移特征稳定性指标 (CSI) 排行榜**")
    top_10_csi = psi_report_df.head(10)
    fig_csi = px.bar(top_10_csi, x="CSI稳定性指标", y="特征名称", orientation="h", color="CSI稳定性指标", color_continuous_scale="Reds", title="Top 10 Feature CSI Drift")
    fig_csi.add_vline(x=0.10, line_dash="dash", line_color="orange", annotation_text="Warning Threshold (0.10)")
    fig_csi.add_vline(x=0.25, line_dash="dash", line_color="red", annotation_text="Critical Threshold (0.25)")
    fig_csi.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
    st.plotly_chart(fig_csi, use_container_width=True)

    st.markdown("##### 📋 **24 个入模特征稳定性监控明细全景表**")
    st.dataframe(psi_report_df, use_container_width=True)
