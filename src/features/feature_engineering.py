"""
信贷特征工程与原始特征清洗模块 (Step 7)

职责：
1. 文本与离散字段清洗 (工龄提取、期限数值化)
2. 日期特征解析与信用历史长度衍生 (earliest_cr_line -> credit_hist_months)
3. 核心信贷业务衍生特征构建 (偿债压力比、额度利用比、账户结构活跃比、FICO综合分)
4. 长尾偏态数值特征的对数变换 (Log Transformation)
5. 统一流水线转换，确保 Train / Valid / OOT 数据处理一致性且无信息泄露

使用方式：
    python -m src.features.feature_engineering
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import pandas as pd
import numpy as np
import re
from utils.logger import get_logger
from utils.helpers import load_config, get_project_root, ensure_dir, timer

logger = get_logger("特征工程")


class CreditFeatureEngineer:
    """
    信贷风控特征工程转换器
    支持在 Train 数据集上拟合元参数（如有），并无缝转换 Valid 和 OOT 集
    """

    def __init__(self):
        self.fitted = False
        self.engineered_feature_names = []

    def _clean_emp_length(self, series: pd.Series) -> pd.Series:
        """
        清洗工龄字段：'< 1 year' -> 0, '10+ years' -> 10, '1 year' -> 1, ...
        """
        mapping = {
            "< 1 year": 0,
            "1 year": 1,
            "2 years": 2,
            "3 years": 3,
            "4 years": 4,
            "5 years": 5,
            "6 years": 6,
            "7 years": 7,
            "8 years": 8,
            "9 years": 9,
            "10+ years": 10
        }
        return series.map(mapping)

    def _clean_term(self, series: pd.Series) -> pd.Series:
        """
        清洗贷款期限：' 36 months' -> 36, ' 60 months' -> 60
        """
        return series.astype(str).str.extract(r'(\d+)')[0].astype(float)

    def _calculate_credit_history_months(self, df: pd.DataFrame) -> pd.Series:
        """
        计算信用历史长度（月）：放款日期 (issue_d) - 最早开户日期 (earliest_cr_line)
        """
        issue_dt = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
        earliest_dt = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
        
        # 计算月份差：(年差 * 12) + 月差
        months = (issue_dt.dt.year - earliest_dt.dt.year) * 12 + (issue_dt.dt.month - earliest_dt.dt.month)
        # 处理极少数未来日期异常值（如负数置为 NaN）
        months = months.apply(lambda x: x if x >= 0 else np.nan)
        return months

    def transform(self, df_raw: pd.DataFrame) -> pd.DataFrame:
        """
        执行全套特征清洗与衍生
        """
        df = df_raw.copy()
        new_cols = {}

        logger.info(f"开始转换数据集，原始字段数: {df.shape[1]}")

        # 1. 文本与离散特征清洗
        if "emp_length" in df.columns:
            new_cols["emp_length_years"] = self._clean_emp_length(df["emp_length"])
        
        if "term" in df.columns:
            new_cols["term_months"] = self._clean_term(df["term"])

        # 2. 日期衍生特征：信用历史长度
        if "issue_d" in df.columns and "earliest_cr_line" in df.columns:
            new_cols["credit_hist_months"] = self._calculate_credit_history_months(df)

        # 3. 信用评分基准整合
        if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
            new_cols["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0

        # 4. 偿债压力与还款能力衍生比率 (Ability to Pay)
        if "installment" in df.columns and "annual_inc" in df.columns:
            monthly_income = np.maximum(df["annual_inc"] / 12.0, 1.0)
            new_cols["installment_to_income"] = df["installment"] / monthly_income
            new_cols["loan_to_income"] = df["loan_amnt"] / np.maximum(df["annual_inc"], 1.0)

        # 5. 循环授信与负债杠杆比率 (Leverage & Utilization)
        if "revol_bal" in df.columns and "annual_inc" in df.columns:
            new_cols["revol_bal_to_income"] = df["revol_bal"] / np.maximum(df["annual_inc"], 1.0)

        if "revol_bal" in df.columns and "total_rev_hi_lim" in df.columns:
            new_cols["revol_util_derived"] = df["revol_bal"] / np.maximum(df["total_rev_hi_lim"], 1.0)

        # 6. 账户结构与活跃度衍生特征 (Credit Account Structure)
        if "open_acc" in df.columns and "total_acc" in df.columns:
            new_cols["open_to_total_acc_ratio"] = df["open_acc"] / np.maximum(df["total_acc"], 1.0)

        if "num_actv_bc_tl" in df.columns and "num_bc_tl" in df.columns:
            new_cols["active_bc_to_total_bc_ratio"] = df["num_actv_bc_tl"] / np.maximum(df["num_bc_tl"], 1.0)

        if "inq_last_6mths" in df.columns and "open_acc" in df.columns:
            new_cols["inq_to_open_acc_ratio"] = df["inq_last_6mths"] / np.maximum(df["open_acc"], 1.0)

        if "mort_acc" in df.columns and "total_acc" in df.columns:
            new_cols["mort_to_total_acc_ratio"] = df["mort_acc"] / np.maximum(df["total_acc"], 1.0)

        # 7. 偏态数值特征对数变换 (Log Transforms)
        if "annual_inc" in df.columns:
            new_cols["log_annual_inc"] = np.log1p(np.maximum(0, df["annual_inc"].fillna(0)))

        if "revol_bal" in df.columns:
            new_cols["log_revol_bal"] = np.log1p(np.maximum(0, df["revol_bal"].fillna(0)))

        if "tot_cur_bal" in df.columns:
            new_cols["log_tot_cur_bal"] = np.log1p(np.maximum(0, df["tot_cur_bal"].fillna(0)))

        # 将所有新特征合并入 DataFrame
        df_new_features = pd.DataFrame(new_cols, index=df.index)
        df_out = pd.concat([df, df_new_features], axis=1)

        self.engineered_feature_names = list(new_cols.keys())
        logger.info(f"转换完成，新增业务衍生特征 {len(new_cols)} 个，当前总字段数: {df_out.shape[1]}")
        return df_out


@timer
def run_feature_engineering(config: dict):
    root = get_project_root()
    processed_dir = root / config["data"]["processed_dir"]
    
    train_path = processed_dir / "train.parquet"
    valid_path = processed_dir / "valid.parquet"
    oot_path = processed_dir / "oot.parquet"

    logger.info("开始加载 Train / Valid / OOT 数据集...")
    train_df = pd.read_parquet(train_path)
    valid_df = pd.read_parquet(valid_path)
    oot_df = pd.read_parquet(oot_path)

    logger.info(f"训练集规模: {len(train_df):,} | 验证集规模: {len(valid_df):,} | OOT集规模: {len(oot_df):,}")

    fe = CreditFeatureEngineer()
    
    logger.info(">>> 正在转换训练集 (Train)...")
    train_fe = fe.transform(train_df)
    
    logger.info(">>> 正在转换验证集 (Valid)...")
    valid_fe = fe.transform(valid_df)
    
    logger.info(">>> 正在转换跨时间测试集 (OOT)...")
    oot_fe = fe.transform(oot_df)

    # 保存处理后的特征工程数据
    train_fe_path = processed_dir / "train_fe.parquet"
    valid_fe_path = processed_dir / "valid_fe.parquet"
    oot_fe_path = processed_dir / "oot_fe.parquet"

    logger.info("正在将特征工程后的数据集持久化至 Parquet...")
    train_fe.to_parquet(train_fe_path, index=False)
    valid_fe.to_parquet(valid_fe_path, index=False)
    oot_fe.to_parquet(oot_fe_path, index=False)

    # 生成特征工程文档 notes
    docs_dir = root / "docs"
    ensure_dir(docs_dir)
    notes_path = docs_dir / "feature_engineering_notes.md"

    notes = [
        "# 信贷特征工程与衍生变量技术说明书 (Step 7)\n",
        "> **文档版本**：v1.0 | **生成时间**：" + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S") + "\n",
        "## 一、衍生特征清单与业务构建逻辑\n",
        "| 衍生特征名 | 数据类型 | 原始来源字段 | 业务含义与风控逻辑 |",
        "|---|---|---|---|",
        "| `emp_length_years` | `float64` | `emp_length` | 借款人工龄连续数值化（0~10年），衡量工作稳定性 |",
        "| `term_months` | `float64` | `term` | 贷款期限数值化（36 或 60 个月），衡量还款周期长短 |",
        "| `credit_hist_months` | `float64` | `issue_d`, `earliest_cr_line` | **信用历史长度（月数）**：放款时刻与最早开户日期的月份跨度，历史越长信用沉淀越稳 |",
        "| `fico_avg` | `float64` | `fico_range_low`, `fico_range_high` | **FICO 综合信用评分**：申请时信用分上下限均值 |",
        "| `installment_to_income` | `float64` | `installment`, `annual_inc` | **月偿债收入比**：每月月供占月收入比例，衡量月度现金流断裂风险 |",
        "| `loan_to_income` | `float64` | `loan_amnt`, `annual_inc` | **总借款年收入比**：借款本金占总年收入比例，衡量宏观杠杆率 |",
        "| `revol_bal_to_income` | `float64` | `revol_bal`, `annual_inc` | **循环负债年收入比**：信用卡等短期循环负债占年收入比 |",
        "| `revol_util_derived` | `float64` | `revol_bal`, `total_rev_hi_lim` | **自算循环额度利用率**：实际未还余额 / 授信总额度 |",
        "| `open_to_total_acc_ratio`| `float64` | `open_acc`, `total_acc` | **未结清账户占比**：当前在贷账户数占历史总账户数比例，衡量当前信用活跃负荷 |",
        "| `active_bc_to_total_bc_ratio`| `float64` | `num_actv_bc_tl`, `num_bc_tl` | **活跃银行卡占比**：活跃信用卡账户占总信用卡账户比例 |",
        "| `inq_to_open_acc_ratio` | `float64` | `inq_last_6mths`, `open_acc` | **单账户查询饥渴度**：近期硬查询次数与已开立账户比，识别急剧恶化的多头借贷 |",
        "| `mort_to_total_acc_ratio`| `float64` | `mort_acc`, `total_acc` | **按揭资产账户占比**：按揭贷款占总账户比，衡量优质抵押资产占比 |",
        "| `log_annual_inc` | `float64` | `annual_inc` | 年收入对数变换，消除长尾偏态分布对线性模型的影响 |",
        "| `log_revol_bal` | `float64` | `revol_bal` | 循环信用余额对数变换 |",
        "| `log_tot_cur_bal` | `float64` | `tot_cur_bal` | 总资产余额对数变换 |\n",
        "## 二、数据集处理前后维度对照\n",
        f"- **处理前维度**：{train_df.shape[1]} 列",
        f"- **新增衍生特征数**：{len(fe.engineered_feature_names)} 个",
        f"- **处理后总维度**：{train_fe.shape[1]} 列",
        f"- **持久化文件**：`train_fe.parquet` ({len(train_fe):,} 条), `valid_fe.parquet` ({len(valid_fe):,} 条), `oot_fe.parquet` ({len(oot_fe):,} 条)\n"
    ]

    with open(notes_path, "w", encoding="utf-8") as f:
        f.write("\n".join(notes))

    logger.info(f"特征工程技术文档已生成: {notes_path}")
    print("\n" + "="*70)
    print("Step 7: 原始特征清洗与业务特征衍生完成！")
    print("="*70)
    print(f"训练集特征处理后规模: {train_fe.shape[0]:,} 行 × {train_fe.shape[1]} 列")
    print(f"新增信贷核心衍生特征: {len(fe.engineered_feature_names)} 个")
    print(f"特征说明书路径: {notes_path}")
    print("="*70)

    return train_fe


if __name__ == "__main__":
    config = load_config()
    run_feature_engineering(config)
