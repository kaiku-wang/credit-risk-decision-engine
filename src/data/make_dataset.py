"""
样本设计与好坏标签定义模块 (Step 5)

职责：
1. 读取 Step 4 清洗后的无泄露 Parquet 数据
2. 解析放款时间 `issue_d`
3. 根据信贷风控业务标准映射 `loan_status` -> `target` (0: 好客户, 1: 坏客户, 排除未成熟/灰色样本)
4. 基于时间线切分：训练集 (Train)、验证集 (Val)、跨时间测试集 (OOT)
5. 输出样本统计与不平衡度报告，并持久化切分后的数据集

使用方式：
    python -m src.data.make_dataset
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import pandas as pd
import numpy as np
from utils.logger import get_logger
from utils.helpers import load_config, get_project_root, ensure_dir, timer

logger = get_logger("样本设计")


@timer
def create_dataset_splits(config: dict):
    """
    执行好坏标签定义与时间切分
    """
    root = get_project_root()
    processed_dir = root / config["data"]["processed_dir"]
    input_parquet = processed_dir / "lending_club_cleaned_no_leakage.parquet"

    logger.info(f"正在读取无泄露数据集: {input_parquet.name}")
    df = pd.read_parquet(input_parquet)
    total_raw_rows = len(df)
    logger.info(f"读取成功，全量记录数: {total_raw_rows:,}")

    # 1. 解析日期字段 issue_d
    logger.info("步骤 1：解析放款日期字段 (issue_d)...")
    # LendingClub 格式通常为 "Dec-2015", "Jan-2018"
    df["issue_d_dt"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
    invalid_date_count = df["issue_d_dt"].isnull().sum()
    if invalid_date_count > 0:
        logger.warning(f"发现 {invalid_date_count} 条日期无法解析的记录，将被剔除")
        df = df.dropna(subset=["issue_d_dt"]).copy()

    # 2. 好坏标签映射 (Target Definition)
    logger.info("步骤 2：执行好坏标签映射 (Good/Bad/Indeterminate)...")
    bad_statuses = config["sample"]["bad_label_statuses"]
    good_statuses = config["sample"]["good_label_statuses"]
    exclude_statuses = config["sample"]["exclude_statuses"]

    logger.info(f"  - 坏客户定义 (Target=1): {bad_statuses}")
    logger.info(f"  - 好客户定义 (Target=0): {good_statuses}")
    logger.info(f"  - 排除样本定义 (Exclude): {exclude_statuses}")

    # 状态分布统计
    status_counts = df["loan_status"].value_counts(dropna=False)
    
    # 标签标记
    conditions = [
        df["loan_status"].isin(good_statuses),
        df["loan_status"].isin(bad_statuses)
    ]
    choices = [0, 1]
    df["target"] = np.select(conditions, choices, default=-1)

    # 统计三类样本数量
    n_good = (df["target"] == 0).sum()
    n_bad = (df["target"] == 1).sum()
    n_excluded = (df["target"] == -1).sum()

    logger.info(f"标签映射完成:")
    logger.info(f"  - 好客户 (Target=0): {n_good:,} ({n_good/len(df)*100:.2f}%)")
    logger.info(f"  - 坏客户 (Target=1): {n_bad:,} ({n_bad/len(df)*100:.2f}%)")
    logger.info(f"  - 排除未到期/灰色客户 (Exclude): {n_excluded:,} ({n_excluded/len(df)*100:.2f}%)")

    # 过滤掉排除样本，仅保留成熟的好坏样本用于模型开发
    df_modeled = df[df["target"] >= 0].copy()
    logger.info(f"过滤后建模总样本数: {len(df_modeled):,} 条 (保留率: {len(df_modeled)/total_raw_rows*100:.2f}%)")

    # 3. 按时间切分样本 (Train / Valid / OOT)
    logger.info("步骤 3：按时间轴执行样本划分 (Train / Valid / OOT)...")
    train_end = pd.to_datetime(config["sample"]["train_end_date"])
    valid_end = pd.to_datetime(config["sample"]["valid_end_date"])
    test_end = pd.to_datetime(config["sample"]["test_end_date"])

    logger.info(f"  - 训练集 (Train) 时间区间: <= {train_end.strftime('%Y-%m-%d')}")
    logger.info(f"  - 验证集 (Valid) 时间区间: ({train_end.strftime('%Y-%m-%d')}, {valid_end.strftime('%Y-%m-%d')}]")
    logger.info(f"  - 跨时间测试集 (OOT) 时间区间: ({valid_end.strftime('%Y-%m-%d')}, {test_end.strftime('%Y-%m-%d')}]")

    train_mask = df_modeled["issue_d_dt"] <= train_end
    valid_mask = (df_modeled["issue_d_dt"] > train_end) & (df_modeled["issue_d_dt"] <= valid_end)
    oot_mask = (df_modeled["issue_d_dt"] > valid_end) & (df_modeled["issue_d_dt"] <= test_end)

    train_df = df_modeled[train_mask].copy()
    valid_df = df_modeled[valid_mask].copy()
    oot_df = df_modeled[oot_mask].copy()

    # 样本统计函数
    def get_split_stats(name, split_df):
        total = len(split_df)
        bads = (split_df["target"] == 1).sum()
        goods = (split_df["target"] == 0).sum()
        bad_rate = bads / total if total > 0 else 0
        min_date = split_df["issue_d_dt"].min().strftime("%Y-%m") if total > 0 else "N/A"
        max_date = split_df["issue_d_dt"].max().strftime("%Y-%m") if total > 0 else "N/A"
        return {
            "集合名称": name,
            "时间跨度": f"{min_date} ~ {max_date}",
            "总样本量": f"{total:,}",
            "好样本数 (0)": f"{goods:,}",
            "坏样本数 (1)": f"{bads:,}",
            "坏样本率 (Bad Rate)": f"{bad_rate*100:.2f}%",
            "好坏比 (Good:Bad)": f"{goods/bads:.2f}:1" if bads > 0 else "N/A"
        }

    stats_list = [
        get_split_stats("全量成熟建模样本", df_modeled),
        get_split_stats("训练集 (Train)", train_df),
        get_split_stats("验证集 (Valid)", valid_df),
        get_split_stats("跨时间测试集 (OOT)", oot_df),
    ]
    stats_df = pd.DataFrame(stats_list)

    # 4. 持久化切分数据集
    logger.info("步骤 4：持久化切分数据集到 Parquet...")
    train_path = processed_dir / "train.parquet"
    valid_path = processed_dir / "valid.parquet"
    oot_path = processed_dir / "oot.parquet"

    # 清理掉辅助的临时 datetime 列
    for dataset in [train_df, valid_df, oot_df]:
        dataset.drop(columns=["issue_d_dt"], inplace=True, errors="ignore")

    train_df.to_parquet(train_path, index=False)
    valid_df.to_parquet(valid_path, index=False)
    oot_df.to_parquet(oot_path, index=False)

    logger.info(f"  - 训练集已保存: {train_path.name} ({len(train_df):,} 行)")
    logger.info(f"  - 验证集已保存: {valid_path.name} ({len(valid_df):,} 行)")
    logger.info(f"  - OOT集已保存: {oot_path.name} ({len(oot_df):,} 行)")

    # 5. 生成样本统计报告
    reports_dir = root / config["paths"]["reports_dir"]
    ensure_dir(reports_dir)
    report_md_path = reports_dir / "sample_split_report.md"

    report_lines = [
        "# 信贷样本设计与时间切分报告 (Step 5)\n",
        "> **生成时间**：" + pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S") + "\n",
        "## 一、原始状态分布与标签映射规则\n",
        "| 原始 loan_status 取值 | 样本量 | 占比 | 映射结果 | 业务处理逻辑 |",
        "|---|---|---|---|---|",
    ]

    for status, count in status_counts.items():
        pct = count / total_raw_rows * 100
        if status in good_statuses:
            mapping = "**好客户 (0)**"
            logic = "贷款正常结清，属于优质信用履约客户"
        elif status in bad_statuses:
            mapping = "**坏客户 (1)**"
            logic = "已核销或实质性违约，确认发生信用损失"
        else:
            mapping = "🚫 **排除 (Exclude)**"
            if status == "Current":
                logic = "正在正常还款中（未成熟贷款），未来可能违约也可能还清，不能提前判定为好人"
            elif "Late" in str(status):
                logic = "处于逾期状态但尚未进入核销周期（灰色地带/未结转坏账）"
            elif "Grace Period" in str(status):
                logic = "处于宽限期内（灰色地带）"
            else:
                logic = "历史旧政策贷款或无明确结论样本"
        report_lines.append(f"| `{status}` | {count:,} | {pct:.2f}% | {mapping} | {logic} |")

    report_lines.append("\n---\n")
    report_lines.append("## 二、数据集时间切分与好坏样本统计\n")
    report_lines.append(stats_df.to_markdown(index=False))
    report_lines.append("\n\n---\n")
    report_lines.append("## 三、风控样本设计的关键指标洞察\n")
    report_lines.append(f"1. **建模总有效样本量**：{len(df_modeled):,} 条（占原始数据的 {len(df_modeled)/total_raw_rows*100:.1f}%）。")
    report_lines.append(f"2. **全量坏账率 (Base Bad Rate)**：{(df_modeled['target']==1).mean()*100:.2f}%（约每 5 位借款人中有 1 位最终违约核销）。")
    report_lines.append("3. **时间切分有效性**：Train（2007-2015）、Valid（2016）、OOT（2017-2018）严格按放款时间前后顺序切分，符合风控上线的真实检验逻辑。")

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    logger.info(f"样本切分报告已保存至: {report_md_path}")

    # 终端输出
    print("\n" + "="*70)
    print("Step 5: 样本设计与时间切分完成")
    print("="*70)
    print(stats_df.to_string(index=False))
    print("="*70)
    return stats_df


if __name__ == "__main__":
    config = load_config()
    create_dataset_splits(config)
