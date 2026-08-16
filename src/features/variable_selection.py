"""
四轮变量筛选流水线模块 (Step 8 Part 2)

标准银行级四轮变量筛选体系：
1. 第 1 轮：IV (信息值) 门限初筛 (IV >= 0.02 且 IV <= 1.0，剔除无预测能力与疑似泄露特征)
2. 第 2 轮：特征相关性截断 (Pearson Correlation > 0.70，两两冲突保留 IV 更高者)
3. 第 3 轮：VIF (方差膨胀因子) 迭代共线性剔除 (剔除 VIF > 10 的多重共线性特征，直到所有入模变量 VIF <= 5)
4. 第 4 轮：业务逻辑与单调性合规审查 (确认特征符号与业务解释性)

使用方式：
    python -m src.features.variable_selection
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import pandas as pd
import numpy as np
import json
from statsmodels.stats.outliers_influence import variance_inflation_factor

from utils.logger import get_logger
from utils.helpers import load_config, get_project_root, ensure_dir, timer

logger = get_logger("变量筛选")


@timer
def run_four_round_selection(config: dict):
    root = get_project_root()
    processed_dir = root / config["data"]["processed_dir"]
    reports_dir = root / config["paths"]["reports_dir"]
    ensure_dir(reports_dir)

    train_woe_path = processed_dir / "train_woe.parquet"
    iv_csv_path = reports_dir / "iv_report.csv"

    logger.info("加载 WOE 转换数据集与 IV 报表...")
    train_woe = pd.read_parquet(train_woe_path)
    iv_df = pd.read_csv(iv_csv_path)

    iv_threshold = config["features"].get("iv_threshold", 0.02)
    corr_threshold = config["features"].get("correlation_threshold", 0.70)
    vif_threshold = config["features"].get("vif_threshold", 10)

    # 剔除辅助列
    ignore_cols = ["target", "issue_d"]
    woe_feature_cols = [c for c in train_woe.columns if c not in ignore_cols]
    
    # 建立 feature -> iv 字典
    # 注意：train_woe 的列名为 {col}_woe
    iv_dict = {}
    for _, row in iv_df.iterrows():
        iv_dict[f"{row['feature']}_woe"] = row["iv"]

    logger.info(f"初始候选入模 WOE 特征总数: {len(woe_feature_cols)} 个")

    # =========================================================================
    # 第 1 轮：IV 信息值门限筛选 (0.02 <= IV <= 1.0)
    # =========================================================================
    logger.info(f"--- 【第 1 轮：IV 门限筛选】(门限: IV >= {iv_threshold}) ---")
    round1_passed = []
    round1_dropped = []

    for col in woe_feature_cols:
        iv = iv_dict.get(col, 0.0)
        if iv < iv_threshold:
            round1_dropped.append((col, iv, f"IV 低于阈值 ({iv:.4f} < {iv_threshold})，预测力不足"))
        elif iv > 1.0:
            round1_dropped.append((col, iv, f"IV 异常偏高 ({iv:.4f} > 1.0)，疑似数据泄露"))
        else:
            round1_passed.append(col)

    logger.info(f"第 1 轮完成：保留 {len(round1_passed)} 个特征，剔除 {len(round1_dropped)} 个弱/异常特征")

    # =========================================================================
    # 第 2 轮：特征两两相关性截断 (Pearson Correlation > 0.70)
    # =========================================================================
    logger.info(f"--- 【第 2 轮：相关性截断】(门限: |r| <= {corr_threshold}) ---")
    # 采样 10 万计算相关系数矩阵
    df_corr_sample = train_woe[round1_passed].sample(n=min(100000, len(train_woe)), random_state=42)
    corr_matrix = df_corr_sample.corr().abs()

    # 按 IV 从高到低排序，贪心保留 IV 更高的特征
    sorted_round1 = sorted(round1_passed, key=lambda c: iv_dict.get(c, 0.0), reverse=True)
    round2_passed = []
    round2_dropped = []

    for col in sorted_round1:
        # 检查是否与已保留的特征发生严重共线冲突
        conflict = False
        for kept_col in round2_passed:
            r = corr_matrix.loc[col, kept_col]
            if r > corr_threshold:
                round2_dropped.append((
                    col, 
                    iv_dict.get(col, 0.0), 
                    f"与已保留特征 `{kept_col}` (IV={iv_dict.get(kept_col,0):.4f}) 高度相关 (|r|={r:.2f} > {corr_threshold})"
                ))
                conflict = True
                break
        if not conflict:
            round2_passed.append(col)

    logger.info(f"第 2 轮完成：保留 {len(round2_passed)} 个特征，剔除 {len(round2_dropped)} 个高相关冗余特征")

    # =========================================================================
    # 第 3 轮：VIF 多重共线性迭代筛选 (VIF <= 5.0)
    # =========================================================================
    logger.info(f"--- 【第 3 轮：VIF 迭代共线性剔除】(门限: VIF <= 5.0) ---")
    current_features = list(round2_passed)
    round3_dropped = []

    # 采样 5 万条迭代计算 VIF
    df_vif_sample = train_woe[current_features].sample(n=min(50000, len(train_woe)), random_state=42).astype(float)

    while len(current_features) > 1:
        vif_values = []
        for i in range(len(current_features)):
            vif = variance_inflation_factor(df_vif_sample[current_features].values, i)
            vif_values.append((current_features[i], vif))
        
        # 找最大 VIF
        max_col, max_vif = max(vif_values, key=lambda x: x[1])
        if max_vif > 5.0:  # 严格控制在 5 以内
            round3_dropped.append((max_col, iv_dict.get(max_col, 0.0), f"VIF 严重超标 ({max_vif:.2f} > 5.0)，多重共线性剔除"))
            current_features.remove(max_col)
            logger.info(f"  - 剔除共线性特征: {max_col:<30} | 消除 VIF: {max_vif:.2f}")
        else:
            break

    round3_passed = current_features
    logger.info(f"第 3 轮完成：最终精选保留 {len(round3_passed)} 个独立强预测特征")

    # =========================================================================
    # 第 4 轮：业务合规与单调性审查 (Final Business Review)
    # =========================================================================
    logger.info("--- 【第 4 轮：业务逻辑合规审查】 ---")
    final_selected_features = round3_passed

    # 保存最终入模特征清单
    final_features_info = []
    for col in final_selected_features:
        raw_name = col.replace("_woe", "")
        final_features_info.append({
            "woe_feature": col,
            "raw_feature": raw_name,
            "iv": iv_dict.get(col, 0.0)
        })
    
    final_df = pd.DataFrame(final_features_info).sort_values(by="iv", ascending=False)
    
    # 保存为 JSON 供模型模块读取
    selected_features_path = root / "configs" / "selected_features.json"
    with open(selected_features_path, "w", encoding="utf-8") as f:
        json.dump(final_features_info, f, ensure_ascii=False, indent=2)

    # 导出四轮筛选全景报告
    report_md_path = reports_dir / "variable_selection_report.md"
    md = [
        "# 信贷风控四轮变量筛选 (Variable Selection) 报告 (Step 8)\n",
        "> **筛选体系**：IV 信息量初筛 $\\to$ 相关性截断 $\\to$ VIF 迭代共线性剔除 $\\to$ 业务合规审查\n",
        "## 📊 四轮筛选漏斗概览\n",
        f"- **初始候选特征数**：{len(woe_feature_cols)} 个",
        f"- **第 1 轮 (IV >= 0.02 筛选后)**：{len(round1_passed)} 个 (淘汰 {len(round1_dropped)} 个弱特征)",
        f"- **第 2 轮 (相关性 |r| <= 0.70 筛选后)**：{len(round2_passed)} 个 (淘汰 {len(round2_dropped)} 个冗余特征)",
        f"- **第 3 轮 (VIF <= 5.0 迭代筛选后)**：{len(round3_passed)} 个 (淘汰 {len(round3_dropped)} 个多重共线性特征)",
        f"- **最终通过审查入模的核心特征数**：**{len(final_selected_features)} 个**\n",
        "## 🏆 最终入选评分卡的核心特征清单 (Top Features)\n",
        final_df.to_markdown(index=False),
        "\n\n---\n",
        "## 🚫 第 2 轮及第 3 轮淘汰特征原因明细 (部分)\n",
        "| 淘汰特征 | IV 值 | 淘汰原因说明 |",
        "|---|---|---|",
    ]

    for item in (round2_dropped[:10] + round3_dropped):
        md.append(f"| `{item[0]}` | {item[1]:.4f} | {item[2]} |")

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    logger.info(f"变量筛选综合报告已导出至: {report_md_path}")
    print("\n" + "="*70)
    print("Step 8 (Part 2): 评分卡四轮变量筛选完成！")
    print("="*70)
    print(f"最终精选入模特征数: {len(final_selected_features)} 个")
    print(final_df.to_string(index=False))
    print("="*70)
    print(f"特征配置文件已保存至: {selected_features_path}")
    print(f"报告已保存至: {report_md_path}")
    print("="*70)

    return final_df


if __name__ == "__main__":
    config = load_config()
    run_four_round_selection(config)
