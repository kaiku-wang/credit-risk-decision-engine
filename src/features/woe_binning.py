"""
WOE (Weight of Evidence) 分箱与 IV (Information Value) 计算模块 (Step 8)

职责：
1. 对全量连续特征与离散特征进行最优单调分箱 (基于 optbinning)
2. 计算每个特征的 WOE 值与 IV (信息值)
3. 在 Train 集合上拟合分箱规则 (Binning Rules)，并将其转换应用于 Valid 和 OOT 集
4. 导出全量 IV 排名清单与分箱规则字典
5. 持久化 WOE 转换后的数据集 (train_woe.parquet, valid_woe.parquet, oot_woe.parquet)

使用方式：
    python -m src.features.woe_binning
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import pandas as pd
import numpy as np
import json
from optbinning import OptimalBinning

from utils.logger import get_logger
from utils.helpers import load_config, get_project_root, ensure_dir, timer

logger = get_logger("WOE分箱")


class WOETransformer:
    """
    基于 optbinning 的工业级 WOE 转换流水线
    """

    def __init__(self, config: dict):
        self.config = config
        self.min_bin_pct = config["features"].get("min_bin_pct", 0.05)
        self.max_n_bins = config["features"].get("max_n_bins", 7)
        self.binning_models = {}
        self.iv_summary = []

    def fit_transform_train(self, df_train: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
        """
        在训练集上拟合分箱规则并执行 WOE 转换
        """
        logger.info(f"开始在训练集 (N={len(df_train):,}) 上拟合分箱规则...")
        y_train = df_train[target_col].values
        
        # 排除非特征列（标签、时间、文本ID等）
        ignore_cols = [target_col, "issue_d", "loan_status", "earliest_cr_line", "emp_title", "zip_code"]
        feature_cols = [c for c in df_train.columns if c not in ignore_cols]

        df_woe = pd.DataFrame(index=df_train.index)
        df_woe[target_col] = df_train[target_col]
        df_woe["issue_d"] = df_train["issue_d"]

        # 采样 10 万条用于快速拟合 optbinning 边界，再全量 transform
        sample_size = min(100000, len(df_train))
        sample_indices = np.random.choice(len(df_train), sample_size, replace=False)
        y_sample = y_train[sample_indices]

        for idx, col in enumerate(feature_cols, 1):
            s = df_train[col]
            s_sample = s.iloc[sample_indices]
            
            # 判断变量类型
            is_numeric = pd.api.types.is_numeric_dtype(s)
            dtype = "numerical" if is_numeric else "categorical"

            # 跳过全常数或全缺失列
            if s.nunique(dropna=True) <= 1:
                logger.warning(f"[{idx}/{len(feature_cols)}] {col} 取值单一，跳过分箱")
                continue

            try:
                optb = OptimalBinning(
                    name=col,
                    dtype=dtype,
                    solver="cp",
                    monotonic_trend="auto",
                    min_bin_size=self.min_bin_pct,
                    max_n_bins=self.max_n_bins,
                    user_splits=None
                )
                
                # 拟合
                optb.fit(s_sample, y_sample)
                
                # 获取分箱表与 IV
                bin_table = optb.binning_table.build()
                iv = optb.binning_table.iv
                
                if np.isnan(iv) or np.isinf(iv):
                    iv = 0.0

                self.binning_models[col] = optb
                self.iv_summary.append({
                    "feature": col,
                    "dtype": dtype,
                    "iv": round(float(iv), 4),
                    "n_bins": len(bin_table) - 1,  # 除去 Total 行
                    "status": optb.status
                })

                # 转换训练集为 WOE
                df_woe[f"{col}_woe"] = optb.transform(s, metric="woe")

                if idx % 15 == 0 or idx == len(feature_cols):
                    logger.info(f"已完成 [{idx}/{len(feature_cols)}] 变量分箱: {col:<25} | IV: {iv:.4f}")

            except Exception as e:
                logger.warning(f"[{idx}/{len(feature_cols)}] {col} 分箱拟合失败: {e}，跳过该特征")

        # 整理 IV 汇总表
        self.iv_df = pd.DataFrame(self.iv_summary).sort_values(by="iv", ascending=False)
        logger.info(f"训练集分箱完成！成功构建 {len(self.binning_models)} 个特征的 WOE 转换规则。")
        return df_woe

    def transform(self, df: pd.DataFrame, target_col: str = "target") -> pd.DataFrame:
        """
        使用在训练集上拟合好的分箱规则转换 Valid 或 OOT 数据集
        """
        df_woe = pd.DataFrame(index=df.index)
        if target_col in df.columns:
            df_woe[target_col] = df[target_col]
        if "issue_d" in df.columns:
            df_woe["issue_d"] = df["issue_d"]

        for col, optb in self.binning_models.items():
            if col in df.columns:
                try:
                    df_woe[f"{col}_woe"] = optb.transform(df[col], metric="woe")
                except Exception as e:
                    logger.warning(f"转换特征 {col} 失败: {e}，填 0")
                    df_woe[f"{col}_woe"] = 0.0
        return df_woe


@timer
def run_woe_binning_pipeline(config: dict):
    root = get_project_root()
    processed_dir = root / config["data"]["processed_dir"]
    reports_dir = root / config["paths"]["reports_dir"]
    ensure_dir(reports_dir)

    train_path = processed_dir / "train_fe.parquet"
    valid_path = processed_dir / "valid_fe.parquet"
    oot_path = processed_dir / "oot_fe.parquet"

    logger.info("加载特征工程后数据集...")
    train_df = pd.read_parquet(train_path)
    valid_df = pd.read_parquet(valid_path)
    oot_df = pd.read_parquet(oot_path)

    # 实例化并执行 WOE 分箱流水线
    transformer = WOETransformer(config)
    
    logger.info(">>> 拟合并转换训练集 (Train)...")
    train_woe = transformer.fit_transform_train(train_df)
    
    logger.info(">>> 转换验证集 (Valid)...")
    valid_woe = transformer.transform(valid_df)
    
    logger.info(">>> 转换跨时间测试集 (OOT)...")
    oot_woe = transformer.transform(oot_df)

    # 持久化 WOE 转换数据集与分箱模型字典
    logger.info("保存 WOE 转换数据集与分箱字典至 Parquet / Joblib...")
    train_woe_path = processed_dir / "train_woe.parquet"
    valid_woe_path = processed_dir / "valid_woe.parquet"
    oot_woe_path = processed_dir / "oot_woe.parquet"
    models_dir = root / config["paths"]["models_dir"]
    ensure_dir(models_dir)
    binning_dict_path = models_dir / "woe_binning_dict.joblib"

    train_woe.to_parquet(train_woe_path, index=False)
    valid_woe.to_parquet(valid_woe_path, index=False)
    oot_woe.to_parquet(oot_woe_path, index=False)

    import joblib
    joblib.dump(transformer.binning_models, binning_dict_path)
    logger.info(f"全量分箱模型对象已保存至: {binning_dict_path}")

    # 导出 IV 报表
    iv_csv_path = reports_dir / "iv_report.csv"
    transformer.iv_df.to_csv(iv_csv_path, index=False, encoding="utf-8-sig")
    logger.info(f"全量特征 IV 报告已导出至: {iv_csv_path}")

    # 打印前 20 强特征
    print("\n" + "="*70)
    print("Step 8 (Part 1): WOE 分箱与全量特征 IV 排名 (Top 20 特征)")
    print("="*70)
    print(transformer.iv_df.head(20).to_string(index=False))
    print("="*70)

    return transformer.iv_df, train_woe, valid_woe, oot_woe


if __name__ == "__main__":
    config = load_config()
    run_woe_binning_pipeline(config)
