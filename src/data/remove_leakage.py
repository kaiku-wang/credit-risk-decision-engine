"""
贷前可用性分析与数据泄露排查模块 (Step 4)

职责：
1. 读取 Step 3 缓存的原始 Parquet 数据
2. 剔除 100% 缺失的列
3. 根据业务时间线（T0），剔除存在严重未来函数（数据泄露）的贷后表现字段
4. 剔除存在内生性（Endogeneity）的平台审批字段
5. 保存为清洗后的无泄露 Parquet 数据

使用方式：
    python -m src.data.remove_leakage
"""

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import pandas as pd
from utils.logger import get_logger
from utils.helpers import load_config, get_project_root, ensure_dir, timer

logger = get_logger("数据泄露排查")

# 定义黑名单：存在明确数据泄露（未来函数）或内生性的变量
LEAKAGE_FEATURES = [
    # 1. 贷后表现变量（PD模型绝对禁用）
    'total_pymnt', 'total_pymnt_inv', 'total_rec_prncp', 'total_rec_int',
    'total_rec_late_fee', 'recoveries', 'collection_recovery_fee',
    'last_pymnt_d', 'last_pymnt_amnt', 'last_credit_pull_d',
    'last_fico_range_high', 'last_fico_range_low', 
    'out_prncp', 'out_prncp_inv',
    'next_pymnt_d', 'pymnt_plan', 'debt_settlement_flag',
    
    # 2. 内生性变量与平台评分结果（包含审批人员评价，属于结果而非输入特征）
    'grade', 'sub_grade', 'int_rate', 'funded_amnt', 'funded_amnt_inv',
    
    # 3. 无用标识符与文本字段
    'id', 'member_id', 'url', 'desc', 'title',
    
    # 4. 各种困难时期/重组相关的严重泄露标签的字段 (衍生自坏客户)
    'hardship_flag', 'hardship_type', 'hardship_reason', 'hardship_status',
    'deferral_term', 'hardship_amount', 'hardship_start_date', 'hardship_end_date',
    'payment_plan_start_date', 'hardship_length', 'hardship_dpd',
    'hardship_loan_status', 'orig_projected_additional_accrued_interest',
    'hardship_payoff_balance_amount', 'hardship_last_payment_amount',
    'debt_settlement_flag_date', 'settlement_status', 'settlement_date',
    'settlement_amount', 'settlement_percentage', 'settlement_term'
]

# 保留名单：用于做切分或作为目标标签，但在特征工程入模时需要特殊处理
# - loan_status: 模型的目标变量（y）
# - issue_d: 用于按时间切分 OOT 验证集
RESERVED_FEATURES = ['loan_status', 'issue_d']

@timer
def remove_leakage_features(config: dict):
    """
    执行数据泄露排查与清洗
    """
    root = get_project_root()
    processed_dir = root / config["data"]["processed_dir"]
    raw_parquet_path = processed_dir / "lending_club_raw.parquet"
    cleaned_parquet_path = processed_dir / "lending_club_cleaned_no_leakage.parquet"

    logger.info(f"开始加载原始 Parquet 数据: {raw_parquet_path.name}")
    try:
        df = pd.read_parquet(raw_parquet_path)
    except FileNotFoundError:
        logger.error(f"找不到原始数据 {raw_parquet_path}，请先运行 load_credit_data.py")
        sys.exit(1)
        
    initial_cols = df.shape[1]
    logger.info(f"初始数据维度: {df.shape[0]:,} 行 × {initial_cols} 列")

    # 步骤 1：剔除 100% 缺失的列 (全空列无任何信息量)
    logger.info("步骤 1：剔除 100% 缺失的列...")
    missing_pct = df.isnull().mean()
    empty_cols = missing_pct[missing_pct == 1.0].index.tolist()
    
    df.drop(columns=empty_cols, inplace=True, errors='ignore')
    logger.info(f"剔除了 {len(empty_cols)} 个全空列: {empty_cols[:5]}...")

    # 步骤 2：剔除黑名单字段 (数据泄露排查)
    logger.info("步骤 2：剔除存在数据泄露和内生性的黑名单字段...")
    cols_to_drop = [col for col in LEAKAGE_FEATURES if col in df.columns]
    
    # 确保没有误删保留名单
    for col in RESERVED_FEATURES:
        if col in cols_to_drop:
            cols_to_drop.remove(col)
            logger.warning(f"注意：{col} 被定义在泄露列表中，但由于它是标签或切分必要字段，将被保留！")
            
    df.drop(columns=cols_to_drop, inplace=True, errors='ignore')
    logger.info(f"剔除了 {len(cols_to_drop)} 个泄露/内生性字段。")
    
    final_cols = df.shape[1]
    dropped_total = initial_cols - final_cols
    
    logger.info(f"清洗完成！总计移除了 {dropped_total} 列。")
    logger.info(f"当前剩余纯净可用字段维度: {df.shape[0]:,} 行 × {final_cols} 列")

    # 保存清洗后的数据
    logger.info(f"正在保存清洗后的数据至: {cleaned_parquet_path.name}")
    df.to_parquet(cleaned_parquet_path, index=False)
    
    # 打印给终端看的总结
    print("\n" + "="*60)
    print("Step 4: 数据泄露排查与清理完成")
    print("="*60)
    print(f"原始列数: {initial_cols}")
    print(f"剔除全空列数: {len(empty_cols)}")
    print(f"剔除泄露/内生列数: {len(cols_to_drop)}")
    print(f"剩余纯净列数: {final_cols}")
    print("="*60)
    print("典型被剔除的贷后表现变量:")
    print(" - total_pymnt (总还款额) -> 泄露了未来还款行为")
    print(" - recoveries (催收回收额) -> 泄露了未来坏账事实")
    print("典型被剔除的内生性变量:")
    print(" - grade / int_rate (平台等级和利率) -> 包含了审批人对风险的已有评判")
    print("="*60)
    
    return final_cols

if __name__ == "__main__":
    config = load_config()
    remove_leakage_features(config)
