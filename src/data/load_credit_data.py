"""
数据加载与预处理模块

职责：
1. 从 Kaggle 下载 LendingClub 数据集（如果本地不存在）
2. 加载 CSV 原始数据
3. 转换为 Parquet 格式以加速后续读取
4. 生成数据概况报告

使用方式：
    python -m src.data.load_credit_data
"""

import sys
import os
from pathlib import Path

# 确保 src 目录在 Python 路径中
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import pandas as pd
import numpy as np
from datetime import datetime

from utils.logger import get_logger
from utils.helpers import load_config, get_project_root, ensure_dir, timer

logger = get_logger("数据加载")


def download_from_kaggle(output_dir: str) -> Path:
    """
    使用 Kaggle API 下载 LendingClub 数据集。

    前提条件：
    1. 已安装 kaggle 包：pip install kaggle
    2. 已配置 Kaggle API Token：
       - 登录 https://www.kaggle.com → My Account → Create New API Token
       - 将下载的 kaggle.json 放到 ~/.kaggle/ 目录下
       - Windows 路径：C:/Users/<你的用户名>/.kaggle/kaggle.json

    参数:
        output_dir: 数据下载目标目录

    返回:
        下载的文件路径
    """
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        logger.error("未安装 kaggle 包，请运行：pip install kaggle -i https://pypi.tuna.tsinghua.edu.cn/simple")
        raise

    logger.info("正在通过 Kaggle API 下载 LendingClub 数据集...")
    api = KaggleApi()
    api.authenticate()

    # 数据集标识：wordsforthewise/lending-club
    dataset = "wordsforthewise/lending-club"
    ensure_dir(output_dir)

    api.dataset_download_files(dataset, path=output_dir, unzip=True)
    logger.info(f"数据集下载完成，保存至: {output_dir}")

    # 查找下载的 CSV 文件
    csv_files = list(Path(output_dir).glob("*.csv"))
    if csv_files:
        return csv_files[0]
    else:
        raise FileNotFoundError(f"下载目录 {output_dir} 中未找到 CSV 文件")


@timer
def load_raw_data(config: dict) -> pd.DataFrame:
    """
    加载原始 LendingClub 数据集。

    加载策略：
    1. 如果已有 Parquet 格式的缓存文件 → 直接读取（快 5-10 倍）
    2. 如果只有 CSV 原始文件 → 读取 CSV 并缓存为 Parquet
    3. 如果本地没有数据 → 尝试通过 Kaggle API 下载

    参数:
        config: 项目配置字典

    返回:
        pd.DataFrame: 原始数据
    """
    root = get_project_root()
    raw_dir = root / "data" / "raw"
    processed_dir = root / config["data"]["processed_dir"]
    ensure_dir(processed_dir)

    parquet_path = processed_dir / "lending_club_raw.parquet"

    # 策略 1：优先读取 Parquet 缓存
    if parquet_path.exists():
        logger.info(f"检测到 Parquet 缓存文件，直接读取: {parquet_path.name}")
        df = pd.read_parquet(parquet_path)
        logger.info(f"数据加载完成: {df.shape[0]:,} 行 × {df.shape[1]} 列")
        return df

    # 策略 2：查找本地 CSV 文件
    csv_files = list(raw_dir.glob("*.csv"))
    csv_path = None

    if csv_files:
        # 按文件大小排序，取最大的（通常就是主数据文件）
        csv_path = max(csv_files, key=lambda f: f.stat().st_size)
        logger.info(f"找到本地 CSV 文件: {csv_path.name} ({csv_path.stat().st_size / 1024 / 1024:.1f} MB)")
    else:
        # 策略 3：通过 Kaggle API 下载
        logger.warning("本地未找到数据文件，尝试通过 Kaggle API 下载...")
        try:
            csv_path = download_from_kaggle(str(raw_dir))
        except Exception as e:
            logger.error(f"自动下载失败: {e}")
            logger.error("="*60)
            logger.error("请手动下载 LendingClub 数据集：")
            logger.error("1. 访问 https://www.kaggle.com/datasets/wordsforthewise/lending-club")
            logger.error("2. 点击 Download 下载数据")
            logger.error(f"3. 将 CSV 文件放到: {raw_dir}")
            logger.error("="*60)
            raise FileNotFoundError(f"数据目录 {raw_dir} 中未找到数据文件，且自动下载失败")

    # 读取 CSV（针对大文件优化）
    logger.info(f"正在读取 CSV 文件（大文件，请耐心等待）...")

    # 优化：指定低内存模式，处理混合类型列
    df = pd.read_csv(
        csv_path,
        low_memory=False,  # 避免混合类型警告
    )

    logger.info(f"CSV 读取完成: {df.shape[0]:,} 行 × {df.shape[1]} 列")

    # 缓存为 Parquet 格式（后续读取速度快 5-10 倍）
    logger.info(f"正在缓存为 Parquet 格式: {parquet_path.name}")
    df.to_parquet(parquet_path, index=False)
    parquet_size = parquet_path.stat().st_size / 1024 / 1024
    csv_size = csv_path.stat().st_size / 1024 / 1024
    logger.info(f"Parquet 缓存完成: {parquet_size:.1f} MB（原始 CSV: {csv_size:.1f} MB，压缩率: {parquet_size/csv_size:.1%}）")

    return df


def generate_data_profile(df: pd.DataFrame, config: dict) -> dict:
    """
    生成数据概况统计信息。

    参数:
        df: 原始数据 DataFrame
        config: 项目配置字典

    返回:
        dict: 数据概况统计
    """
    logger.info("正在生成数据概况报告...")

    profile = {
        "基本信息": {
            "总行数": f"{df.shape[0]:,}",
            "总列数": df.shape[1],
            "内存占用": f"{df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB",
            "生成时间": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
        "数据类型分布": {
            "数值型 (float64/int64)": int(df.select_dtypes(include=['number']).shape[1]),
            "文本型 (object)": int(df.select_dtypes(include=['object']).shape[1]),
            "其他类型": int(df.shape[1] - df.select_dtypes(include=['number', 'object']).shape[1]),
        },
        "缺失值概况": {
            "有缺失值的列数": int((df.isnull().sum() > 0).sum()),
            "完全无缺失的列数": int((df.isnull().sum() == 0).sum()),
            "缺失率超过50%的列数": int((df.isnull().sum() / len(df) > 0.5).sum()),
            "缺失率超过80%的列数": int((df.isnull().sum() / len(df) > 0.8).sum()),
        },
    }

    # 标签字段概况
    if "loan_status" in df.columns:
        status_counts = df["loan_status"].value_counts()
        profile["标签字段 (loan_status)"] = {
            status: f"{count:,} ({count/len(df)*100:.1f}%)"
            for status, count in status_counts.items()
        }

    # 时间范围（如果有 issue_d 字段）
    if "issue_d" in df.columns:
        issue_dates = pd.to_datetime(df["issue_d"], errors="coerce")
        valid_dates = issue_dates.dropna()
        if len(valid_dates) > 0:
            profile["时间范围"] = {
                "最早放款日期": str(valid_dates.min().date()),
                "最晚放款日期": str(valid_dates.max().date()),
            }

    # 缺失率 Top 20 的字段
    missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    top_missing = missing_pct[missing_pct > 0].head(20)
    if len(top_missing) > 0:
        profile["缺失率 Top 20 字段"] = {
            col: f"{pct:.1f}%" for col, pct in top_missing.items()
        }

    return profile


def save_profile_report(profile: dict, config: dict):
    """
    将数据概况报告保存为 Markdown 文件。

    参数:
        profile: 数据概况字典
        config: 项目配置字典
    """
    root = get_project_root()
    report_dir = root / config["paths"]["reports_dir"]
    ensure_dir(report_dir)
    report_path = report_dir / "data_profile_report.md"

    lines = ["# LendingClub 数据集概况报告\n"]
    lines.append(f"> 自动生成于 {profile['基本信息']['生成时间']}\n")

    for section_name, section_data in profile.items():
        lines.append(f"\n## {section_name}\n")
        lines.append("| 指标 | 值 |")
        lines.append("|---|---|")
        for key, value in section_data.items():
            lines.append(f"| {key} | {value} |")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    logger.info(f"数据概况报告已保存至: {report_path}")


if __name__ == "__main__":
    """
    主入口：加载数据并生成概况报告。
    运行方式：
        cd credit-risk-decision-engine
        .\\venv\\Scripts\\python.exe -c "import sys; sys.path.insert(0,'src'); exec(open('src/data/load_credit_data.py').read())"
    或者：
        .\\venv\\Scripts\\python.exe src/data/load_credit_data.py
    """
    # 加载配置
    config = load_config()

    # 加载数据
    df = load_raw_data(config)

    # 生成数据概况
    profile = generate_data_profile(df, config)

    # 保存报告
    save_profile_report(profile, config)

    # 打印关键信息
    print("\n" + "=" * 60)
    print("数据加载与概况报告生成完成")
    print("=" * 60)
    print(f"  数据规模: {df.shape[0]:,} 行 x {df.shape[1]} 列")
    if "loan_status" in df.columns:
        print(f"  标签分布:")
        for status, count in df["loan_status"].value_counts().items():
            print(f"    {status}: {count:,} ({count/len(df)*100:.1f}%)")
    print("=" * 60)
