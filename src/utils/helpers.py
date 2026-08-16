import os
import time
import yaml
import functools
from pathlib import Path
from typing import Dict, Any, Union, Callable

try:
    from src.utils.logger import get_logger
except ModuleNotFoundError:
    from utils.logger import get_logger

logger = get_logger("helpers")


def get_project_root() -> Path:
    """
    动态获取项目根目录路径。
    寻找标识文件（如 pyproject.toml / configs/config.yaml）所在的顶层目录；
    若未找到标识文件，则返回相对于当前文件的上两级目录。

    :return: 项目根目录 Path 对象
    """
    current_file = Path(__file__).resolve()
    for parent in [current_file] + list(current_file.parents):
        if (parent / "pyproject.toml").exists() or (parent / "configs" / "config.yaml").exists():
            return parent
    # 默认兜底：src/utils/helpers.py -> src/utils -> src -> 项目根目录
    return current_file.parent.parent.parent


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    确保指定的目录存在，若不存在则递归创建。

    :param path: 目录路径（字符串或 Path 对象）
    :return: 规范化后的 Path 对象
    """
    dir_path = Path(path)
    # 如果传入的是带有扩展名的文件路径，则取其父目录
    if dir_path.suffix:
        dir_path = dir_path.parent
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def load_config(config_path: Union[str, Path] = "configs/config.yaml") -> Dict[str, Any]:
    """
    读取 YAML 配置文件并返回字典对象。

    :param config_path: 配置文件路径，可传入相对路径（自动拼接到项目根目录）或绝对路径
    :return: 包含配置信息的字典
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = get_project_root() / path

    if not path.exists():
        error_msg = f"配置文件不存在: {path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    try:
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        logger.info(f"成功加载配置文件: {path.name}")
        return config
    except Exception as e:
        logger.error(f"读取配置文件失败 ({path}): {e}")
        raise e


def timer(func: Callable) -> Callable:
    """
    函数运行时间统计装饰器。
    用于测量特征工程、模型训练等关键步骤的耗时。

    :param func: 被装饰的目标函数
    :return: 包装后的函数
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        logger.info(f"开始执行函数: [{func.__name__}]")
        result = func(*args, **kwargs)
        elapsed_time = time.perf_counter() - start_time
        logger.info(f"函数 [{func.__name__}] 执行完成，耗时: {elapsed_time:.4f} 秒")
        return result

    return wrapper


if __name__ == "__main__":
    # 测试辅助函数
    root = get_project_root()
    print(f"项目根目录: {root}")
    
    cfg = load_config()
    print(f"项目名称: {cfg['project']['name']}")
    
    @timer
    def dummy_task():
        time.sleep(0.5)
        return "完成"

    dummy_task()
