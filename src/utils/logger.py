import os
import sys
import logging
from datetime import datetime
from pathlib import Path


class ColoredFormatter(logging.Formatter):
    """
    控制台彩色日志格式化器
    针对不同的日志级别添加 ANSI 颜色标识，提升控制台排查效率
    """

    # ANSI 转义颜色代码
    COLOR_CODES = {
        logging.DEBUG: "\033[36m",     # 青色
        logging.INFO: "\033[32m",      # 绿色
        logging.WARNING: "\033[33m",   # 黄色
        logging.ERROR: "\033[31m",     # 红色
        logging.CRITICAL: "\033[35m",  # 品红
    }
    RESET_CODE = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        # 获取原始格式化字符串
        log_message = super().format(record)
        # 为控制台输出增加颜色
        color = self.COLOR_CODES.get(record.levelno, self.RESET_CODE)
        return f"{color}{log_message}{self.RESET_CODE}"


def get_logger(name: str = "credit_engine", log_dir: str = "logs") -> logging.Logger:
    """
    获取配置好的 Logger 实例
    同时向控制台 (INFO 级别) 和按日期命名的日志文件 (DEBUG 级别) 输出日志。

    :param name: 日志记录器名称，默认为 'credit_engine'
    :param log_dir: 日志存储目录，默认为 'logs'
    :return: 配置好的 logging.Logger 对象
    """
    logger = logging.getLogger(name)

    # 设置根日志记录器级别为 DEBUG，确保所有级别日志都能被捕捉
    logger.setLevel(logging.DEBUG)

    # 避免重复创建 handler
    if logger.handlers:
        return logger

    # 确保日志目录存在
    log_path = Path(log_dir)
    if not log_path.is_absolute():
        # 如果是相对路径，默认相对于当前工作目录或项目根路径
        log_path = Path.cwd() / log_path
    log_path.mkdir(parents=True, exist_ok=True)

    # 日志文件按日期命名，例如 logs/credit_engine_2026-08-10.log
    today_str = datetime.now().strftime("%Y-%m-%d")
    log_filename = log_path / f"{name}_{today_str}.log"

    # 1. 配置文件 Handler (DEBUG 级别，记录详细的调试信息)
    file_handler = logging.FileHandler(log_filename, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # 2. 配置控制台 Handler (INFO 级别，彩色输出)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_formatter = ColoredFormatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # 防止日志向上级 logger 传递造成重复打印
    logger.propagate = False

    return logger


if __name__ == "__main__":
    # 模块测试代码
    test_logger = get_logger("test_logger")
    test_logger.debug("这是一个 DEBUG 级别的日志消息（仅写文件）")
    test_logger.info("这是一个 INFO 级别的日志消息（控制台+文件）")
    test_logger.warning("这是一个 WARNING 级别的警告消息")
    test_logger.error("这是一个 ERROR 级别的错误消息")
    test_logger.critical("这是一个 CRITICAL 级别的严重错误消息")
