"""项目基础设施验证脚本"""
import sys
sys.path.insert(0, 'src')

from utils.helpers import load_config, get_project_root
from utils.logger import get_logger

# 1. 验证配置加载
print("=" * 50)
print("配置加载验证")
print("=" * 50)
config = load_config('configs/config.yaml')

project = config['project']
sample = config['sample']
features = config['features']
model = config['model']
strategy = config['strategy']
monitoring = config['monitoring']

print(f"项目名称: {project['name']}")
print(f"随机种子: {project['random_seed']}")
print(f"坏标签定义: {sample['bad_label_statuses']}")
print(f"好标签定义: {sample['good_label_statuses']}")
print(f"训练集截止: {sample['train_end_date']}")
print(f"OOT截止: {sample['test_end_date']}")
print(f"IV阈值: {features['iv_threshold']}")
print(f"基准分: {model['scorecard']['base_score']}")
print(f"PDO: {model['scorecard']['pdo']}")
print(f"通过分数线: {strategy['approval_threshold']}")
print(f"PSI稳定阈值: {monitoring['psi_stable']}")

# 2. 验证日志系统
print()
print("=" * 50)
print("日志系统验证")
print("=" * 50)
logger = get_logger("验证脚本")
logger.info("日志系统初始化成功")
logger.info(f"项目根目录: {get_project_root()}")
logger.warning("这是一条警告级别的测试日志")

# 3. 验证项目结构
print()
print("=" * 50)
print("项目结构验证")
print("=" * 50)
from pathlib import Path
root = get_project_root()
expected_dirs = [
    'configs', 'data/raw', 'data/processed', 'docs', 'notebooks',
    'src/data', 'src/features', 'src/models', 'src/evaluation',
    'src/strategy', 'src/monitoring', 'src/api', 'src/dashboard', 'src/utils',
    'artifacts/models', 'artifacts/reports', 'artifacts/figures', 'tests'
]
all_ok = True
for d in expected_dirs:
    path = root / d
    status = "[OK]" if path.exists() else "[MISS]"
    if not path.exists():
        all_ok = False
    print(f"  {status} {d}/")

print()
if all_ok:
    print(">>> ALL PASS! <<<")
else:
    print(">>> SOME MISSING <<<")
