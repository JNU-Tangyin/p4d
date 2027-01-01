"""
一键运行所有E1-E5实验脚本
"""

import os
import sys
import subprocess
import time

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def run_command(cmd, description):
    """
    运行命令并打印输出

    Args:
        cmd: 命令列表
        description: 任务描述
    """
    print(f"\n{'='*70}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*70}\n")

    start_time = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - start_time

    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)

    print(f"\n{description} completed in {elapsed/60:.2f} minutes")
    print(f"Exit code: {result.returncode}")

    return result.returncode == 0


def main():
    """主函数"""
    print("E1-E5实验一键运行脚本")
    print("="*70)

    # 检查环境
    print("\n[步骤0] 检查环境...")
    try:
        import physo
        import pysr
        import gplearn
        print("✓ 所有依赖库已安装")
    except ImportError as e:
        print(f"✗ 依赖检查失败: {e}")
        print("请先运行: pip install physo pysr gplearn")
        return

    # 创建输出目录
    os.makedirs('outputs', exist_ok=True)
    os.makedirs('figures', exist_ok=True)
    print("✓ 输出目录已创建")

    # 定义实验顺序
    experiments = [
        {
            'name': 'E4: 回归Ablation（最快）',
            'cmd': ['python', 'experiments/E4_regression_ablation.py'],
            'priority': 'P1',
            'estimated_time': '5分钟'
        },
        {
            'name': 'E1: SR方法对比- PhySO（核心）',
            'cmd': ['python', 'experiments/E1_sr_comparison.py', '--method', 'physo', '--epochs', '15', '--n_folds', '10'],
            'priority': 'P1',
            'estimated_time': '120分钟'
        },
        {
            'name': 'E1: SR方法对比- PySR',
            'cmd': ['python', 'experiments/E1_sr_comparison.py', '--method', 'pysr', '--epochs', '15', '--n_folds', '10'],
            'priority': 'P1',
            'estimated_time': '90分钟'
        },
        {
            'name': 'E1: SR方法对比- gplearn',
            'cmd': ['python', 'experiments/E1_sr_comparison.py', '--method', 'gplearn', '--epochs', '15', '--n_folds', '10'],
            'priority': 'P1',
            'estimated_time': '60分钟'
        },
        {
            'name': 'E2: Seed敏感性分析',
            'cmd': ['python', 'experiments/E2_seed_sensitivity.py', '--epochs', '15'],
            'priority': 'P2',
            'estimated_time': '360分钟'
        },
        {
            'name': 'E3: 计算成本测量',
            'cmd': ['python', 'experiments/E3_computational_cost.py'],
            'priority': 'P2',
            'estimated_time': '10分钟'
        },
        {
            'name': 'E5: Policy Regret计算',
            'cmd': ['python', 'experiments/E5_policy_regret.py'],
            'priority': 'P2',
            'estimated_time': '1分钟'
        }
    ]

    # 询问用户要运行哪些实验
    print("\n可用实验:")
    for i, exp in enumerate(experiments, 1):
        print(f"{i}. {exp['name']} [{exp['priority']}]")
        print(f"   预计时间: {exp['estimated_time']}")

    print("\n选项:")
    print("0. 运行所有实验（不推荐，时间很长）")
    print("1-7. 运行特定实验")
    print("q. 退出")

    choice = input("\n请选择要运行的实验（输入数字或选项）: ").strip()

    if choice.lower() == 'q':
        print("已退出")
        return
    elif choice == '0':
        selected_indices = list(range(len(experiments)))
    else:
        try:
            selected_indices = [int(choice) - 1]
        except ValueError:
            print("无效选择，已退出")
            return

    # 运行选中的实验
    total_start = time.time()
    success_count = 0
    failed_experiments = []

    for idx in selected_indices:
        if idx < 0 or idx >= len(experiments):
            continue

        exp = experiments[idx]
        print(f"\n\n{'#'*70}")
        print(f"# 开始: {exp['name']}")
        print(f"# 预计时间: {exp['estimated_time']}")
        print(f"{'#'*70}")

        success = run_command(exp['cmd'], exp['name'])

        if success:
            success_count += 1
        else:
            failed_experiments.append(exp['name'])

    # 总结
    total_elapsed = time.time() - total_start
    print(f"\n\n{'='*70}")
    print("实验运行完成")
    print(f"{'='*70}")
    print(f"总运行时间: {total_elapsed/60:.2f} 分钟")
    print(f"成功: {success_count}/{len(selected_indices)}")

    if failed_experiments:
        print(f"\n失败的实验:")
        for name in failed_experiments:
            print(f"  - {name}")

    print(f"\n结果保存在 outputs/ 和 figures/ 目录")


if __name__ == "__main__":
    main()
