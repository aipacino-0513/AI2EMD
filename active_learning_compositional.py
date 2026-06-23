# -*- coding: utf-8 -*-
# @Time       :2025/07/31 19:50
# @AUTHOR     :XU TAO
# @File       :active_learning_compositional
# @Software   :PyCharm
# @INSTITUTION:Chongqing University

import os
import sys
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from operator import itemgetter
from deepmd.infer import DeepPot
from active_learning.decomposition import MoleculeSOM
from active_learning.dynamic_integration import BaseModel, Integration
from active_learning.generate_dpdata import convert_data
from active_learning.active_selection import CombinationGenerator, Combination
from active_learning.myjson import load_json, modify_json
import dpdata
from pathlib import Path
from tqdm import tqdm
from rdkit.Chem import Descriptors
from rdkit import Chem
from typing import List, Dict, Set
from active_learning.runner import run_cmd_parallel, run_aimd_sequential
import os

# 全局路径
PROJECT_PATH = str(Path(__file__).parent)
EXCEL_PATH = os.path.join(PROJECT_PATH, "final_smiles.xlsx")
SIMULATION_PATH = os.path.join(PROJECT_PATH, "simulation_data")

# 定义不同SOM类别对应的阈值
DEVIATION_THRESHOLDS = {
    (0, 2): 0.0041, (1, 2): 0.0073, (2, 2): 0.0088,
    (0, 1): 0.0075, (1, 1): 0.0075, (2, 1): 0.0075,
    (0, 0): 0.0047, (1, 0): 0.0075, (2, 0): 0.0085,
}


def timestamp():
    """Return formatted timestamp string"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def tprint(*args, **kwargs):
    """Print with timestamp prefix"""
    ts = timestamp()
    max_length = 200  # Maximum line length before wrapping
    message = " ".join(str(arg) for arg in args)

    # Split long messages into multiple lines
    if len(message) > max_length - 25:  # Reserve 25 chars for timestamp
        lines = []
        while message:
            lines.append(message[:max_length - 25])
            message = message[max_length - 25:]
    else:
        lines = [message]

    # Print each line with timestamp
    for i, line in enumerate(lines):
        prefix = f"[{ts}] " if i == 0 else " " * (len(ts) + 2)  # Align subsequent lines
        print(f"{prefix}{line}", **kwargs)


def calculate_rho(comb, selected_models_instances, target_class=None):
    """
    计算并返回偏差势能E_bias与最大势能值的比值

    参数:
    - system_dp: 包含coords、cells、atom_types的系统数据
    - selected_models: 按类别分类的模型字典（值是模型路径列表）
    - target_class: 指定要计算的类别，如果为None则使用所有模型

    返回:
    - rho: 归一化的ρ值 (单位: eV/atom^1/2)
    - N_M: 实际使用的模型数量
    - N_A: 原子数量
    """
    npt_gro_path = os.path.join(comb.cmd_working_dir, "NPT.gro")
    system_dp = dpdata.System(npt_gro_path, fmt="gro",
                              type_map=["Li", "P", "F", "B", "C", "N", "O", "Si", "S", "Cl", "H"])

    # 根据target_class选择要使用的模型
    if target_class is not None:
        # 如果指定了特定类别，使用该类别对应的模型
        if target_class in selected_models_instances:
            models_to_use = selected_models_instances[target_class]
        else:
            # 如果该类别没有模型，返回0偏差
            return 0.0, 0, len(system_dp["atom_types"])
    else:
        # 如果没有指定类别，使用所有模型（展平所有类别的模型）
        models_to_use = []
        for model_list in selected_models_instances.values():
            models_to_use.extend(model_list)

    # 如果没有可用的模型，返回0偏差
    if not models_to_use:
        return 0.0, 0, len(system_dp["atom_types"])

    energies = []
    for model in models_to_use:
        try:
            e = model.eval(
                system_dp["coords"],
                system_dp["cells"],
                system_dp["atom_types"]
            )[0]  # 假设第一个返回值是能量
            energies.append(e)
        except Exception as e:
            print(f"模型计算失败: {e}")
            continue

    if not energies:
        return 0.0, 0, len(system_dp["atom_types"])

    energies = np.array(energies)
    N_M = len(energies)  # 实际成功计算的模型数量
    N_A = len(system_dp["atom_types"])  # 原子数量

    # 计算能量不确定性指标
    mean_E = np.mean(energies)
    sigma_E_squared = 0.5 * np.sum((energies - mean_E) ** 2) / N_M
    sigma_E = np.sqrt(sigma_E_squared)

    # 计算归一化的ρ值 (单位: eV/atom^1/2)
    rho = np.sqrt(2 / (N_M * N_A)) * sigma_E
    return rho, N_M, N_A


def initialize_models(som_counts, base_model_dir):
    """
    根据 som_counts 字典初始化 BaseModel 实例：
    - 前4个热区，每个创建2个 BaseModel
    - 剩余较冷区，合并为2个共享模型
    返回：BaseModel 实例列表
    """
    # 对 SOM 坐标按分子数量降序排序
    sorted_som = sorted(som_counts.items(), key=itemgetter(1), reverse=True)

    # 前4个最多的坐标
    top_coords = [coord for coord, _ in sorted_som[:5]]

    # 剩下的5个较少的坐标
    rest_coords = [coord for coord, _ in sorted_som[5:9]]  # 取前9共9个点，剩5个

    models = []

    # 为前5个热区坐标，每个分配2个模型
    for i, coord in enumerate(top_coords):
        for j in range(2):
            model_path = os.path.join(base_model_dir, f"model_top{i}_v{j}")
            model = BaseModel(model_dir=model_path, som_class=coord)
            models.append(model)
            print(f"类别{coord}模型路径为{model_path}")

    # 为剩余坐标分配2个共享模型
    for k in range(2):
        model_path = os.path.join(base_model_dir, f"model_rest_v{k}")
        model = BaseModel(model_dir=model_path, som_class=rest_coords)
        models.append(model)
        print(f"剩余模型路径为{model_path}")
    return models


def acquire_cmd_not_finished(iter_number: int) -> List[Combination]:
    """返回cmd-finished为false的combs"""
    combinations = []
    # 查找所有组合文件夹
    comb_folders = []
    iter_path = os.path.join(SIMULATION_PATH, f"iter_{iter_number}")
    # 遍历SIMULATION_PATH下所有子文件夹，查找包含config.json的文件夹
    if os.path.exists(iter_path):
        for root, dirs, files in os.walk(iter_path):
            if "config.json" in files:
                comb_folders.append(root)
    else:
        tprint(f"警告：路径 {iter_path} 不存在")
        return combinations

    for folder in comb_folders:
        config_path = os.path.join(folder, "config.json")
        if os.path.exists(config_path):
            try:
                comb = Combination(config_path)
                if not comb.cmd_finished:
                    combinations.append(comb)
                    print("未完成cmd组合:", comb.name)
            except Exception as e:
                tprint(f"读取配置文件 {config_path} 出错: {e}")
                continue

    tprint(f"共找到 {len(combinations)} 个未完成GROMACS的组合")
    return combinations


def acquire_all_cmd_finished(iter_number: int) -> List[Combination]:
    """返回cmd-finished为true和aimd-selected为false的combs"""
    combinations = []
    # 查找所有组合文件夹
    comb_folders = []
    iter_path = os.path.join(SIMULATION_PATH, f"iter_{iter_number}")
    # 遍历SIMULATION_PATH下所有子文件夹，查找包含config.json的文件夹
    if os.path.exists(iter_path):
        for root, dirs, files in os.walk(iter_path):
            if "config.json" in files:
                comb_folders.append(root)
    else:
        tprint(f"警告：路径 {iter_path} 不存在")
        return combinations

    for folder in comb_folders:
        config_path = os.path.join(folder, "config.json")
        if os.path.exists(config_path):
            try:
                comb = Combination(config_path)
                if comb.cmd_finished and not comb.aimd_selected:
                    combinations.append(comb)
                    print("未完成不确定性计算的组合:", comb.name)
            except Exception as e:
                tprint(f"读取配置文件 {config_path} 出错: {e}")
                continue

    tprint(f"共找到 {len(combinations)} 个完成CMD，未完成不确定性计算的组合")
    return combinations


def acquire_aimd_not_finished(iter_number: int) -> List[Combination]:
    """返回cmd-finished为true, aimd-finished为false的combs"""
    combinations = []
    comb_folders = []
    iter_path = os.path.join(SIMULATION_PATH, f"iter_{iter_number}")
    # 遍历SIMULATION_PATH下所有子文件夹，查找包含config.json的文件夹
    if os.path.exists(iter_path):
        for root, dirs, files in os.walk(iter_path):
            if "config.json" in files:
                comb_folders.append(root)
    else:
        tprint(f"警告：路径 {iter_path} 不存在")
        return combinations
    cmd_finished_count = 0
    aimd_selected_count = 0
    aimd_finished_count = 0
    for folder in comb_folders:
        config_path = os.path.join(folder, "config.json")
        if os.path.exists(config_path):
            try:
                comb = Combination(config_path)
                if comb.cmd_finished:
                    cmd_finished_count = cmd_finished_count + 1
                    if comb.aimd_selected:
                        aimd_selected_count = aimd_selected_count + 1
                        if comb.aimd_finished:
                            aimd_finished_count = aimd_finished_count + 1
                        else:
                            combinations.append(comb)
                            print("未完成aimd组合:", comb.name)
            except Exception as e:
                tprint(f"读取配置文件 {config_path} 出错: {e}")
                continue

    tprint(f"\nAIMD汇总信息："
           f"\n共完成 {cmd_finished_count} 个cmd模拟，排除{cmd_finished_count-aimd_selected_count}个低偏差组合"
           f"\n已完成 {aimd_finished_count}个AIMD模拟，仍需进行 {len(combinations)} 个AIMD\n")
    return combinations


def process_combination_uncertainty(comb, base_models):
    """处理单个组合的不确定性计算"""
    tprint(f"计算模型不确定性: {comb.name}, SOM类别: {comb.som_class}")

    # 检查所有相关类别的偏差是否都大于阈值
    all_deviations_above_threshold = True
    deviation_details = {}

    # 首先为所有类别选择模型
    selected_models = {}
    for model in base_models:
        model_categories = set(model.som_class)

        for target_class in set(comb.som_class):
            # 检查目标分类是否在模型支持的分类中
            if target_class in model_categories and os.path.exists(model.model_dir):
                # 初始化该类别的模型集合
                if target_class not in selected_models:
                    selected_models[target_class] = set()

                # 添加模型文件路径
                model_files = [f for f in os.listdir(model.model_dir) if f.endswith('.pb') or f.endswith('.pth')]
                for model_file in model_files:
                    model_path = os.path.join(model.model_dir, model_file)
                    selected_models[target_class].add(model_path)

    # 将路径转换为模型实例
    selected_models_instances = {}
    for target_class, model_paths in selected_models.items():
        selected_models_instances[target_class] = []
        for model_path in model_paths:
            try:
                model = DeepPot(model_path)
                selected_models_instances[target_class].append(model)
            except Exception as e:
                tprint(f"加载模型失败 {model_path}: {e}")
                continue

    # 计算每个类别的rho值
    for target_class in set(comb.som_class):
        # 计算当前类别的rho值
        rho, N_M, N_A = calculate_rho(comb, selected_models_instances, target_class=target_class)

        # 获取该类别对应的阈值
        threshold = DEVIATION_THRESHOLDS.get(target_class, 0.0057)  # 默认阈值
        # 记录偏差详情
        deviation_details[target_class] = (rho, threshold, N_M, N_A)
        tprint(f"组合 {comb.name} 类别 {target_class}: rho={rho:.6f}, 阈值={threshold}, N_M={N_M}, N_A={N_A}")

        # 检查是否所有偏差都大于阈值
        if rho <= threshold:
            all_deviations_above_threshold = False

    # 只有当所有类别的偏差都大于阈值时，才选择该组合
    if all_deviations_above_threshold:
        # 更新JSON标记为选择
        modify_json(
            comb.config_json_path,
            modifications=[
                (["aimd", "selected"], True)
            ]
        )
        tprint(f"选择 {comb.name} 进行 AIMD")
        return True
    else:
        tprint(f"移除低偏差数据: {comb.name}")
        return True


def acquire_all_aimd_finished(iter_number: int) -> List[Combination]:
    """aimd-finished为true的combs"""
    combinations = []
    comb_folders = []
    iter_path = os.path.join(SIMULATION_PATH, f"iter_{iter_number}")
    # 遍历SIMULATION_PATH下所有子文件夹，查找包含config.json的文件夹
    if os.path.exists(iter_path):
        for root, dirs, files in os.walk(iter_path):
            if "config.json" in files:
                comb_folders.append(root)
    else:
        tprint(f"警告：路径 {iter_path} 不存在")
        return combinations

    for folder in comb_folders:
        config_path = os.path.join(folder, "config.json")
        if os.path.exists(config_path):
            try:
                comb = Combination(config_path)
                if comb.aimd_finished:
                    combinations.append(comb)
            except Exception as e:
                tprint(f"读取配置文件 {config_path} 出错: {e}")
                continue

    tprint(f"共找到 {len(combinations)} 个AIMD已完成的组合")
    return combinations


def main(cores, iter_number: int = 1, cmd_restart: bool = False, aimd_restart: bool = False):
    """主动学习主循环"""
    try:
        tprint("\n=================================== 主动学习开始 ===================================")
        tprint(f"参数: CPU核心={cores}, 迭代轮次={iter_number}, cmd_restart={cmd_restart}, aimd_restart={aimd_restart}")
        np.random.seed(42)

        # 检查必要文件是否存在
        if not os.path.exists(EXCEL_PATH):
            tprint(f"错误: Excel文件不存在: {EXCEL_PATH}")
            return False

        ETA_FILE = f"/home/aipacino/AI2EMD/hierarchical_active_learning_plus/eta_{iter_number - 1}.xlsx"
        df = pd.read_excel(EXCEL_PATH)
        smiles_list = df["SMILES"].tolist()

        tprint(f"\n=== 初始化 MoleculeSOM ===")
        som_path = f"/home/aipacino/AI2EMD/hierarchical_active_learning_plus/SOM.pkl"

        msom = MoleculeSOM(som_path=som_path)
        som_counts = msom.fit(df)
        tprint(f"SOM 训练完成 SOM模型坐标及对应分子数目为：\n {som_counts}")

        # 读取溶剂数据库
        df['Molecular_Weight'] = df['SMILES'].apply(lambda x: Descriptors.MolWt(Chem.MolFromSmiles(x)))

        # 初始化生成器
        generator = CombinationGenerator(EXCEL_PATH, msom, iter_number=iter_number, eta_file=ETA_FILE)

        # 初始化模型
        base_model_dir = os.path.join(PROJECT_PATH, "BaseModels")
        base_models = initialize_models(som_counts, base_model_dir)
        tprint(f"\n共初始化 {len(base_models)} 个 BaseModel 实例。")
        integration = Integration(base_models, msom)

        tprint(f"\n============================= 迭代轮次 {iter_number} =============================")

        # 根据模式获取组合
        if aimd_restart:
            # AIMD重启模式：跳过CMD和偏差计算，直接从AIMD开始
            tprint("AIMD重启模式: 跳过CMD和偏差计算，直接进行AIMD模拟")
            combinations_aimd = acquire_aimd_not_finished(iter_number)
        else:
            if cmd_restart:
                # CMD重启模式：获取未完成的GROMACS组合
                tprint("CMD重启模式: 获取未完成的GROMACS组合")
                combinations_cmd = acquire_cmd_not_finished(iter_number)
            else:
                # 初始化模式：生成新组合
                tprint("初始化模式: 生成新组合")
                combinations_cmd = generator.generate_combinations(405, 97)

            # 运行CMD模拟
            if combinations_cmd:
                run_cmd_parallel(combinations_cmd, cores)

            # CMD全部运行结束后，查找所有cmd=true的进行模型偏差计算
            combinations_rho = acquire_all_cmd_finished(iter_number)
            if combinations_rho:
                successful_combinations = 0
                for comb in tqdm(combinations_rho, desc="计算模型不确定性", unit="组合"):
                    try:
                        if process_combination_uncertainty(comb, base_models):
                            successful_combinations += 1
                    except Exception as e:
                        tprint(f"处理组合 {comb.name} 时发生错误: {str(e)}")
                        continue

                tprint(f"成功处理 {successful_combinations}/{len(combinations_rho)} 个组合的偏差计算")

            # 获取AIMD组合
            tprint("cmd及rho计算已完成，进行aimd模拟")
            combinations_aimd = acquire_aimd_not_finished(iter_number)

        # 运行AIMD模拟
        if combinations_aimd:
            tprint(f"选择 {len(combinations_aimd)} 个组合进行AIMD模拟")
            successful_aimd = 0
            failed_combinations = []  # 保存失败的组合名称和错误信息
            pbar = tqdm(combinations_aimd, desc="AIMD模拟进度", unit="组合")

            for comb in pbar:
                pbar.set_postfix_str(f"当前: {comb.name}")
                try:
                    run_aimd_sequential(comb, cores)
                    successful_aimd += 1
                except Exception as e:
                    error_msg = str(e)
                    failed_combinations.append(comb.name)
                    tprint(f"AIMD模拟失败 {comb.name}: {error_msg}")
                    continue

            # 打印统计结果
            tprint(f"AIMD模拟完成: {successful_aimd}/{len(combinations_aimd)} 成功")

            # 如果有失败的组合，打印详细信息
            if failed_combinations:
                tprint(f"失败的组合 ({len(failed_combinations)} 个):\n{failed_combinations}")
            else:
                tprint("所有AIMD模拟均成功完成")

        else:
            tprint("无高偏差系统，跳过 AIMD")

        # 处理AIMD数据并更新模型
        tprint("处理 AIMD 数据...")
        combinations = acquire_all_aimd_finished(iter_number)
        if combinations:
            if convert_data(combinations, iter_number, cores):
                integration.update_train(smiles_list, iter_number, numb_steps=200000, level='aimd')
                tprint(f"已更新训练集")
            else:
                tprint("数据转换失败")
        else:
            tprint("无新 AIMD 数据，跳过更新")

        return True

    except Exception as e:
        tprint(f"主动学习主循环发生严重错误: {str(e)}")
        return False


if __name__ == "__main__":
    tprint("=== 启动主动学习程序 ===")
    parser = argparse.ArgumentParser()
    parser.add_argument('--cores', type=int, required=True, help="CPU 核心数")
    parser.add_argument('--iter_number', type=int, default=1, help="迭代轮次")
    parser.add_argument('--cmd_restart', action='store_true', help="重启CMD")
    parser.add_argument('--aimd_restart', action='store_true', help="重启AIMD")
    args = parser.parse_args()

    main(args.cores, args.iter_number, args.cmd_restart, args.aimd_restart)
    print(f"====================================第{args.iter_number}次迭代完成====================================")