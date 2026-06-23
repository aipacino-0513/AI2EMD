# -*- coding: utf-8 -*-
# @Time       :2025/11/19 20:27
# @AUTHOR     :XU TAO
# @File       :dynamic_ensemble
# @Software   :PyCharm
# @INSTITUTION:Chongqing University

from deepmd.infer import DeepPot
from active_learning.decomposition import MoleculeSOM
from active_learning.dynamic_integration import BaseModel, Integration
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import os
import dpdata
from operator import itemgetter

DEVIATION_THRESHOLDS = {
    (0, 2): 0.0041, (1, 2): 0.0073, (2, 2): 0.0088,
    (0, 1): 0.0075, (1, 1): 0.0075, (2, 1): 0.0075,
    (0, 0): 0.0047, (1, 0): 0.0075, (2, 0): 0.0085,
}


def read_file(file_path):
    try:
        # 检查文件后缀
        _, file_extension = os.path.splitext(file_path)

        # 根据文件后缀设置fmt值
        if file_extension == '.data':
            fmt = "lammps/lmp"
        else:
            fmt = "gromacs/gro"

        # 读取系统数据
        system = dpdata.System(file_path, fmt=fmt, type_map=["Li", "P", "F", "B", "C", "N", "O", "Si", "S", "Cl", "H"])
        return system

    except Exception as e:
        # 添加异常处理，可以根据需要调整
        print(f"读取文件时出错: {e}")
        return None


def calculate_rho(system, selected_models_instances, pbc=True, target_class=None):
    """
    计算并返回偏差势能E_bias与最大势能值的比值
    """
    # 根据target_class选择要使用的模型
    if target_class is not None:
        # 如果指定了特定类别，使用该类别对应的模型
        if target_class in selected_models_instances:
            models_to_use = selected_models_instances[target_class]
        else:
            # 如果该类别没有模型，返回0偏差
            return 0.0, 0, len(system["atom_types"])
    else:
        # 如果没有指定类别，使用所有模型（展平所有类别的模型）
        models_to_use = []
        for model_list in selected_models_instances.values():
            models_to_use.extend(model_list)

    # 如果没有可用的模型，返回0偏差
    if not models_to_use:
        return 0.0, 0, len(system["atom_types"])

    energies = []
    for model in models_to_use:
        try:
            if pbc:
                e = model.eval(
                    system["coords"],
                    system["cells"],
                    system["atom_types"]
                )[0]  # 假设第一个返回值是能量
                energies.append(e)
            else:
                e = model.eval(
                    system["coords"],
                    None,
                    system["atom_types"]
                )[0]  # 假设第一个返回值是能量
                energies.append(e)
        except Exception as e:
            print(f"模型计算失败: {e}")
            continue

    if not energies:
        return 0.0, 0, len(system["atom_types"])

    energies = np.array(energies)
    N_M = len(energies)  # 实际成功计算的模型数量
    N_A = len(system["atom_types"])  # 原子数量

    # 计算能量不确定性指标
    mean_E = np.mean(energies)
    sigma_E_squared = 0.5 * np.sum((energies - mean_E) ** 2) / N_M
    sigma_E = np.sqrt(sigma_E_squared)

    # 计算归一化的ρ值 (单位: eV/atom^1/2)
    rho = np.sqrt(2 / (N_M * N_A)) * sigma_E
    return rho, N_M, N_A


def initialize_models(som_counts, base_model_dir):
    """
    根据 som_counts 字典初始化 BaseModel 实例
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


def models_uncertainty(som_class, base_models, system, pbc):
    """
    计算所有相关模型的偏差，并返回包含模型路径和偏差的字典
    """
    # 检查所有相关类别的偏差是否都大于阈值
    deviation_details = {}
    model_deviation_dict = {}

    # 首先为所有类别选择模型
    selected_models = {}
    for model in base_models:
        model_categories = set(model.som_class)
        for target_class in set(som_class):
            # 检查目标分类是否在模型支持的分类中
            if target_class in model_categories and os.path.exists(model.model_dir):
                # 初始化该类别的模型集合
                if target_class not in selected_models:
                    selected_models[target_class] = set()

                # 添加模型文件路径
                model_files = [f for f in os.listdir(model.model_dir) if f.endswith('.pb') or f.endswith('.pth')]
                # model_files = [f for f in os.listdir(model.model_dir) if f.endswith('.pb') or f.endswith('1000000.pt')]
                for model_file in model_files:
                    model_path = os.path.join(model.model_dir, model_file)
                    selected_models[target_class].add(model_path)
    print(selected_models)
    # 将路径转换为模型实例
    selected_models_instances = {}
    for target_class, model_paths in selected_models.items():
        selected_models_instances[target_class] = []
        for model_path in model_paths:
            try:
                model = DeepPot(model_path)
                selected_models_instances[target_class].append(model)
            except Exception as e:
                print(f"加载模型失败 {model_path}: {e}")
                continue

    # 计算每个类别的rho值，并为每个模型路径记录偏差
    for target_class in set(som_class):
        # 计算当前类别的rho值
        rho, N_M, N_A = calculate_rho(system, selected_models_instances, pbc, target_class=target_class)

        # 获取该类别对应的阈值
        threshold = DEVIATION_THRESHOLDS.get(target_class, 0.0057)  # 默认阈值

        # 记录偏差详情
        deviation_details[target_class] = (rho, threshold, N_M, N_A)
        print(f"类别 {target_class}: rho={rho:.6f}, 阈值={threshold}, N_M={N_M}, N_A={N_A}")

        # 为该类别下的所有模型路径记录相同的偏差值
        if target_class in selected_models:
            for model_path in selected_models[target_class]:
                model_deviation_dict[model_path] = rho
    print(model_deviation_dict)
    return model_deviation_dict, selected_models_instances


def main(smiles_list, structure_file, float32: bool = False, pbc: bool = True):
    PROJECT_PATH = str(Path(__file__).parent)
    EXCEL_PATH = os.path.join(PROJECT_PATH, "final_smiles.xlsx")
    df = pd.read_excel(EXCEL_PATH)
    som_path = f"/home/aipacino/AI2EMD/hierarchical_active_learning_plus/SOM.pkl"

    msom = MoleculeSOM(som_path=som_path)
    # 初始化 SOM 计数 (即使没有 SMILES 输入，也需要这个来初始化模型结构)
    som_counts = msom.fit(df)

    # =============== 修改点：判断 smiles_list 是否存在 ===============
    if smiles_list:
        print(f"检测到输入SMILES，正在预测分类...")
        som_class = msom.predict_category(smiles_list)
    else:
        print(f"未提供SMILES，使用默认SOM类别集合...")
        som_class = [(0, 0), (0, 2), (1, 2), (2, 2), (2, 0), (0, 1)]
    # =============================================================

    if float32:
        base_model_dir = os.path.join(PROJECT_PATH, "BaseModels_float32")
    else:
        base_model_dir = os.path.join(PROJECT_PATH, "BaseModels")

    base_models = initialize_models(som_counts, base_model_dir)
    system = read_file(structure_file)

    # 获取模型偏差字典
    model_deviation_dict, selected_models_instances = models_uncertainty(som_class, base_models, system, pbc)

    # 找到偏差最小的模型路径
    if model_deviation_dict:
        best_model_path = min(model_deviation_dict.items(), key=lambda x: x[1])[0]
        min_deviation = model_deviation_dict[best_model_path]
        print(f"最佳模型路径: {best_model_path}")
        print(f"最小偏差值: {min_deviation:.6f}")

        return best_model_path
    else:
        print("未找到可用的模型")
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # =============== 修改点：required=False ===============
    parser.add_argument('-s', type=str, required=False, default=None, help="体系溶剂smiles (可选)")
    # ====================================================
    parser.add_argument('-f', type=str, required=True, help="体系结构文件路径，gro或lammps/data")
    parser.add_argument('--float32', action='store_true', help="单精度模型")
    parser.add_argument('--pbc', action='store_true', help="周期性结构")

    args = parser.parse_args()

    # 处理 smiles 参数
    if args.s:
        smiles_list = args.s.split(',')
    else:
        smiles_list = None

    best_model = main(smiles_list, args.f, args.float32, args.pbc)
    print(f"最佳模型: {best_model}")
    print(f"====================================动态集成完成====================================")