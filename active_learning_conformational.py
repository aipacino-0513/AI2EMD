# -*- coding: utf-8 -*-
# @Time       :2025/08/07 12:24
# @AUTHOR     :XU TAO
# @File       :active_learning_conformational
# @Software   :PyCharm
# @INSTITUTION:Chongqing University

import os
import time
import subprocess
import dpdata
import pandas as pd
from datetime import datetime
from active_learning.generate_dpdata import convert_data_fp
from deepmd.infer import DeepPot as DeepPot      # 计算偏差
from active_learning.dynamic_integration import BaseModel, Integration
from active_learning.decomposition import MoleculeSOM
from active_learning.active_selection import Combination
from operator import itemgetter
import numpy as np
import re
from typing import List, Dict
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors
from tqdm import tqdm
import argparse
from active_learning.myjson import load_json, modify_json
import shutil


PROJECT_PATH = str(Path(__file__).parent)
SIMULATION_PATH = os.path.join(PROJECT_PATH, "simulation_data")
GRO2PDB_PATH = str(Path(__file__).parent / 'utils/gro2pdb.inp')
PDB2FP_PATH = str(Path(__file__).parent / 'utils/pdb2fp.inp')
EXCEL_PATH = Path(__file__).parent / "final_smiles.xlsx"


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

    # 为剩余坐标分配2个共享模型
    for k in range(2):
        model_path = os.path.join(base_model_dir, f"model_rest_v{k}")
        model = BaseModel(model_dir=model_path, som_class=rest_coords)
        models.append(model)

    return models


def calculate_rho(system_dp, selected_models, target_class=None):
    """
    计算并返回偏差势能E_bias与最大势能值的比值

    参数:
    - system_dp: 包含coords、cells、atom_types的系统数据
    - selected_models: 按类别分类的模型字典（值是模型实例列表）
    - target_class: 指定要计算的类别，如果为None则使用所有模型

    返回:
    - rho: 归一化的ρ值 (单位: eV/atom^1/2)
    - N_M: 实际使用的模型数量
    - N_A: 原子数量
    """
    # 根据target_class选择要使用的模型
    if target_class is not None:
        # 如果指定了特定类别，使用该类别对应的模型
        if target_class in selected_models:
            models_to_use = selected_models[target_class]
        else:
            # 如果该类别没有模型，返回0偏差
            return 0.0, 0, len(system_dp["atom_types"])
    else:
        # 如果没有指定类别，使用所有模型（展平所有类别的模型）
        models_to_use = []
        for model_list in selected_models.values():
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


def acquire_dpmd_not_finished(iter_number: int) -> List[Combination]:
    """返回aimd-finished为true, dpmd-finished为false的combs"""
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
                if comb.aimd_finished and not comb.dpmd_finished:
                    combinations.append(comb)
            except Exception as e:
                tprint(f"读取配置文件 {config_path} 出错: {e}")
                continue

    tprint(f"共找到 {len(combinations)} 个未进行DPMD的组合")
    return combinations


def run_simulation_lmp(
        comb,
        model_path: str
):
    os.makedirs(comb.dpmd_working_dir, exist_ok=True)
    original_dir = os.getcwd()

    # LAMMPS输入文件内容
    LAMMPS_INPUT_CONTENT = f"""
units           metal
boundary        p p p
atom_style      atomic
neighbor        1.0 bin
box          tilt large
read_data mix.data
change_box   all triclinic
mass 1 6.941
mass 2 30.973762
mass 3 18.998403
mass 4 10.811
mass 5 12.0107
mass 6 14.0067
mass 7 15.9994
mass 8 28.0855
mass 9 32.065
mass 10 35.453
mass 11 1.00794

pair_style	deepmd {model_path}
pair_coeff      * *

thermo_style    custom step temp pe ke etotal press vol lx ly lz pxy pxz pyz
thermo          {comb.cfg["dpmd"]["interval"]}
dump            1 all custom {comb.cfg["dpmd"]["interval"]} dpmd.lammpstrj id type x y z fx fy fz
dump_modify 1 element Li P F B C N O Si S Cl H

velocity        all create {comb.cfg["global"]["T_VALUES"]} 23456789
fix             1 all nvt temp {comb.cfg["global"]["T_VALUES"]} {comb.cfg["global"]["T_VALUES"]} 0.100000

timestep        {comb.cfg["dpmd"]["time_step"]}
run             {comb.cfg["dpmd"]["dpmd_steps"]}
"""

    try:
        os.chdir(comb.dpmd_working_dir)
        for item in os.listdir("."):
            item_path = os.path.join(".", item)
            print("cmd-restart: remove files:", item_path)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            else:
                shutil.rmtree(item_path)
        # 读取AIMD数据
        try:
            ls = dpdata.LabeledSystem(comb.aimd_working_dir, cp2k_output_name='aimd.out', fmt='cp2k/aimd_output',
                                      type_map=["Li", "P", "F", "B", "C", "N", "O", "Si", "S", "Cl", "H"])
            ls[-1].to_lmp("mix.data")
        except Exception as e:
            tprint(f"读取AIMD数据失败: {str(e)}")
            return False

        traj_path = os.path.join(comb.dpmd_working_dir, "dpmd.lammpstrj")
        output_file = "dpmd.log"

        # 创建输入文件
        try:
            with open("dpmd.lammps", "w") as f:
                f.write(LAMMPS_INPUT_CONTENT)
                input_file = f.name
        except Exception as e:
            tprint(f"创建LAMMPS输入文件失败: {str(e)}")
            return False

        # 运行LAMMPS模拟
        try:
            tprint(f"开始运行LAMMPS模拟，调用模型路径为{model_path}")
            with open(output_file, "a") as f:
                f.write(f"\n=== LAMMPS运行开始 ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n")

                cmd = ['lmp', '-i', input_file]
                process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
                process.wait()

                if process.returncode != 0:
                    raise subprocess.CalledProcessError(process.returncode, 'lmp')

            # 检查轨迹文件是否生成
            if not os.path.exists(traj_path):
                tprint(f"警告: 轨迹文件未生成: {traj_path}")
                return False
            modify_json(
                comb.config_json_path,
                modifications=[
                    (["dpmd", "finished"], True)
                ]
            )
            tprint("LAMMPS模拟运行成功")
            return traj_path

        except subprocess.CalledProcessError as e:
            tprint(f"LAMMPS进程执行失败，返回码: {e.returncode}")
            return False
        except FileNotFoundError:
            tprint("LAMMPS可执行文件未找到，请检查LAMMPS安装")
            return False
        except Exception as e:
            tprint(f"LAMMPS模拟运行失败: {str(e)}")
            return False

    except Exception as e:
        tprint(f"运行LAMMPS模拟时发生未知错误: {str(e)}")
        return False
    finally:
        try:
            os.chdir(original_dir)
        except Exception as e:
            tprint(f"切换回原目录失败: {str(e)}")


def run_cp2k_calculation(fp_dir, n_cores: int = 190):
    """运行CP2K单点能计算"""
    original_dir = os.getcwd()
    try:
        os.chdir(fp_dir)
        cmd = f"mpirun -np {n_cores} cp2k.popt fp.inp > fp.out"
        try:
            subprocess.run(cmd, shell=True, check=True, timeout=3600)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"CP2K计算失败: {str(e)}")
    finally:
        os.chdir(original_dir)


def structure2fp(config_json, fp_dir, gro_path):
    """生成CP2K输入文件"""
    origin_dir = os.getcwd()
    fp_path = os.path.join(fp_dir, "fp.inp")

    try:
        os.chdir(fp_dir)
        # 运行Multiwfn生成输入文件
        with open("Multiwfn.log", "w") as f:
            cmd = f"Multiwfn {gro_path} < {PDB2FP_PATH}"
            subprocess.run(cmd, shell=True, check=True, stdout=f, stderr=subprocess.STDOUT)

        # 修改生成的输入文件
        if os.path.exists(fp_path):
            with open(fp_path, "r") as aimd_file:
                aimd_content = aimd_file.read()

            # 使用正则表达式修改文件内容
            aimd_content = re.sub(r"(CUTOFF\s*)\d+\.?\d*", rf'\g<1>{config_json["aimd"]["CUTOFF"]}', aimd_content)
            aimd_content = re.sub(r"(REL_CUTOFF\s*)\d+\.?\d*", rf'\g<1>{config_json["aimd"]["REL_CUTOFF"]}', aimd_content)
            aimd_content = re.sub(r"(EPS_SCF\s*)1\.0E-0\d*", r"\1 1.0E-05", aimd_content)

            with open(fp_path, "w") as aimd_file:
                aimd_file.write(aimd_content)
        else:
            raise FileNotFoundError(f"File {fp_path} not found.")

    finally:
        os.chdir(origin_dir)


def process_trajectory(
        comb,
        traj_path,
        selected_models,
        ETA_FILE,
        NEW_ETA_FILE,
        cores
):
    original_dir = os.getcwd()
    os.makedirs(comb.fp_working_dir, exist_ok=True)
    os.chdir(comb.fp_working_dir)
    for item in os.listdir("."):
        item_path = os.path.join(".", item)
        print("cmd-restart: remove files:", item_path)
        if os.path.isfile(item_path) or os.path.islink(item_path):
            os.unlink(item_path)
        else:
            shutil.rmtree(item_path)

    # 首先将路径转换为模型实例
    selected_models_instances = {}
    for som_class, model_paths in selected_models.items():
        selected_models_instances[som_class] = []
        for model_path in model_paths:
            try:
                model = DeepPot(model_path)
                selected_models_instances[som_class].append(model)
            except Exception as e:
                print(f"加载模型失败 {model_path}: {e}")
                continue

    try:
        system = dpdata.System(traj_path, fmt="lammps/dump",
                               type_map=["Li", "P", "F", "B", "C", "N", "O", "Si", "S", "Cl", "H"])
        selected_frames = []
        for i in range(1, system.get_nframes()):
            # 获取当前帧的子系统
            frame_system = system[i]
            # 计算所有类别的偏差
            all_deviations_above_threshold = True
            max_rho = 0
            deviation_details = {}

            # 遍历comb_info中的所有som_class
            for som_class in set(comb.som_class):
                # 计算当前类别的rho值
                rho, _, _ = calculate_rho(frame_system, selected_models_instances, target_class=som_class)

                # 获取该类别对应的阈值
                threshold = DEVIATION_THRESHOLDS.get(som_class, 0.0057)  # 默认阈值

                # 记录偏差详情
                deviation_details[som_class] = (rho, threshold)
                max_rho = max(max_rho, rho)

                # 检查是否所有偏差都大于阈值
                if rho <= threshold:
                    all_deviations_above_threshold = False
                    break  # 如果有一个不满足，就跳出循环

            # 只有当所有类别的偏差都大于阈值时，才选择该帧
            if all_deviations_above_threshold:
                fp_dir = os.path.join(comb.fp_working_dir, f"frame_{i}")
                os.makedirs(fp_dir, exist_ok=True)
                frame_gro_path = os.path.join(fp_dir, f"frame_{i}.gro")
                frame_system.to("gromacs/gro", frame_gro_path)

                # 生成CP2K输入文件
                structure2fp(comb.cfg, fp_dir, frame_gro_path)
                selected_frames.append((i, fp_dir, max_rho, deviation_details))
                tprint(f"选择帧 {i} 进行CP2K计算 (所有类别偏差均大于阈值)")
                for som_class, (rho, threshold) in deviation_details.items():
                    tprint(f"类别 {som_class}: rho={rho:.6f} > {threshold:.6f}")

        tprint(f"从轨迹中筛选出 {len(selected_frames)} 个高偏差结构用于CP2K计算\n")

        # 处理低偏差情况：如果没有选择到任何高偏差结构
        if len(selected_frames) == 0:
            tprint("未发现高偏差结构，所有帧均为低偏差数据,将对应溶剂分子的eta值设为0")
            # 更新ETA_FILE中对应溶剂分子的eta值
            try:
                # 读取现有的eta文件
                if os.path.exists(ETA_FILE):
                    eta_df = pd.read_excel(ETA_FILE)
                else:
                    # 如果文件不存在，创建一个新的DataFrame
                    eta_df = pd.DataFrame(columns=['Folder', 'eta'])

                molecule_indices = list(comb.solvent_map.keys())
                tprint(f"需要设置eta=0的分子编号: {molecule_indices}")

                # 更新eta值
                for idx in molecule_indices:
                    # 如果该分子编号已存在，更新eta为0；否则添加新行
                    if int(idx) in eta_df['Folder'].values:
                        eta_df.loc[eta_df['Folder'] == int(idx), 'eta'] = 0
                        tprint(f"已将分子 {idx} 的eta值设为0")
                    else:
                        new_row = pd.DataFrame({'Folder': [int(idx)], 'eta': [0]})
                        eta_df = pd.concat([eta_df, new_row], ignore_index=True)
                        tprint(f"已添加新分子 {idx} 并设置eta=0")

                # 保存更新后的eta文件
                eta_df.to_excel(NEW_ETA_FILE, index=False)
                tprint(f"已更新ETA_FILE: {molecule_indices} 的eta值设为0")

            except Exception as e:
                tprint(f"更新ETA_FILE失败: {str(e)}")

        else:
            success_count = 0
            failed_frames = []
            # CP2K计算 - 只在有高偏差结构时执行
            for frame_idx, fp_dir, max_rho, deviation_details in selected_frames:
                try:
                    tprint(f"开始计算帧 {frame_idx} (最大rho={max_rho:.6f})")
                    run_cp2k_calculation(fp_dir, cores)
                    success_count += 1
                    tprint(f"帧 {frame_idx} 计算成功")
                except Exception as e:
                    tprint(f"计算帧 {frame_idx} 失败: {str(e)}")
                    failed_frames.append((frame_idx, str(e)))
                    break

            if success_count == len(selected_frames):
                modify_json(
                    comb.config_json_path,
                    modifications=[
                        (["fp", "finished"], True),
                        (["fp", "number"], len(selected_frames))
                    ]
                )
            else:
                tprint(f"只有 {success_count}/{len(selected_frames)} 帧计算成功")
    finally:
        os.chdir(original_dir)


def normalize_eta_values(ETA_FILE):
    """标准化eta值，使非零eta值的和为1，零值保持不变"""
    try:
        if not os.path.exists(ETA_FILE):
            tprint(f"ETA文件不存在: {ETA_FILE}")
            return

        eta_df = pd.read_excel(ETA_FILE)

        # 分离零值和非零值
        zero_mask = eta_df['eta'] == 0
        non_zero_eta = eta_df[~zero_mask]['eta']

        if len(non_zero_eta) == 0:
            tprint("所有eta值都为0，无法标准化")
            return

        # 计算非零eta值的总和
        total_non_zero = non_zero_eta.sum()

        if total_non_zero == 0:
            tprint("非零eta值的总和为0，无法标准化")
            return

        # 标准化非零eta值，使其和为1
        eta_df.loc[~zero_mask, 'eta'] = non_zero_eta / total_non_zero

        # 验证标准化结果
        total_after_normalization = eta_df['eta'].sum()
        zero_count = zero_mask.sum()
        non_zero_count = len(non_zero_eta)

        tprint(f"eta值标准化完成:")
        tprint(f"  - 零值数量: {zero_count}")
        tprint(f"  - 非零值数量: {non_zero_count}")
        tprint(f"  - 标准化后总和: {total_after_normalization:.6f}")

        # 保存标准化后的eta文件
        eta_df.to_excel(ETA_FILE, index=False)
        tprint(f"已保存标准化后的ETA文件")

    except Exception as e:
        tprint(f"标准化eta值失败: {str(e)}")


def acquire_all_fp_finished(iter_number: int) -> List[Combination]:
    """fp-finished为true的combs"""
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
                if comb.fp_finished and comb.dpmd_finished:
                    combinations.append(comb)
            except Exception as e:
                tprint(f"读取配置文件 {config_path} 出错: {e}")
                continue

    tprint(f"共找到 {len(combinations)} 个完成FP的组合")
    return combinations


def main(iter_number, cores):
    # 手动定义参数
    tprint("初始化新运行")
    np.random.seed(42)
    df = pd.read_excel(EXCEL_PATH)
    ETA_FILE = os.path.join(PROJECT_PATH, f"eta_{iter_number-1}.xlsx")
    NEW_ETA_FILE = os.path.join(PROJECT_PATH, f"eta_{iter_number}.xlsx")
    smiles_list = df["SMILES"].tolist()

    tprint(f"\n=== 初始化 MoleculeSOM ===")
    som_path = os.path.join(PROJECT_PATH, "SOM.pkl")
    msom = MoleculeSOM(som_path=som_path)
    som_counts = msom.fit(df)
    # 读取溶剂数据库
    df['Molecular_Weight'] = df['SMILES'].apply(lambda x: Descriptors.MolWt(Chem.MolFromSmiles(x)))

    base_model_dir = os.path.join(PROJECT_PATH, "BaseModels")
    base_models = initialize_models(som_counts, str(base_model_dir))
    integration = Integration(base_models, msom)

    # 查找所有需要dpmd的combs
    combinations_dpmd = acquire_dpmd_not_finished(iter_number)
    original_dir = os.getcwd()

    if combinations_dpmd:
        try:
            for comb in tqdm(combinations_dpmd, desc="处理GRO文件", unit="file"):
                try:
                    tprint(f"\n处理文件: {comb.name}")

                    selected_models = {}
                    for model in base_models:
                        model_categories = set(model.som_class)
                        for som_class in set(comb.som_class):
                            if som_class in model_categories and os.path.exists(model.model_dir):
                                if som_class not in selected_models:
                                    selected_models[som_class] = set()
                                model_files = [f for f in os.listdir(model.model_dir) if f.endswith('.pth')]
                                for model_file in model_files:
                                    model_path = os.path.join(model.model_dir, model_file)
                                    selected_models[som_class].add(model_path)

                    tprint(f"selected model paths:{selected_models}")

                    # 检查是否有可用模型
                    if not selected_models or not any(selected_models.values()):
                        tprint(f"警告: 组合 {comb.name} 没有可用的模型，跳过")
                        continue

                    # 创建dpmd文件夹
                    dpmd_dir = comb.dpmd_working_dir
                    os.makedirs(dpmd_dir, exist_ok=True)

                    model_path_for_simulation = list(selected_models[comb.som_class[0]])[0]

                    # 运行MD模拟并检查结果
                    traj_path = run_simulation_lmp(comb, model_path_for_simulation)
                    if not traj_path:
                        tprint(f"LAMMPS模拟失败，跳过组合 {comb.name}")
                        continue

                    # 创建fp文件夹
                    fp_dir = comb.fp_working_dir
                    os.makedirs(fp_dir, exist_ok=True)

                    tprint(f"组合som类别为:{set(comb.som_class)}, 选择模型:{selected_models}")

                    # 处理轨迹
                    process_trajectory(
                        comb,
                        traj_path,
                        selected_models,
                        ETA_FILE,
                        NEW_ETA_FILE,
                        cores
                    )

                except Exception as e:
                    tprint(f"处理组合 {comb.name} 时发生错误: {str(e)}")
                    continue  # 继续处理下一个组合

        finally:
            os.chdir(original_dir)

    # 在所有gro文件处理完成后，标准化eta值
    tprint("所有GRO文件处理完成，开始标准化eta值...")
    normalize_eta_values(NEW_ETA_FILE)

    # 所有数据计算完成后更新模型
    tprint("处理 FP 数据...")
    combinations = acquire_all_fp_finished(iter_number)
    aimd_folders = convert_data_fp(combinations, iter_number, cores)
    if aimd_folders:
        integration.update_train(smiles_list, iter_number, numb_steps=1000000, save_freq=200000, level='fp')
        tprint(f"已更新训练集")
    else:
        tprint("无新 ab initio 数据，跳过更新")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--iter_number', type=int, default=1, help="迭代轮次")
    parser.add_argument('--cores', type=int, default=190, help="迭代轮次")
    args = parser.parse_args()
    main(args.iter_number, args.cores)
    print(f"====================================第{args.iter_number}次迭代完成====================================")
