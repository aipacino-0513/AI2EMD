import os
import numpy as np
from multiprocessing import Pool, cpu_count
from dpdata import LabeledSystem, MultiSystems
from pathlib import Path
from functools import partial
import re

PROJECT_PATH = str(Path(__file__).parent.parent)


def convert_data(combinations, iter_number, cores):
    train_dir = os.path.join(PROJECT_PATH, f"deepmd_data/train/iter_{iter_number}_aimd")
    valid_dir = os.path.join(PROJECT_PATH, f"deepmd_data/valid/iter_{iter_number}_aimd")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(valid_dir, exist_ok=True)

    with Pool(processes=cores) as pool:
        # 使用 partial 固定参数
        process_func = partial(process_aimd_file, iter_number=iter_number)
        pool.map(process_func, combinations)

    return True


def process_aimd_file(comb, iter_number):
    """
    处理单个 AIMD 输出文件并转换为 DeepMD 数据。
    """
    train_dir = os.path.join(PROJECT_PATH, f"deepmd_data/train/iter_{iter_number}_aimd", comb.name)
    valid_dir = os.path.join(PROJECT_PATH, f"deepmd_data/valid/iter_{iter_number}_aimd", comb.name)

    # 检查是否已经处理过
    if os.path.exists(train_dir) and os.path.exists(valid_dir):
        print(f"Skipping, {comb.name} already exists in both train and valid sets")
        return

    # 读取单个 AIMD 输出文件，禁止输出转换信息
    try:
        ls = LabeledSystem(comb.aimd_working_dir, cp2k_output_name='aimd.out', fmt='cp2k/aimd_output',
                           type_map=["Li", "P", "F", "B", "C", "N", "O", "Si", "S", "Cl", "H"])
        if ls:
            # 每间隔 5 帧取一帧
            train_indices = np.arange(0, len(ls), 10)
            train_system = ls.sub_system(train_indices)
            valid_indices = np.arange(5, len(ls), 10)
            valid_system = ls.sub_system(valid_indices)

            # 创建输出子文件夹
            os.makedirs(train_dir, exist_ok=True)
            os.makedirs(valid_dir, exist_ok=True)

            # 保存到 deepmd-npy 格式
            train_system.to_deepmd_npy(train_dir, fmt='deepmd-npy')
            valid_system.to_deepmd_npy(valid_dir, fmt='deepmd-npy')

    except Exception as e:
        print(f"Error processing {comb.name}: {str(e)}")


def process_fp_file(comb, iter_number):
    """
    处理单个 AIMD 输出文件并转换为 DeepMD 数据。
    :param aimd_out: AIMD 输出文件路径
    :param init: 是否为初始数据处理
    """

    train_dir = os.path.join(PROJECT_PATH, f"deepmd_data/train/iter_{iter_number}_fp", comb.name)
    # 检查是否已经处理过
    if os.path.exists(train_dir):
        return

    try:
        # 将绝对路径转换为相对于PROJECT_PATH的相对路径
        if comb.fp_working_dir.startswith(PROJECT_PATH):
            relative_fp_path = os.path.relpath(comb.fp_working_dir, PROJECT_PATH)
        else:
            relative_fp_path = comb.fp_working_dir

        # 使用相对路径读取数据
        ls = MultiSystems.from_dir(relative_fp_path, "fp.out", fmt='cp2k/output',
                                   type_map=["Li", "P", "F", "B", "C", "N", "O", "Si", "S", "Cl", "H"])
        if ls:
            # 创建输出子文件夹
            os.makedirs(train_dir, exist_ok=True)
            # 保存到 deepmd-npy 格式
            ls.to_deepmd_npy(train_dir, fmt='deepmd-npy')
        else:
            print(f"警告: {comb.name} 读取数据为空")

    except Exception as e:
        print(f"Error processing {comb.name}: {str(e)}")


def convert_data_fp(combinations, iter_number, cores):
    train_dir = os.path.join(PROJECT_PATH, f"deepmd_data/train/iter_{iter_number}_fp")
    os.makedirs(train_dir, exist_ok=True)
    with Pool(processes=cores) as pool:
        # 使用 partial 固定参数
        process_func = partial(process_fp_file, iter_number=iter_number)
        pool.map(process_func, combinations)
    return True


def get_new_comb(smiles_list, iter_number, level='aimd'):
    if level == 'fp':
        deepmd_dir = Path(os.path.join(PROJECT_PATH, f"deepmd_data/train/iter_{iter_number}_fp"))
    else:
        deepmd_dir = Path(os.path.join(PROJECT_PATH, f"deepmd_data/train/iter_{iter_number}_aimd"))

    if not deepmd_dir.exists():
        raise FileNotFoundError(f"Directory not found at {deepmd_dir}")

    # 获取所有文件夹名 (如 "645_1132_71" 这种格式)
    comb_folders = [d.name for d in deepmd_dir.iterdir() if d.is_dir()]
    if not comb_folders:
        print(f"No combination folders found in {deepmd_dir}")
        return {}

    # 3. 创建结果字典
    result_dict = {}

    for folder in comb_folders:
        try:
            # 使用正则表达式提取所有数字部分
            indices = list(map(int, re.findall(r'\d+', folder)))

            # 检查是否提取到数字
            if not indices:
                raise ValueError(f"No valid indices found in folder name: {folder}")

            # 检查索引是否有效
            for idx in indices:
                if idx < 0 or idx >= len(smiles_list):
                    raise ValueError(f"Index {idx} out of range (max {len(smiles_list) - 1})")

            # 获取对应的SMILES并添加到字典
            result_dict[folder] = [smiles_list[idx] for idx in indices]

        except Exception as e:
            print(f"Error processing folder {folder}: {str(e)}")
            continue

    return result_dict

