# -*- coding: utf-8 -*-
# @Time       :2025/05/22 12:47
# @AUTHOR     :XU TAO
# @File       :active_selection
# @Software   :PyCharm
# @INSTITUTION:Chongqing University

from rdkit.Chem import Descriptors
import numpy as np
import os
import random
from collections import defaultdict
import pandas as pd
from .solvent_processor import SolventProcessor
from .myjson import load_json, modify_json
import math
import subprocess
from rdkit import Chem
from rdkit.Chem import Descriptors as Des
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import json
from pathlib import Path
import shutil
import time

PROJECT_PATH = str(Path(__file__).parent.parent)


@dataclass
class Component:
    """成分基类"""
    name: str
    mass: float  # 分子质量 (g/mol)
    atom_count: int = None  # 原子数（可选）
    smiles: str = None  # SMILES（可选，用于其他计算）


@dataclass
class Salt:
    """盐类"""
    cation: Component
    anions: List[Component]  # 阴离子列表
    count: int = 1


@dataclass
class Solvent:
    """溶剂类"""
    components: List[Component]  # 包含所有溶剂组分

    @property
    def total_ratio(self) -> int:
        """计算总比例"""
        return sum(comp.count for comp in self.components)


@dataclass
class ElectrolyteSystem:
    """电解质系统"""
    salt: Salt
    solvent: Solvent
    concentration: float  # 浓度 (mol/L)

    def get_all_components(self) -> List[Component]:
        """获取所有成分"""
        components = [self.salt.cation]
        components.extend(self.salt.anions)
        components.extend(self.solvent.components)
        return components


# 定义可用的阴离子库（基于质量和其他性质）
ANION_LIBRARY = {
    'BF': Component(name='BF4-', mass=83, atom_count=5),
    'BOB': Component(name='BOB-', mass=187, atom_count=13),
    'PF': Component(name='PF6-', mass=145, atom_count=7),
    'Tf': Component(name='Tf-', mass=149, atom_count=7),
    'FSI': Component(name='FSI-', mass=180, atom_count=9),
    'TFSI': Component(name='TFSI-', mass=280, atom_count=15)
}


def calculate_mol_weight(smiles: str) -> float:
    """计算分子的分子量"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无效的SMILES: {smiles}")
    return Des.MolWt(mol)


def calculate_atom_count(smiles: str) -> int:
    """计算分子的原子数"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"无效的SMILES: {smiles}")
    return mol.GetNumAtoms()


def num_cal(system: ElectrolyteSystem, density: float = None) -> Tuple[Dict[str, int], int, float, Optional[float]]:
    """计算各成分分子数和系统参数"""
    ing_num = {}
    total_atoms = 0
    total_mass = 0.0  # in g/mol

    # 处理盐 - 阳离子
    salt_num = system.salt.count
    cation = system.salt.cation
    ing_num[cation.name] = salt_num
    total_atoms += salt_num * (cation.atom_count if cation.atom_count else 1)  # 默认原子数
    total_mass += salt_num * cation.mass

    # 处理盐 - 阴离子（每个阴离子1个）
    for anion in system.salt.anions:
        anion_num = 1  # 每个盐分子对应一个阴离子
        ing_num[anion.name] = anion_num
        total_atoms += anion_num * (anion.atom_count if anion.atom_count else 10)  # 默认原子数
        total_mass += anion_num * anion.mass

    # 处理溶剂 - 假设所有溶剂等比例混合
    # 计算溶剂分子数
    avg_solvent_mw = sum(comp.mass for comp in system.solvent.components) / len(system.solvent.components)
    solvent_num = salt_num * 1000 / system.concentration / avg_solvent_mw

    # 等比例分配溶剂分子数
    solvent_num_per_component = math.ceil(solvent_num / len(system.solvent.components))

    for comp in system.solvent.components:
        ing_num[comp.name] = solvent_num_per_component
        total_atoms += solvent_num_per_component * (comp.atom_count if comp.atom_count else 10)  # 默认原子数
        total_mass += solvent_num_per_component * comp.mass

    # 密度推算立方盒边长（Å）
    box_length = None
    if density:
        NA = 6.022e23  # 阿伏伽德罗常数
        mass_grams = total_mass / NA  # 体系质量，单位 g
        volume_cm3 = mass_grams / density
        length_cm = volume_cm3 ** (1 / 3)
        box_length = round(length_cm * 1e8)  # cm → Å

    return ing_num, total_atoms, total_mass, box_length


def packmol(system: ElectrolyteSystem, ing_num: Dict[str, int], box_size: float) -> Tuple[str, float]:
    """生成packmol输入文件"""
    box_size = round(box_size + 0.1, 1)
    text = f"""tolerance 2.0
output mix.pdb
pbc {box_size} {box_size} {box_size}
"""

    # 处理盐 - 阳离子和阴离子分开处理
    cation = system.salt.cation
    cation_num = ing_num[cation.name]

    # 阳离子
    cation_file = f"../../base/{cation.name}.pdb"
    text += f"""structure {cation_file}
    number {cation_num}
    inside box 0. 0. 0. {box_size} {box_size} {box_size}
end structure
"""

    # 阴离子
    for anion in system.salt.anions:
        anion_num = ing_num[anion.name]
        anion_file = f"../../base/{anion.name}.pdb"
        text += f"""structure {anion_file}
    number {anion_num}
    inside box 0. 0. 0. {box_size} {box_size} {box_size}
end structure
"""

    # 处理溶剂
    for comp in system.solvent.components:
        solvent_file = f"../../base/{comp.name}.pdb"
        num = ing_num[comp.name]
        text += f"""structure {solvent_file}
    number {num}
    inside box 0. 0. 0. {box_size} {box_size} {box_size}
end structure
"""

    with open("packmol.in", "w") as f:
        f.write(text)

    # Packmol 执行逻辑
    current_box_size = box_size
    start_time = time.time()   # ⬅️ 记录总开始时间
    while True:
        # ---- 检查总耗时是否超过 120 秒 ----
        if time.time() - start_time > 120:
            print("Packmol 总运行时间超过 2 分钟，停止扩大盒子。")
            break

        try:
            with open("packmol.out", "w") as outfile:
                subprocess.run(
                    "packmol < packmol.in",
                    shell=True,
                    timeout=30,                   # 单次运行最多 10 秒
                    stdout=outfile,
                    stderr=subprocess.STDOUT,
                )
            break  # packmol 运行成功，退出循环

        except subprocess.TimeoutExpired:
            print(f"Packmol timeout, enlarging box size to {current_box_size + 2}...")

            # 更新盒子尺寸
            current_box_size += 2
            text = text.replace(
                f"{current_box_size - 2} {current_box_size - 2} {current_box_size - 2}",
                f"{current_box_size} {current_box_size} {current_box_size}"
            )

            # 更新 packmol.in
            with open("packmol.in", "w") as f:
                f.write(text)

    return "packmol.in", current_box_size


def modify_top(working_dir, ing_num: Dict[str, int], system: ElectrolyteSystem):
    """修改拓扑文件"""
    top_path = f'{working_dir}/base/main.top'
    with open(top_path, 'r') as f:
        lines = f.readlines()

    idx = next(i for i, l in enumerate(lines) if l.strip().lower() == '[ molecules ]')
    new_lines = lines[:idx + 1]

    # 添加阳离子
    cation_num = ing_num[system.salt.cation.name]
    new_lines.append(f"{system.salt.cation.name}     {cation_num}\n")

    # 添加阴离子
    for anion in system.salt.anions:
        anion_num = ing_num[anion.name]
        new_lines.append(f"{anion.name}     {anion_num}\n")

    # 添加溶剂
    for comp in system.solvent.components:
        solv_num = ing_num[comp.name]
        new_lines.append(f"{comp.name}     {solv_num}\n")

    with open(top_path, 'w') as f:
        f.writelines(new_lines)


def modify_mdp(gro_file, mdp_file, temperature=None):
    with open(gro_file, 'r') as f:
        box = list(map(float, f.readlines()[-1].strip().split()[:3]))
    cutoff = math.floor(min(box) / 2 * 10 - 1) / 10 + 0.05
    update_cutoff = cutoff <= 1

    with open(mdp_file, 'r') as f:
        lines = f.readlines()

    modified = []
    for line in lines:
        if update_cutoff:
            if line.strip().startswith("rcoulomb"):
                line = f"rcoulomb          = {cutoff}\n"
            if line.strip().startswith("rvdw"):
                line = f"rvdw              = {cutoff}\n"

        # if temperature is not None:
        #     if line.strip().startswith("ref-t"):
        #         line = f"ref-t            = {temperature}\n"
        #     if line.strip().startswith("gen-temp"):
        #         line = f"gen-temp         = {temperature}\n"
        #     if line.strip().startswith("annealing-temp"):
        #         tokens = line.strip().split()
        #         temps = tokens[2:]
        #         temps[-1] = str(temperature)
        #         line = f"annealing-temp   = {' '.join(temps)}\n"
        modified.append(line)

    with open(mdp_file, 'w') as f:
        f.writelines(modified)


def run_gmx(t):
    """运行GROMACS模拟流程"""
    try:
        required_files = ["mix.gro", "../../base/main.top"]
        for file_path in required_files:
            if not os.path.exists(file_path):
                print(f"错误: 必要文件不存在: {file_path}")
                return 1

        commands = [
            ("em.mdp", "mix.gro", "EM.tpr"),
            ("EM.tpr", "EM"),
            ("nvt.mdp", "EM.gro", "NVT.tpr"),
            ("NVT.tpr", "NVT"),
            ("npt.mdp", "NVT.gro", "NPT.tpr"),
            ("NPT.tpr", "NPT")
        ]

        for i, (mdp_or_tpr, input_file, *rest) in enumerate(commands):
            step_name = f"Step {i + 1} ({mdp_or_tpr})"

            # 检查输入文件是否存在
            if not os.path.exists(mdp_or_tpr):
                print(f"错误: {step_name} 输入文件不存在: {input_file}")
                return i + 1

            if "mdp" in mdp_or_tpr:
                tpr = rest[0]

                # 检查mdp文件是否存在
                if not os.path.exists(mdp_or_tpr):
                    print(f"错误: MDP文件不存在: {mdp_or_tpr}")
                    return i + 1

                modify_mdp(input_file, mdp_or_tpr, t)
                cmd = f"gmx grompp -f {mdp_or_tpr} -c {input_file} -p ../../base/main.top -o {tpr} -maxwarn 10"
                log = f"grompp_{i + 1}.log"
            else:
                deffnm = input_file
                cmd = f"gmx mdrun -s {mdp_or_tpr} -deffnm {deffnm} -ntmpi 1 -ntomp 1 -pin on"
                log = f"mdrun_{i + 1}.log"

                trjconv_cmd = f"echo 0 | gmx trjconv -f {deffnm}.trr -s {mdp_or_tpr} -o {deffnm}.pdb"
                trj_log = f"trjconv_{i + 1}.log"

            try:
                with open(log, "w") as f:
                    result = subprocess.run(
                        cmd,
                        shell=True,
                        check=True,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        timeout=6*3600,
                        text=True
                    )
                # 如果是mdrun步骤，执行轨迹转换
                if "mdp" not in mdp_or_tpr:
                    try:
                        with open(trj_log, "w") as f:
                            subprocess.run(
                                trjconv_cmd,
                                shell=True,
                                check=True,
                                stdout=f,
                                stderr=subprocess.STDOUT,
                                text=True
                            )
                    except subprocess.CalledProcessError as e:
                        print(f"警告: 轨迹转换失败，但继续执行: {e}")
                        # 轨迹转换失败不终止整个流程

            except subprocess.CalledProcessError as e:
                print(f"{step_name} 执行失败，返回码: {e.returncode}")
                print(f"详情请查看日志: {log}")
                return i + 1

            except subprocess.TimeoutExpired:
                print(f"{step_name} 执行超时")
                return i + 1

            except Exception as e:
                print(f"{step_name} 发生未知错误: {e}")
                return i + 1

        return None

    except Exception as e:
        print(f"GROMACS流程发生严重错误: {e}")
        return 1


def check_npt_results(config_json_path):
    """检查所有NPT.gro文件的最后一行"""
    print("\n检查NPT.gro文件结果:")
    npt_file = f"NPT.gro"
    if os.path.isfile(npt_file):
        with open(npt_file, "r") as f:
            lines = f.readlines()
            last_line = lines[-1].strip() if lines else "空文件"
        print(f"文件: {npt_file}, 最后一行: {last_line}\n")
        # 9️⃣ 更新json标记完成
        try:
            modify_json(
                config_json_path,
                modifications=[
                    (["cmd", "finished"], True)
                ]
            )
        except Exception as e:
            print(f"JSON更新失败: {e}")


def run_multiwfn(input_file):
    commands = ["100\n", "2\n", "34\n", "mix.gro\n", "0\n", "q\n"]
    cmd = f"Multiwfn {input_file}"
    with open("Multiwfn.log", "w") as f:
        proc = subprocess.Popen(cmd, shell=True, stdin=subprocess.PIPE, stdout=f,
                                stderr=subprocess.STDOUT, text=True)
        proc.communicate(''.join(commands))


def create_electrolyte_system(concentration: float, salt_count: int, anion_names: List[str],
                              solvent_names: List[str], solvent_smiles_list: List[str],
                              cation_name: str = 'Li+', cation_mass: float = 7,
                              cation_atom_count: int = 1) -> ElectrolyteSystem:
    # 创建阴离子组件
    selected_anions = []
    for anion_name in anion_names:
        if anion_name in ANION_LIBRARY:
            selected_anions.append(ANION_LIBRARY[anion_name])
        else:
            print(f"警告: 未知阴离子 {anion_name}，跳过")

    # 创建阳离子
    cation = Component(
        name=cation_name,
        mass=cation_mass,
        atom_count=cation_atom_count
    )

    # 创建盐对象
    salt = Salt(
        cation=cation,
        anions=selected_anions,
        count=salt_count
    )

    # 创建溶剂（默认等比例），自动计算分子质量
    solvent_components = []
    for name, smiles in zip(solvent_names, solvent_smiles_list):
        mass = calculate_mol_weight(smiles)
        atom_count = calculate_atom_count(smiles)

        solvent_component = Component(
            name=name,
            mass=mass,
            atom_count=atom_count,
            smiles=smiles
        )
        solvent_components.append(solvent_component)

    solvent = Solvent(components=solvent_components)

    return ElectrolyteSystem(
        salt=salt,
        solvent=solvent,
        concentration=concentration
    )


class Combination:
    def __init__(self, config_json_path):
        self.cfg = load_json(config_json_path)
        global_conf = self.cfg["global"]
        self.config_json_path = config_json_path
        self.iter_number = global_conf["ITER"]
        self.comb_id = global_conf["ID"]
        self.name = global_conf["NAME"]
        self.global_working_dir = global_conf["WORKING_DIR"]
        self.solvent_map = global_conf["SOLVENT_MAP"]
        # self.name_list = list(self.solvent_map.keys())
        # self.smiles_list = list(self.solvent_map.values())
        raw_som_class = global_conf.get("SOM_CLASS", [])
        self.som_class = [tuple(item) if isinstance(item, (list, tuple)) else item for item in raw_som_class]
        # self.temperature = global_conf["T_VALUES"]
        # self.concentration = global_conf["I_VALUES"]
        # self.salt_number = global_conf["SALT_VALUES"]
        # self.anion_names = global_conf["ANION_NAMES"]

        cmd_conf = self.cfg["cmd"]
        self.cmd_finished = cmd_conf["finished"]
        self.cmd_working_dir = cmd_conf["working_dir"]

        aimd_conf = self.cfg["aimd"]
        self.aimd_selected = aimd_conf["selected"]
        self.aimd_finished = aimd_conf["finished"]
        self.aimd_working_dir = aimd_conf["working_dir"]

        dpmd_conf = self.cfg["dpmd"]
        self.dpmd_finished = dpmd_conf["finished"]
        self.dpmd_working_dir = dpmd_conf["working_dir"]

        fp_conf = self.cfg["fp"]
        self.fp_finished = fp_conf["finished"]
        self.fp_working_dir = fp_conf["working_dir"]

    def create_electrolyte_system(self):
        """创建电解质系统"""
        return create_electrolyte_system(
            concentration=self.cfg["global"]["I_VALUES"],
            salt_count=self.cfg["global"]["SALT_VALUES"],
            anion_names=self.cfg["global"]["ANION_NAMES"],
            solvent_names=list(self.solvent_map.keys()),
            solvent_smiles_list=list(self.solvent_map.values())
        )

    def create_solvation_env(self):
        """
        Generate and run a GROMACS system using parameters from a JSON configuration file.
        """
        original_path = os.getcwd()

        try:
            # 1️⃣ 处理溶剂必须文件
            try:
                solvent_processor = SolventProcessor(self.cfg)
                solvent_processor.process_solvents()
                solvent_processor.create_main_top()

            except Exception as e:
                print(f"溶剂预处理失败 {self.name}: {e}")
                return False
            finally:
                os.chdir(original_path)

            # 2️⃣ 构建体系
            try:
                system = self.create_electrolyte_system()
            except Exception as e:
                print(f"电解质系统构建失败 {self.name}: {e}")
                return False

            # 3️⃣ 计算成分数、原子数、质量、盒长
            try:
                ing_num, total_atoms, total_mass, box_size = num_cal(system, density=1.0)
                if not ing_num or total_atoms == 0:
                    print(f"成分计算异常 {self.name}")
                    return False
            except Exception as e:
                print(f"成分计算失败 {self.name}: {e}")
                return False

            # 4️⃣ 执行 Packmol
            try:
                packmol_in, box_size = packmol(system, ing_num, box_size)
                if not packmol_in:
                    print(f"Packmol执行失败 {self.name}")
                    return False
            except Exception as e:
                print(f"Packmol失败 {self.name}: {e}")
                return False

            # 5️⃣ Multiwfn
            try:
                run_multiwfn("mix.pdb")
            except Exception as e:
                print(f"Multiwfn执行失败 {self.name}: {e}")
                return False

            # 复制mdp文件 - 关键文件必须成功
            essential_files = ["em.mdp", "nvt.mdp", "npt.mdp"]
            missing_files = []
            for filename in essential_files:
                try:
                    source_path = os.path.join(PROJECT_PATH, "utils", filename)
                    if os.path.exists(source_path):
                        shutil.copy2(source_path, ".")
                    else:
                        missing_files.append(filename)
                except Exception as e:
                    print(f"复制 {filename} 时出错: {e}")
                    missing_files.append(filename)

            if missing_files:
                print(f"缺少关键文件 {missing_files}，无法继续: {self.name}")
                return False

            # 6️⃣ 修改拓扑文件
            try:
                modify_top(self.global_working_dir, ing_num, system)
            except Exception as e:
                print(f"拓扑修改失败 {self.name}: {e}")
                return False

            # 7️⃣ 运行 GROMACS 模拟
            try:
                run_gmx(self.cfg["global"]["T_VALUES"])
            except Exception as e:
                print(f"GROMACS运行失败 {self.name}: {e}")
                return False

            # 8️⃣ 检查结果
            try:
                npt_file = f"NPT.gro"
                if os.path.isfile(npt_file):
                    # with open(npt_file, "r") as f:
                    #     lines = f.readlines()
                    #     last_line = lines[-1].strip() if lines else "空文件"
                    # print(f"文件: {npt_file}, 最后一行: {last_line}\n")
                    # 9️⃣ 更新json标记完成
                    try:
                        modify_json(
                            self.config_json_path,
                            modifications=[
                                (["cmd", "finished"], True)
                            ]
                        )
                        return True
                    except Exception as e:
                        print(f"JSON更新失败: {e}")
            except Exception as e:
                print(f"结果检查失败 {self.name}: {e}")
                return False
        except Exception as e:
            print(f"组合 {self.name} 处理过程中发生未知错误: {e}")
            return False
        finally:
            os.chdir(original_path)


class CombinationGenerator:
    def __init__(self, excel_file: str, msom, iter_number=1, random_seed=42, eta_file: str = None):
        """
        初始化溶剂组合生成器
        """
        # 读取Excel文件
        self.iter_number = iter_number
        self.call_count = 0
        self.som_model = msom
        self.random_seed = random_seed
        np.random.seed(self.random_seed)

        # 读取Excel文件并计算分子量
        df = pd.read_excel(excel_file)
        df['Molecular_Weight'] = df['SMILES'].apply(lambda x: Descriptors.MolWt(Chem.MolFromSmiles(x)))
        df_filtered = df[df['Molecular_Weight'] <= 300]

        # 读取eta文件
        if eta_file and os.path.exists(eta_file):
            eta_df = pd.read_excel(eta_file)
            df_filtered = df_filtered.reset_index(drop=True)
            eta_df = eta_df.reset_index(drop=True)
            min_rows = min(len(df_filtered), len(eta_df))
            df_filtered = df_filtered.iloc[:min_rows].copy()
            eta_series = eta_df['eta'].iloc[:min_rows].reset_index(drop=True)
            df_filtered['eta'] = eta_series
            if df_filtered['eta'].isnull().any():
                default_eta = df_filtered['eta'].mean() if not df_filtered['eta'].isnull().all() else 1.0
                df_filtered['eta'] = df_filtered['eta'].fillna(default_eta)
        else:
            df_filtered['eta'] = 1.0

        self.df_filtered = df_filtered
        self.smiles_db = {idx: smi for idx, smi in enumerate(df_filtered['SMILES'])}
        self.molecular_weights = {idx: mw for idx, mw in enumerate(df_filtered['Molecular_Weight'])}
        self.eta_db = {idx: eta for idx, eta in enumerate(df_filtered['eta'])}

        self.available_indices = list(self.smiles_db.keys())
        self.available_eta = [self.eta_db[idx] for idx in self.available_indices]

        self.generated_combinations = set()
        self.generated_indices = set()

    def _generate_combination_name(self, indices: List[int]) -> str:
        """生成组合名称"""
        return "_".join(map(str, sorted(indices)))

    def _generate_single_combination(self, num_components: int, random_seed: int, json_name: str = "config.json"):
        """生成单个组合"""
        self.call_count += 1

        local_random = random.Random(random_seed + self.call_count)
        retry_count = 0
        max_retries = 1000

        for _ in range(max_retries):
            try:
                # 根据eta权重选择分子索引
                selected_indices = local_random.choices(
                    self.available_indices,
                    weights=self.available_eta,
                    k=num_components
                )

                selected_set = set(selected_indices)
                if len(selected_set) < num_components:
                    retry_count += 1
                    if retry_count >= max_retries:
                        break
                    continue

                selected_tuple = tuple(sorted(selected_set))

                if selected_tuple not in self.generated_indices:
                    self.generated_indices.add(selected_tuple)

                    comb_name = self._generate_combination_name(list(selected_set))
                    comb_id = self.call_count
                    comb_smiles = [self.smiles_db[idx] for idx in selected_set]
                    comb_som_class = self.som_model.predict_category(comb_smiles)
                    solvent_map = {}
                    for idx in selected_set:
                        solvent_map[str(idx)] = self.smiles_db[idx]
                    # 生成参数
                    t = int(random.normalvariate(298, 25))
                    t = int(max(273, min(323, t)))
                    i = random.normalvariate(1.5, 0.25)
                    i = max(1.0, min(2.0, i))
                    i = float(f"{i:.1f}")
                    s = self.iter_number

                    # 随机选择阴离子
                    available_anions = list(ANION_LIBRARY.keys())
                    selected_anion_names = random.sample(available_anions, s)
                    # selected_anions = [ANION_LIBRARY[name] for name in selected_anion_names]
                    final_name = comb_name + "_" + "_".join(selected_anion_names)
                    # 创建组合目录
                    global_working_dir = os.path.join(PROJECT_PATH, f"simulation_data/iter_{self.iter_number}", final_name)

                    # 检查全局工作目录是否已存在
                    if os.path.exists(global_working_dir):
                        print(f"组合已存在，跳过生成: {final_name}")
                        return None  # 或者返回一个特殊值表示跳过

                    os.makedirs(global_working_dir, exist_ok=True)
                    os.makedirs(global_working_dir, exist_ok=True)
                    config_path = os.path.join(global_working_dir, json_name)
                    system_name = f"{i}_{t}_{s}"
                    cmd_working_dir = os.path.join(global_working_dir, system_name, "cmd")
                    aimd_working_dir = os.path.join(global_working_dir, system_name, "aimd")
                    dpmd_working_dir = os.path.join(global_working_dir, system_name, "dpmd")
                    fp_working_dir = os.path.join(global_working_dir, system_name, "fp")
                    os.makedirs(cmd_working_dir, exist_ok=True)
                    os.makedirs(aimd_working_dir, exist_ok=True)
                    os.makedirs(dpmd_working_dir, exist_ok=True)
                    os.makedirs(fp_working_dir, exist_ok=True)

                    # 创建配置
                    config_data = {
                        "global": {
                            "ITER": self.iter_number,
                            "ID": comb_id,
                            "NAME": final_name,
                            "WORKING_DIR": f"{global_working_dir}",
                            "SALT_VALUES": s,
                            "I_VALUES": i,
                            "T_VALUES": t,
                            "ANION_NAMES": selected_anion_names,
                            "SOLVENT_MAP": solvent_map,
                            "SOM_CLASS": comb_som_class
                        },
                        "cmd": {
                            "working_dir": cmd_working_dir,
                            "nvt_steps": 10000,
                            "npt_steps": 100000,
                            "finished": False
                        },
                        "aimd": {
                            "working_dir": aimd_working_dir,
                            "selected": False,
                            "finished": False,
                            "functional": "PBE",
                            "potential": "GTH-PBE",
                            "basis_set": "DZVP-MOLOPT-SR-GTH",
                            "CUTOFF": 600,
                            "REL_CUTOFF": 70,
                            "dispersion": "dftd3",
                            "TIMECON": 100,
                            "time_step": 1,
                            "aimd_steps": 100
                        },
                        "dpmd": {
                            "working_dir": dpmd_working_dir,
                            "finished": False,
                            "time_step": 0.0005,
                            "dpmd_steps": 1000,
                            "interval": 100
                        },
                        "fp": {
                            "working_dir": fp_working_dir,
                            "number": 1,
                            "finished": False
                        }
                    }

                    # 保存配置文件
                    with open(config_path, 'w') as f:
                        json.dump(config_data, f, indent=2)

                    print(f"生成组合: {comb_name}, 温度: {t}K, 浓度: {i:.3f} mol/L, 盐: {s}")
                    return Combination(config_path)

            except Exception as e:
                print(f"生成组合时出错: {e}")
                continue

        raise ValueError(f"无法在 {max_retries} 次尝试内生成不重复的 {num_components} 元组合")

    def generate_combinations(self, max_number, min_number):
        combinations = []
        num_components = self.iter_number
        som_coordinate_counts = {(0, 0): 0, (0, 1): 0, (0, 2): 0, (1, 0): 0, (1, 1): 0, (1, 2): 0, (2, 0): 0, (2, 1): 0, (2, 2): 0}
        main_coords = [(0, 0), (0, 2), (1, 2), (2, 0), (2, 2)]
        rest_coords = [coord for coord in som_coordinate_counts.keys() if coord not in main_coords]
        print(f"开始生成 {num_components} 元溶剂组合...")

        while True:
            try:
                comb = self._generate_single_combination(num_components, self.random_seed)
                # 如果组合已存在，返回None，跳过这个组合
                if comb is None:
                    continue  # 继续生成下一个组合
                som_coordinates = comb.som_class
                for coord in set(som_coordinates):
                    som_coordinate_counts[coord] += 1
                combinations.append(comb)

                # 检查停止条件
                # 条件1: 至少有一个类别达到max_number
                reached_max = any(count >= max_number for count in som_coordinate_counts.values())

                # 条件2: main_coords所有类别都至少达到min_number
                main_coords_min_reached = all(som_coordinate_counts[coord] >= min_number for coord in main_coords)

                # 条件3: rest_coords所有类别组合数之和至少达到min_number
                rest_coords_total = sum(som_coordinate_counts[coord] for coord in rest_coords)
                rest_coords_min_reached = rest_coords_total >= min_number

                # 停止条件：达到max_number 或者 (main_coords和rest_coords都满足min_number要求)
                if reached_max or (main_coords_min_reached and rest_coords_min_reached):
                    break

            except Exception as e:
                print(f"生成组合时出现错误: {e}")
                break

        # 打印最终的统计信息
        for coord, count in som_coordinate_counts.items():
            category_type = "main" if coord in main_coords else "rest"
            print(f"坐标 {coord} ({category_type}): {count} 个组合")

        rest_total = sum(som_coordinate_counts[coord] for coord in rest_coords)
        print(f"main_coords总计: {sum(som_coordinate_counts[coord] for coord in main_coords)}")
        print(f"rest_coords总计: {rest_total}")
        print(f"总组合数: {len(combinations)}")

        return combinations

