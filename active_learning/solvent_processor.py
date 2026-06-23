# -*- coding: utf-8 -*-
# @Time       :2025/05/20 14:57
# @AUTHOR     :XU TAO
# @File       :solvent_processor
# @Software   :PyCharm
# @INSTITUTION:Chongqing University

# solvent_processor.py
import os
import subprocess
from pathlib import Path


class SolventProcessor:
    def __init__(self, config_json):
        self.cfg = config_json
        self.name_list = list(config_json["global"]["SOLVENT_MAP"].keys())
        self.smiles_list = list(config_json["global"]["SOLVENT_MAP"].values())
        self.ingredient_dir = config_json["global"]["WORKING_DIR"]
        self.base_dir = os.path.join(self.ingredient_dir, "base")
        os.makedirs(self.ingredient_dir, exist_ok=True)
        os.makedirs(self.base_dir, exist_ok=True)

    def process_solvents(self):
        """处理所有溶剂：RESP + sobtop + 拷贝base"""
        for solvent_name in self.name_list:
            solvent_smiles = self.cfg["global"]["SOLVENT_MAP"][solvent_name]
            # 检查文件是否已存在
            required_files = [
                f"{self.base_dir}/{solvent_name}.top",
                f"{self.base_dir}/{solvent_name}.itp",
                f"{self.base_dir}/{solvent_name}.gro",
                f"{self.base_dir}/{solvent_name}.pdb"
            ]

            if all(os.path.isfile(f) for f in required_files):
                continue
            self._process_single_solvent(solvent_name, solvent_smiles)

    def _process_single_solvent(self, solvent_name: str, solvent_smiles: str):
        """处理单个溶剂"""
        # 创建目录
        solvent_dir = os.path.join(self.ingredient_dir, solvent_name)
        os.makedirs(solvent_dir, exist_ok=True)
        sobtop_solvent_dir = f"/home/aipacino/environment/sobtop_1.0/solvent/{solvent_name}"
        os.makedirs(sobtop_solvent_dir, exist_ok=True)
        # 复制RESP2脚本
        resp_path = r"/home/aipacino/AI2EMD/hierarchical_active_learning_plus/utils/RESP2.sh"
        if not os.path.isfile(resp_path):
            raise FileNotFoundError(f"Missing {resp_path}")
        os.system(f"cp -a {resp_path} {solvent_dir}")
        # 检查文件是否已存在
        required_files_sobtop = [
            os.path.join(sobtop_solvent_dir, f"{solvent_name}.top"),
            os.path.join(sobtop_solvent_dir, f"{solvent_name}.itp"),
            os.path.join(sobtop_solvent_dir, f"{solvent_name}.gro"),
        ]

        missing_files = [f for f in required_files_sobtop if not os.path.isfile(f)]
        if not missing_files:
            os.system(f"obabel -:'{solvent_smiles}' -O {solvent_dir}/{solvent_name}.pdb --gen3D")
        else:
            print(f"{solvent_name} 缺少以下文件，执行 RESP2：")
            for f in missing_files:
                print(f"  - 缺失文件: {f}")
            self._run_resp2(solvent_name, solvent_smiles, solvent_dir, sobtop_solvent_dir)
            self._run_sobtop(solvent_name)

        # 复制文件到base目录
        self._copy_to_base(solvent_name, sobtop_solvent_dir)

    def _run_resp2(self, solvent_name: str, solvent_smiles: str, solvent_dir, sobtop_solvent_dir: str):
        """运行RESP2处理流程"""
        commands = [
            f"obabel -:'{solvent_smiles}' -O {solvent_dir}/{solvent_name}.pdb --gen3D",
            f"cd {solvent_dir} && ./RESP2.sh {solvent_name}.pdb 0 1",
            f"obabel {solvent_dir}/{solvent_name}.pdb -O {solvent_dir}/{solvent_name}.mol2",
            f"cp {solvent_dir}/{solvent_name}.mol2 {solvent_dir}/gas.chg {sobtop_solvent_dir}"
        ]

        for cmd in commands:
            if subprocess.call(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
                raise RuntimeError(f"Command failed: {cmd}")

    # 修改_run_sobtop方法中的命令执行部分
    def _run_sobtop(self, solvent_name: str):
        """运行sobtop生成拓扑文件"""
        input_commands = [
            f"solvent/{solvent_name}/{solvent_name}.mol2",
            "7", "10",
            f"solvent/{solvent_name}/gas.chg",
            "0", "2",
            f"solvent/{solvent_name}/{solvent_name}.gro",
            "1", "2", "4",
            f"solvent/{solvent_name}/{solvent_name}.top",
            f"solvent/{solvent_name}/{solvent_name}.itp",
            "0", ""
        ]

        sobtop_input_file = f"/home/aipacino/environment/sobtop_1.0/sobtop_input.tmp"
        with open(sobtop_input_file, 'w') as f:
            f.write("\n".join(input_commands))

        cmd = f"cd /home/aipacino/environment/sobtop_1.0 && ./sobtop < sobtop_input.tmp"
        if subprocess.call(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) != 0:
            raise RuntimeError("sobtop execution failed")

        os.remove(sobtop_input_file)

    def _copy_to_base(self, solvent_name: str, sobtop_solvent_dir):
        """复制生成的文件到base目录"""
        files_to_copy = [
            os.path.join(sobtop_solvent_dir, f"{solvent_name}.top"),
            os.path.join(sobtop_solvent_dir, f"{solvent_name}.itp"),
            os.path.join(sobtop_solvent_dir, f"{solvent_name}.gro"),
            os.path.join(self.ingredient_dir, solvent_name, f"{solvent_name}.pdb")
        ]

        for src_file in files_to_copy:
            if os.path.isfile(src_file):
                subprocess.call(f"cp {src_file} {self.base_dir}/",
                                shell=True,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)

        # 尝试复制salt目录
        salt_dir = r"/home/aipacino/AI2EMD/hierarchical_active_learning_plus/utils/salt/"
        if os.path.isdir(salt_dir):
            subprocess.call(f"cp -v {salt_dir}/* {self.base_dir}",
                            shell=True,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


    def create_main_top(self):
        """创建main.top文件"""
        main_top = f"{self.base_dir}/main.top"
        if os.path.isfile(main_top):
            return

        with open(main_top, "w") as f:
            # 写入文件头
            f.write("; Created by Sobtop (http://sobereva.com/soft/sobtop) Version 1.0(dev5) on 2023-11-15\n\n")
            f.write("[ defaults ]\n")
            f.write("; nbfunc        comb-rule       gen-pairs       fudgeLJ    fudgeQQ\n")
            f.write("     1              2              yes            0.5       0.8333\n\n")

            # 汇总所有 atomtypes
            f.write("[ atomtypes ]\n")

            # 先添加额外原子类型
            additional_atomtypes = [
                "Li+         3      6.941000    1.000000    A      2.241501E-01    1.146797E-02",
                "p5          15    30.973762    0.000000    A      3.741775E-01    8.368000E-01",
                "f           9     18.998403    0.000000    A      3.118146E-01    2.552240E-01",
                "UF_B         5    10.811028    0.000000    A      3.637539E-01    7.531200E-01",
                "c            6    12.010736    0.000000    A      3.399670E-01    3.598240E-01",
                "os           8    15.999405    0.000000    A      3.000012E-01    7.112800E-01",
                "o            8    15.999405    0.000000    A      2.959922E-01    8.786400E-01",
                "n2           7    14.006703    0.000000    A      3.249999E-01    7.112800E-01",
                "sy          16    32.064787    0.000000    A      3.563595E-01    1.046000E+00",
                "s6          16    32.064787    0.000000    A      3.563595E-01    1.046000E+00",
                "c3           6    12.010736    0.000000    A      3.399670E-01    4.577296E-01"
            ]

            # 创建额外原子类型的集合用于去重
            additional_atomtype_names = set()
            for atomtype_line in additional_atomtypes:
                atomtype_name = atomtype_line.split()[0]  # 提取原子类型名称
                additional_atomtype_names.add(atomtype_name)

            # 收集所有溶剂中的atomtypes
            solvent_atomtypes = set()
            for solvent_name in self.name_list:
                itp_file = f"{self.base_dir}/{solvent_name}.itp"
                if os.path.isfile(itp_file):
                    self._extract_atomtypes(itp_file, solvent_atomtypes)

            # 先写入额外原子类型
            for atomtype_line in additional_atomtypes:
                f.write(atomtype_line + "\n")

            # 再写入溶剂中的atomtypes（排除与额外原子类型重复的）
            for atomtype_line in sorted(solvent_atomtypes):
                atomtype_name = atomtype_line.split()[0]  # 提取原子类型名称
                if atomtype_name not in additional_atomtype_names:
                    f.write(atomtype_line + "\n")

            f.write("\n")

            # 添加include文件
            for solvent_name in self.name_list:
                f.write(f'#include "{solvent_name}.itp"\n')
            f.write('#include "Li+.itp"\n')
            f.write('#include "PF6-.itp"\n\n')
            f.write('#include "BF4-.itp"\n')
            f.write('#include "BOB-.itp"\n\n')
            f.write('#include "FSI-.itp"\n')
            f.write('#include "Tf-.itp"\n\n')
            f.write('#include "TFSI-.itp"\n\n')

            # system部分
            f.write("[ system ]\n")
            f.write(" + ".join(self.name_list) + "\n\n")

            # molecules部分
            f.write("[ molecules ]\n")
            f.write("; Molecule      nmols\n")
            for solvent_name in self.name_list:
                f.write(f"{solvent_name}     1\n")

        # 修改溶剂itp文件：删除[atomtypes]区块
        self._remove_atomtypes_from_itp()

    def _extract_atomtypes(self, itp_file: str, atomtypes_set: set):
        """从itp文件中提取atomtypes区块到集合中"""
        in_block = False
        with open(itp_file, "r") as f:
            for line in f:
                if "[ atomtypes ]" in line:
                    in_block = True
                    continue
                if "[" in line and "]" in line and in_block:
                    in_block = False
                    continue
                if in_block and line.strip() and not line.strip().startswith(";"):
                    atomtypes_set.add(line.strip())  # 直接添加到集合中，自动去重

    def _remove_atomtypes_from_itp(self):
        """Remove [ atomtypes ] block from itp files while preserving other sections."""
        for solvent_name in self.name_list:
            itp_file = Path(os.path.join(self.base_dir, f"{solvent_name}.itp"))
            if not itp_file.is_file():
                print(f"Warning: {itp_file} does not exist, skipping.")
                continue

            # Read all lines
            with itp_file.open("r") as f:
                lines = f.readlines()

            new_lines = []
            in_atomtypes_block = False
            for line in lines:
                # Normalize line for comparison
                stripped_line = line.strip()

                # Check for start of [ atomtypes ] block
                if stripped_line.lower() == "[ atomtypes ]":
                    in_atomtypes_block = True
                    continue

                # Check for end of [ atomtypes ] block
                # A new section starts with '[' and ends with ']', or a blank line
                if in_atomtypes_block:
                    if stripped_line == "" or (stripped_line.startswith("[") and stripped_line.endswith("]")):
                        in_atomtypes_block = False
                    else:
                        continue  # Skip lines within [ atomtypes ] block

                # Keep all other lines
                new_lines.append(line)

            # Write back only if changes were made
            if len(new_lines) != len(lines):
                with itp_file.open("w") as f:
                    f.writelines(new_lines)
            else:
                print(f"No [ atomtypes ] block found in {itp_file}, no changes made.")
