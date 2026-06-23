# -*- coding: utf-8 -*-
# @Time       :2025/11/04 20:50
# @AUTHOR     :XU TAO
# @File       :parallel_runner
# @Software   :PyCharm
# @INSTITUTION:Chongqing University

import concurrent.futures
from tqdm import tqdm
import os
from typing import List
import subprocess
import re
from .myjson import modify_json
import shutil
from datetime import datetime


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
        
        
def create_solvation_env_in_directory(comb):
    """在组合的工作目录中运行create_solvation_env"""
    original_dir = os.getcwd()
    try:
        # 切换到组合的工作目录
        os.chdir(comb.cmd_working_dir)
        for item in os.listdir("."):
            item_path = os.path.join(".", item)
            print("cmd-restart: remove files:", item_path)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            else:
                shutil.rmtree(item_path)
        return comb.create_solvation_env()
    finally:
        # 确保切换回原目录
        os.chdir(original_dir)


def run_cmd_parallel(combinations: List, max_workers: int = None, show_progress: bool = True):
    """
    并行运行多个组合的GROMACS模拟
    """
    if max_workers is None:
        import multiprocessing
        max_workers = max(1, multiprocessing.cpu_count() - 2)

    print(f"开始并行运行 {len(combinations)} 个组合，使用 {max_workers} 个进程")

    results = []

    # 使用进程池并行执行
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务 - 使用包装函数
        future_to_comb = {
            executor.submit(create_solvation_env_in_directory, comb): comb
            for comb in combinations
        }

        # 设置进度条
        if show_progress:
            pbar = tqdm(total=len(combinations), desc="GROMACS并行模拟", unit="组合")

        # 收集结果
        for future in concurrent.futures.as_completed(future_to_comb):
            comb = future_to_comb[future]
            try:
                success = future.result()
                results.append((comb, success))
                status = "成功" if success else "失败"

                if show_progress:
                    pbar.set_postfix_str(f"当前: {comb.name} ({status})")
                    pbar.update(1)

            except Exception as exc:
                print(f"组合 {comb.name} 生成异常: {exc}")
                results.append((comb, False))

                if show_progress:
                    pbar.set_postfix_str(f"当前: {comb.name} (异常)")
                    pbar.update(1)

        if show_progress:
            pbar.close()

    # 统计结果
    success_count = sum(1 for _, success in results if success)
    failed_count = len(results) - success_count

    print(f"\n溶剂环境并行模拟完成统计:")
    print(f"成功: {success_count}")
    print(f"失败: {failed_count}")
    print(f"总计: {len(results)}")

    # 打印失败组合
    if failed_count > 0:
        failed_names = [comb.name for comb, success in results if not success]
        print(f"\n失败的组合: {' '.join(failed_names)}")

    return results


def modify_inp(comb):
    global_conf = comb.cfg["global"]
    aimd_conf = comb.cfg["aimd"]
    npt_gro_path = os.path.join(comb.cmd_working_dir, "NPT.gro")
    # 检查npt_gro_path是否存在
    if os.path.exists(npt_gro_path):
        subprocess.run(f"ln -s {npt_gro_path} .", shell=True, check=True, stderr=subprocess.STDOUT)
    else:
        print("Error: NPT.gro Not Exists, Skip AIMD Process")
        return

    # 执行 Multiwfn 命令，并将输出重定向到 output_file
    try:
        with open("Multiwfn.log", "w") as f:
            subprocess.run("Multiwfn NPT.gro < /home/aipacino/AI2EMD/hierarchical_active_learning_plus/utils/mix2inp.in",
                           shell=True, check=True, stdout=f, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as e:
        print(f"Failed to execute Multiwfn command: {e}")
        return

    # 修改 aimd.inp 文件
    aimd_path = "aimd.inp"
    try:
        with open(aimd_path, "r") as aimd_file:
            aimd_content = aimd_file.read()

        # 使用正则表达式修改文件内容
        aimd_content = re.sub(r"(MD\s*)0", r"\g<1>1", aimd_content)  # 将 MD  0 改为 MD  1
        aimd_content = re.sub(r"(STEPS\s*)\d+", rf'\g<1>{aimd_conf["aimd_steps"]}', aimd_content)  # 修改 STEPS 字段
        aimd_content = re.sub(r"(TIMESTEP\s*)\d+\.?\d*", rf'\g<1>{aimd_conf["time_step"]}', aimd_content)  # 修改 TIMESTEP 字段
        aimd_content = re.sub(r"(TIMECON\s*)\d+\.?\d*", rf'\g<1>{aimd_conf["TIMECON"]}', aimd_content)  # 修改 TIMECON 字段
        aimd_content = re.sub(r"(TEMPERATURE\s*)\d+\.?\d*", rf'\g<1>{global_conf["T_VALUES"]}', aimd_content)  # 修改TEMPERATURE字段
        aimd_content = re.sub(r"(CUTOFF\s*)\d+\.?\d*", rf'\g<1>{aimd_conf["CUTOFF"]}', aimd_content)  # 修改CUTOFF字段
        aimd_content = re.sub(r"(REL_CUTOFF\s*)\d+\.?\d*", rf'\g<1>{aimd_conf["REL_CUTOFF"]}', aimd_content)  # 修改REL_CUTOFF字段

        # 将修改后的内容写回 aimd.inp 文件
        with open(aimd_path, "w") as aimd_file:
            aimd_file.write(aimd_content)
    except FileNotFoundError:
        print(f"File {aimd_path} not found.")
    except Exception as e:
        print(f"Failed to modify aimd.inp file: {e}")


def run_aimd_sequential(comb, cores):
    original_dir = os.getcwd()
    working_dir = comb.aimd_working_dir
    try:
        # 切换到组合的工作目录
        os.chdir(working_dir)
        for item in os.listdir("."):
            item_path = os.path.join(".", item)
            tprint("aimd-restart: remove files:", item_path)
            if os.path.isfile(item_path) or os.path.islink(item_path):
                os.unlink(item_path)
            else:
                shutil.rmtree(item_path)
        modify_inp(comb)
        try:
            subprocess.run(f"mpirun -np {cores} cp2k.popt aimd.inp > aimd.out", shell=True, check=True,
                           stderr=subprocess.STDOUT)
            try:
                modify_json(
                    comb.config_json_path,
                    modifications=[
                        (["aimd", "finished"], True)
                    ]
                )
                tprint(f"组合 {comb.name} AIMD模拟完成")
                return True
            except Exception as e:
                tprint(f"JSON更新失败: {e}")
        except subprocess.CalledProcessError as e:
            tprint(f"Failed to execute cp2k command: {e}")
            return
    finally:
        # 确保切换回原目录
        os.chdir(original_dir)
