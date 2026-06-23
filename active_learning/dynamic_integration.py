import os
import json
from .generate_dpdata import get_new_comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.resolve()


class BaseModel:
    def __init__(self, model_dir, som_class):
        """
        初始化基础模型。

        参数：
        - model_dir: 模型所在的文件夹路径（包含 .pt 权重和 train.json）
        - som_class: 一个 SOM 坐标元组 (x, y)，或一个坐标元组列表
        """
        self.model_dir = Path(model_dir)

        # 查找 .pt 模型文件
        self.model_paths = self.model_dir.glob("*.pth")

        # 读取 train.json 文件作为训练配置
        self.train_json_path = self.model_dir / "train.json"
        if self.train_json_path.exists():
            with open(self.train_json_path, 'r') as f:
                self.train_config = json.load(f)
        else:
            raise FileNotFoundError(f"未找到训练文件: {self.train_json_path}")

        # 设置 SOM 类别坐标
        if isinstance(som_class, tuple):
            self.som_class = [som_class]  # 单个坐标也统一转换为列表
        elif isinstance(som_class, list):
            self.som_class = som_class
        else:
            raise TypeError("som_class 应为一个坐标元组或一个坐标元组列表")


class Integration:
    def __init__(self, base_model_list, msom):
        """
        :param base_model_list: List[BaseModel]
        :param msom: MoleculeSOM 实例
        """
        self.base_models = base_model_list
        self.som_model = msom
        self.num_categories = 9

    def update_train(self, smile_list, iter_number, numb_steps=None, save_freq=None, level='fp'):
        """
        主动学习主循环更新与训练步骤
        """
        system_dict = get_new_comb(smile_list, iter_number, level=level)

        if not system_dict:
            print("没有发现新的体系组合需要处理")
            return

        # Step 1: 收集每个 base_model 需要更新的路径
        models_to_update = {model: {'training': [], 'validation': []} for model in self.base_models}

        for folder_name, smiles_comb in system_dict.items():
            categories = self.som_model.predict_category(smiles_comb)
            valid_categories = [cat for cat in categories if cat is not None]

            if not valid_categories:
                print(f"警告: 无法为组合 {folder_name} 预测有效类别")
                continue

            system_path_train = os.path.abspath(os.path.join(PROJECT_ROOT, "deepmd_data/train", f"iter_{iter_number}_{level}", folder_name))
            training_paths = []
            for root, dirs, files in os.walk(system_path_train):
                set_dirs = [d for d in dirs if d.startswith('set.')]
                if set_dirs:
                    training_paths.append(root)
                    dirs[:] = []

            system_path_valid = os.path.abspath(os.path.join(PROJECT_ROOT, "deepmd_data/valid", f"iter_{iter_number}_{level}", folder_name))
            valid_paths = []
            for root, dirs, files in os.walk(system_path_valid):
                set_dirs = [d for d in dirs if d.startswith('set.')]
                if set_dirs:
                    valid_paths.append(root)
                    dirs[:] = []

            if not training_paths:
                print(f"警告: 在 {system_path_train} 中未找到包含set.*的目录")
                continue

            for base_model in self.base_models:
                matched_categories = [cat for cat in valid_categories if cat in base_model.som_class]
                if matched_categories:
                    models_to_update[base_model]['training'].extend(training_paths)
                    models_to_update[base_model]['validation'].extend(valid_paths)

        # Step 2: 更新 train.json 文件
        updated_models = set()
        for base_model, paths_dict in models_to_update.items():
            training_paths_to_add = paths_dict['training']
            validation_paths_to_add = paths_dict['validation']

            if not training_paths_to_add and not validation_paths_to_add:
                continue

            train_json_path = Path(base_model.model_dir) / "train.json"
            if not train_json_path.exists():
                print(f"未找到 train.json: {train_json_path}")
                continue

            try:
                with open(train_json_path, 'r') as f:
                    train_data = json.load(f)

                updated = False

                # 更新训练步数
                if numb_steps is not None:
                    if train_data['training'].get('numb_steps') != numb_steps:
                        train_data['training']['numb_steps'] = numb_steps
                        updated = True
                        print(f"更新训练步数为: {numb_steps}")

                if save_freq is not None:
                    if train_data['training'].get('save_freq') != save_freq:
                        train_data['training']['save_freq'] = save_freq
                        updated = True
                        print(f"更新save_freq为: {numb_steps}")

                # 更新训练数据路径
                training_systems = train_data['training']['training_data']['systems']
                training_added_count = 0
                for path in training_paths_to_add:
                    if path not in training_systems:
                        training_systems.append(path)
                        training_added_count += 1

                # 更新验证数据路径
                validation_systems = train_data['training']['validation_data']['systems']
                validation_added_count = 0
                for path in validation_paths_to_add:
                    if path not in validation_systems:
                        validation_systems.append(path)
                        validation_added_count += 1

                if training_added_count > 0 or validation_added_count > 0 or updated:
                    with open(train_json_path, 'w') as f:
                        json.dump(train_data, f, indent=4)
                    updated_models.add(base_model)
                    print(f"模型 {base_model.model_dir} 更新完成: "
                          f"添加了 {training_added_count} 个训练路径, "
                          f"{validation_added_count} 个验证路径")
                else:
                    print(f"{base_model.model_dir} 无需更新 train.json")

            except Exception as e:
                print(f"处理 train.json 出错: {e}")

        print("所有训练配置文件更新完成，可以开始训练")
