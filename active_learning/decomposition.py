import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, Descriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator
from minisom import MiniSom
from collections import Counter
import pandas as pd
from pathlib import Path


class MoleculeSOM:
    """绘制SOM图和根据smiles判断位置"""

    def __init__(self, som_path=None, fp_type='ECFP', som_size=(3, 3), sigma=0.3, learning_rate=0.8, random_seed=42):
        self.fp_type = fp_type
        self.som_size = som_size
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        self.som = None
        self.fps = []
        self.df_valid = pd.DataFrame()
        self.win_map = {}
        self.input_len = None
        self.som_path = som_path
        self.plot_path = None
        self.som_counts = {}

    def smiles_to_fp(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return None
        try:
            if self.fp_type == 'ECFP':
                morgan_gen = GetMorganGenerator(radius=2, fpSize=2048)
                fp = morgan_gen.GetFingerprint(mol)
                return np.array(fp)
            elif self.fp_type == 'MACCS':
                return np.array(MACCSkeys.GenMACCSKeys(mol))
            elif self.fp_type == 'Descriptors':
                descs = [desc[1](mol) for desc in Descriptors._descList]
                return np.nan_to_num(descs, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                raise ValueError("Unknown fingerprint type.")
        except Exception:
            return None

    def fit(self, data):
        """
        支持两种输入方式：
        - Excel 文件路径 (str/Path)
        - 直接传入 DataFrame
        返回：
        - 一个字典，键为SOM坐标 (x, y)，值为该坐标的分子数目
        """
        if isinstance(data, (str, Path)):
            df = pd.read_excel(data)
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            raise TypeError("输入必须是 Excel 文件路径或 pandas DataFrame")

        df = df.dropna(subset=["SMILES"])
        fps = []
        valid_rows = []

        for _, row in df.iterrows():
            category = self.get_molecule_category(row["SMILES"])
            fp = self.smiles_to_fp(row["SMILES"])
            if fp is not None:
                row['Category'] = category
                fps.append(fp)
                valid_rows.append(row)

        self.df_valid = pd.DataFrame(valid_rows)
        self.fps = fps
        self.input_len = len(fps[0]) if fps else 0

        self.som = MiniSom(self.som_size[0], self.som_size[1], self.input_len,
                           sigma=self.sigma, learning_rate=self.learning_rate,
                           random_seed=self.random_seed)
        self.som.random_weights_init(fps)
        self.som.train(fps, 20000, verbose=False)

        self._update_win_map()
        self._save_state()
        self.plot_grid(plot_path="SOM.png")
        return self.som_counts

    def fit_from_counts(self, som_counts):
        """从检查点恢复SOM状态"""
        self.som_counts = som_counts
        self.win_map = {coord: ["Unknown"] * count for coord, count in som_counts.items()}

        # 重新创建SOM对象但不训练
        if self.fps:
            self.som = MiniSom(self.som_size[0], self.som_size[1], self.input_len,
                               sigma=self.sigma, learning_rate=self.learning_rate,
                               random_seed=self.random_seed)
            self.som.random_weights_init(self.fps)

    def _update_win_map(self):
        """更新win_map和som_counts"""
        self.win_map = {}
        for fp, row in zip(self.fps, self.df_valid.to_dict('records')):
            x, y = self.som.winner(fp)
            key = (x, y)
            if key not in self.win_map:
                self.win_map[key] = []
            self.win_map[key].append(f"{row['Category']}")

        self.som_counts = {key: len(val) for key, val in self.win_map.items()}

        # 添加坐标和SOM类别到DataFrame
        som_coords = [self.som.winner(fp) for fp in self.fps]
        self.df_valid["SOM_X"] = [coord[0] for coord in som_coords]
        self.df_valid["SOM_Y"] = [coord[1] for coord in som_coords]
        self.df_valid["SOM_Category"] = [f"{coord[0]}_{coord[1]}" for coord in som_coords]

    def _save_state(self):
        """保存模型状态"""
        if self.som_path:
            state = {
                'som_size': self.som_size,
                'sigma': self.sigma,
                'learning_rate': self.learning_rate,
                'random_seed': self.random_seed,
                'input_len': self.input_len,
                'som_counts': self.som_counts,
                'fp_type': self.fp_type
            }
            with open(self.som_path, 'wb') as f:
                pickle.dump(state, f)

    @classmethod
    def load_from_checkpoint(cls, filepath, df=None):
        """从检查点加载模型"""
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                state = pickle.load(f)

            instance = cls(
                som_path=filepath,
                fp_type=state['fp_type'],
                som_size=state['som_size'],
                sigma=state['sigma'],
                learning_rate=state['learning_rate'],
                random_seed=state['random_seed']
            )
            instance.input_len = state['input_len']
            instance.fit_from_counts(state['som_counts'])

            if df is not None:
                instance.df_valid = df
            return instance
        else:
            if df is None:
                raise ValueError("检查点文件不存在且未提供训练数据")
            instance = cls(filepath)
            instance.fit(df)
            return instance

    def plot_grid(self, plot_path=None):
        """绘制SOM网格图"""
        plot_path = plot_path or self.plot_path
        if not self.som_counts:
            raise ValueError("请先训练模型或加载检查点")

        heat_map = np.zeros(self.som_size)
        for (x, y), count in self.som_counts.items():
            heat_map[x, y] = count

        plt.figure(figsize=(6, 6))
        plt.imshow(heat_map.T, cmap='Blues', origin='lower')

        for i in range(self.som_size[0]):
            for j in range(self.som_size[1]):
                plt.text(i, j, int(heat_map[i, j]), ha='center', va='center', color='black')

        plt.title(f"SOM Grid: Molecule Distribution ({self.fp_type})")
        plt.colorbar(label='Molecule Count')
        plt.xticks(np.arange(self.som_size[0]))
        plt.yticks(np.arange(self.som_size[1]))
        plt.grid(False)
        plt.tight_layout()

        if plot_path:
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')

    def predict_category(self, smiles_list):
        """预测SMILES的SOM类别"""
        if not self.som:
            raise ValueError("请先训练模型或加载检查点")

        results = []
        for smiles in smiles_list:
            fp = self.smiles_to_fp(smiles)
            if fp is not None:
                winner = self.som.winner(fp)
                # 转为普通 Python int，确保 JSON 可序列化
                winner_tuple = (int(winner[0]), int(winner[1]))
                results.append(winner_tuple)
            else:
                results.append(None)
        return results

    @staticmethod
    def get_molecule_category(smiles):
        """根据SMILES判断分子类别"""
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return 'Other'

        smiles_str = Chem.MolToSmiles(mol)
        if 'O' in smiles_str:
            if 'C=O' in smiles_str:
                if '[O]' in smiles_str:
                    return 'Acyclic Ester'
                else:
                    return 'Cyclic Ester'
            elif 'C-O' in smiles_str:
                if '[O]' in smiles_str:
                    return 'Acyclic Ether'
                else:
                    return 'Cyclic Ether'
        return 'Other'
