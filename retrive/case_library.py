import re
import json
import numpy as np
from sentence_transformers import SentenceTransformer, util  # 用于文本语义相似度

# 初始化语义模型（用于趋势描述匹配）
model = SentenceTransformer('/mnt/nvme_data/models/bge-m3')

class CaseLibrary:
    def __init__(self, db_path="/mnt/nvme_data/fish_project/cases/reality_cases/cases.json"):
        self.db_path = db_path
        self.cases = self.load_cases()  # 加载历史案例库（列表，每个元素为完整案例）
    
    def load_cases(self):
        """从文件加载案例库（首次运行可初始化空列表）"""
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return []
    
    def save_case(self, new_case):
        """存入新案例（含自然语言描述+大模型回答）"""
        self.cases.append(new_case)
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.cases, f, ensure_ascii=False, indent=2)