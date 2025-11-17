"""
向量检索模块 - 实现导师要求的长期记忆检索
使用Sentence-BERT进行语义相似度检索
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Tuple
import os
from datetime import datetime

class VectorRetrieval:
    """基于向量的案例检索系统"""
    
    def __init__(self, model_name='/mnt/nvme_data/all-MiniLM-L6-v2'):
        """初始化向量检索系统"""
        print("[初始化] 加载Sentence-BERT模型...")
        self.encoder = SentenceTransformer(model_name)
        self.case_vectors = []  # 存储所有案例的向量
        self.cases = []  # 存储原始案例
        self.index_map = {}  # 索引映射
        
    def encode_case(self, case_data: Dict) -> str:
        """将案例转换为可检索的文本"""
        # 构建案例的文本表示
        text_parts = []
        
        # 1. 基础信息
        if 'timestamp' in case_data:
            text_parts.append(f"时间: {case_data['timestamp']}")
        
        # 2. 环境状态
        if 'current_do' in case_data:
            text_parts.append(f"溶解氧: {case_data['current_do']}mg/L")
        if 'predict_do' in case_data:
            text_parts.append(f"预测溶解氧: {case_data['predict_do']}mg/L")
        
        # 3. 决策信息
        if 'action' in case_data:
            text_parts.append(f"决策: {case_data['action']}")
        if 'risk_level' in case_data:
            text_parts.append(f"风险等级: {case_data['risk_level']}")
        
        # 4. 阈值信息
        if 'threshold' in case_data:
            threshold = case_data['threshold']
            text_parts.append(f"阈值范围: {threshold.get('min', 5.0)}-{threshold.get('max', 6.0)}mg/L")
            if 'reasoning' in threshold:
                text_parts.append(f"阈值理由: {threshold['reasoning']}")
        
        # 5. 上下文信息（如果有）
        if 'context' in case_data:
            context = case_data['context']
            if 'water_temp' in context:
                text_parts.append(f"水温: {context['water_temp']}℃")
            if 'ph' in context:
                text_parts.append(f"pH: {context['ph']}")
            if 'weather' in context:
                text_parts.append(f"天气: {context['weather']}")
        
        return " | ".join(text_parts)
    
    def add_case(self, case_data: Dict):
        """添加新案例到检索库"""
        # 转换为文本
        case_text = self.encode_case(case_data)
        
        # 编码为向量
        case_vector = self.encoder.encode(case_text)
        
        # 存储
        self.cases.append(case_data)
        self.case_vectors.append(case_vector)
        
        print(f"[案例存储] 添加案例 #{len(self.cases)}: {case_data.get('action', 'unknown')}")
    
    def retrieve_similar_cases(self, query_context: Dict, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """检索相似案例"""
        if not self.cases:
            print("[检索] 案例库为空")
            return []
        
        # 编码查询
        query_text = self.encode_case(query_context)
        query_vector = self.encoder.encode(query_text)
        
        # 计算相似度
        similarities = []
        for i, case_vector in enumerate(self.case_vectors):
            sim = np.dot(query_vector, case_vector) / (np.linalg.norm(query_vector) * np.linalg.norm(case_vector))
            similarities.append((i, sim))
        
        # 排序并返回top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for idx, sim in similarities[:top_k]:
            results.append((self.cases[idx], sim))
            print(f"[相似案例] 相似度{sim:.3f}: {self.cases[idx].get('action', 'unknown')}")
        
        return results
    
    def save_to_file(self, filepath: str):
        """保存检索库到文件"""
        data = {
            'cases': self.cases,
            'vectors': [v.tolist() for v in self.case_vectors]
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[保存] 已保存{len(self.cases)}个案例到 {filepath}")
    
    def load_from_file(self, filepath: str):
        """从文件加载检索库"""
        if not os.path.exists(filepath):
            print(f"[加载] 文件不存在: {filepath}")
            return
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.cases = data['cases']
        self.case_vectors = [np.array(v) for v in data['vectors']]
        print(f"[加载] 已加载{len(self.cases)}个案例")

# 测试代码
if __name__ == "__main__":
    retrieval = VectorRetrieval()
    print("✅ 向量检索模块创建成功")
