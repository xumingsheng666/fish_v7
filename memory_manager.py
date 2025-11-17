"""
记忆管理模块：实现长短期记忆机制
- 短期记忆：当日决策历史
- 长期记忆：历史案例库
"""
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Any
import numpy as np

class MemoryManager:
    """记忆管理器：管理短期和长期记忆"""
    
    def __init__(self, base_dir="/mnt/nvme_data/fish_project/memory"):
        self.base_dir = base_dir
        self.short_term_file = os.path.join(base_dir, "short_term.json")
        self.long_term_dir = os.path.join(base_dir, "long_term")
        
        # 创建目录
        os.makedirs(self.base_dir, exist_ok=True)
        os.makedirs(self.long_term_dir, exist_ok=True)
        
        # 加载短期记忆
        self.short_term_memory = self._load_short_term()
        
    def _load_short_term(self) -> Dict:
        """加载短期记忆（当日）"""
        if os.path.exists(self.short_term_file):
            with open(self.short_term_file, 'r') as f:
                return json.load(f)
        return {
            "date": datetime.now().strftime("%Y-%m-%d"),
            "decisions": [],
            "efficiency_records": []
        }
    
    def add_decision(self, decision_record: Dict):
        """添加决策记录到短期记忆"""
        decision_record["timestamp"] = datetime.now().isoformat()
        self.short_term_memory["decisions"].append(decision_record)
        self._save_short_term()
        print(f"[记忆] 添加决策记录：{decision_record.get('action', 'unknown')}")
    
    def _save_short_term(self):
        """保存短期记忆"""
        with open(self.short_term_file, 'w') as f:
            json.dump(self.short_term_memory, f, indent=2, ensure_ascii=False)
    
    def get_recent_decisions(self, hours=6) -> List[Dict]:
        """获取最近N小时的决策"""
        cutoff = datetime.now() - timedelta(hours=hours)
        recent = []
        for decision in self.short_term_memory["decisions"]:
            if datetime.fromisoformat(decision["timestamp"]) > cutoff:
                recent.append(decision)
        return recent
    
    def calculate_efficiency(self) -> float:
        """计算历史增氧效率（mg/L per minute）"""
        records = self.short_term_memory.get("efficiency_records", [])
        if not records:
            return 0.05  # 默认值
        efficiencies = [r["efficiency"] for r in records if "efficiency" in r]
        return np.mean(efficiencies) if efficiencies else 0.05

print("记忆管理模块创建完成")
