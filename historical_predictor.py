"""
历史数据推算模块 - 解决25分钟数据不足时的降级方案
当增氧机关闭时间不足25分钟时，使用历史数据推算
"""
import numpy as np
from typing import Dict, Optional, List
from datetime import datetime, timedelta

class HistoricalPredictor:
    """基于历史数据的DO预测器"""
    
    def __init__(self):
        # 默认下降速率（基于经验值）
        self.default_decline_rates = {
            "low_temp": 0.03,    # <20℃ 时的下降速率 mg/L/min
            "medium_temp": 0.05,  # 20-25℃ 
            "high_temp": 0.08,    # >25℃
            "feeding_time": 0.10, # 喂食期间
            "night_time": 0.04    # 夜间
        }
        
    def predict_from_history(
        self, 
        current_do: float, 
        water_temp: float,
        current_hour: int,
        history_data: Dict = None,
        closed_duration: int = 0
    ) -> Dict:
        """
        基于历史数据推算DO变化
        
        Args:
            current_do: 当前溶解氧浓度
            water_temp: 当前水温
            current_hour: 当前小时
            history_data: 历史数据（如果有）
            closed_duration: 已关闭时长（分钟）
            
        Returns:
            预测结果字典
        """
        # 1. 确定基础下降速率
        if water_temp < 20:
            base_rate = self.default_decline_rates["low_temp"]
            temp_context = "低温(<20℃)"
        elif water_temp <= 25:
            base_rate = self.default_decline_rates["medium_temp"]
            temp_context = "中温(20-25℃)"
        else:
            base_rate = self.default_decline_rates["high_temp"]
            temp_context = "高温(>25℃)"
            
        # 2. 时段修正
        time_factor = 1.0
        time_context = ""
        
        # 喂食时段（8-10点，14-16点）
        if 8 <= current_hour < 10 or 14 <= current_hour < 16:
            time_factor = 1.5  # 喂食期耗氧增加50%
            time_context = "喂食期"
        # 夜间时段（22点-次日6点）
        elif current_hour >= 22 or current_hour < 6:
            time_factor = 0.8  # 夜间耗氧减少20%
            time_context = "夜间"
        else:
            time_context = "日间"
            
        # 3. 从历史数据学习（如果有）
        if history_data and self._has_valid_history(history_data):
            learned_rate = self._learn_from_history(history_data)
            if learned_rate:
                # 融合历史学习和理论值
                final_rate = 0.7 * learned_rate + 0.3 * (base_rate * time_factor)
                learning_context = f"历史学习({learned_rate:.3f}mg/L/min)"
            else:
                final_rate = base_rate * time_factor
                learning_context = "历史数据不足"
        else:
            final_rate = base_rate * time_factor
            learning_context = "使用理论值"
            
        # 4. 计算预测值
        # 考虑已关闭时长
        total_prediction_time = 30 - closed_duration  # 还需要预测的时间
        if total_prediction_time <= 0:
            predicted_do = current_do  # 已经超过30分钟
        else:
            predicted_do = current_do - (final_rate * total_prediction_time)
            
        # 5. 构建返回结果
        result = {
            "predicted_do": round(max(predicted_do, 0), 2),  # 不能为负
            "decline_rate": round(final_rate, 4),
            "confidence": "medium" if history_data else "low",
            "method": "historical_estimation",
            "context": {
                "temperature": temp_context,
                "time_period": time_context,
                "learning": learning_context,
                "closed_duration": f"{closed_duration}分钟",
                "base_rate": base_rate,
                "time_factor": time_factor
            },
            "reasoning": (
                f"基于{temp_context}和{time_context}条件，"
                f"使用{learning_context}推算，"
                f"预计DO下降速率为{final_rate:.3f}mg/L/min，"
                f"30分钟后预计为{predicted_do:.2f}mg/L"
            )
        }
        
        return result
        
    def _has_valid_history(self, history_data: Dict) -> bool:
        """检查是否有有效的历史数据"""
        if not history_data:
            return False
        # 检查是否有溶解氧浓度数据
        return '溶解氧浓度' in history_data and history_data['溶解氧浓度']
        
    def _learn_from_history(self, history_data: Dict) -> Optional[float]:
        """从历史数据学习实际下降速率"""
        try:
            do_values = history_data.get('溶解氧浓度', [])
            if isinstance(do_values, str):
                # 处理字符串格式的列表
                do_values = eval(do_values)
                
            if len(do_values) < 2:
                return None
                
            # 转换为浮点数
            do_values = [float(v) for v in do_values]
            
            # 计算平均变化率
            rates = []
            for i in range(1, len(do_values)):
                # 假设每个数据点间隔相同
                rate = (do_values[i-1] - do_values[i])  # mg/L per interval
                if rate > 0:  # 只考虑下降
                    rates.append(rate)
                    
            if rates:
                # 返回平均下降速率
                avg_rate = np.mean(rates)
                # 需要根据实际时间间隔调整
                # 这里假设历史数据是每分钟一个点
                return avg_rate
            
        except Exception as e:
            print(f"[历史学习] 解析失败: {e}")
            
        return None

# 测试代码
if __name__ == "__main__":
    predictor = HistoricalPredictor()
    
    # 模拟测试
    result = predictor.predict_from_history(
        current_do=6.5,
        water_temp=24,
        current_hour=9,  # 喂食时段
        closed_duration=10  # 已关闭10分钟
    )
    
    print("预测结果:")
    for key, value in result.items():
        print(f"  {key}: {value}")
