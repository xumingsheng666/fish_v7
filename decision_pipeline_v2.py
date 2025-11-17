import os
"""
8阶段决策Pipeline V2 - 按照导师要求的完整架构
解决了原始版本太简单的问题，实现真正的多阶段智能决策
"""
import json
import asyncio
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional, Tuple
from historical_predictor import HistoricalPredictor
from client import mcp_client_instance
from vector_retrieval import VectorRetrieval
import numpy as np

class DecisionPipelineV2:
    """升级版8阶段决策管道"""
    
    def __init__(self, memory_manager, case_library=None, mcp_client=None):
        self.memory_manager = memory_manager
        self.case_library = case_library  # 用于长期记忆检索
        self.mcp_client_instance = mcp_client  # 添加mcp_client
        self.pipeline_log = []  # 详细记录每个阶段
        self.start_time = None
        
    async def execute_full_pipeline(self, trigger_reason: str) -> Dict:
        """
        执行完整的8阶段Pipeline
        
        Args:
            trigger_reason: 触发原因（scheduled_check/after_aerator_off/initial/emergency）
        
        Returns:
            完整的决策结果
        """
        self.start_time = datetime.now()
        self.pipeline_log = []
        
        print(f"\n{'='*70}")
        print(f"[Pipeline V2] 启动 - {self.start_time.strftime('%H:%M:%S')} - 触发:{trigger_reason}")
        print("="*70)
        
        # ============ 阶段1：数据采集 ============
        stage1_data = await self.stage1_data_collection()
        
        # ============ 阶段2：小模型预测（体现协同） ============
        predictions = await self.stage2_small_model_prediction(stage1_data)
        
        # ============ 阶段3：记忆检索 ============
        memory_context = await self.stage3_memory_retrieval(stage1_data, trigger_reason)
        
        # ============ 阶段4：大模型多阶段决策（核心） ============
        decision = await self.stage4_multi_level_decision(
            stage1_data, predictions, memory_context, trigger_reason
        )
        
        # ============ 阶段5：动态参数计算 ============
        optimized_params = await self.stage5_dynamic_parameter_calculation(
            decision, stage1_data, memory_context
        )
        
        # ============ 阶段6：执行控制 ============
        execution_result = await self.stage6_execute_control(optimized_params, stage1_data)
        
        # ============ 阶段7：调度管理（闭环关键） ============
        schedule_result = await self.stage7_schedule_management(optimized_params)
        
        # ============ 阶段8：记忆更新与效果评估 ============
        memory_result = await self.stage8_memory_update(
            stage1_data, predictions, optimized_params, execution_result
        )
        
        # 生成完整报告
        pipeline_report = self._generate_pipeline_report()
        
        print(f"\n[Pipeline V2] 完成 - 耗时: {(datetime.now()-self.start_time).total_seconds():.2f}秒")
        print("="*70)
        
        return {
            "decision": optimized_params,
            "execution": execution_result,
            "schedule": schedule_result,
            "memory": memory_result,
            "report": pipeline_report
        }
    
    async def stage1_data_collection(self) -> Dict:
        """阶段1：数据采集"""
        print("\n[Stage 1] 数据采集层")
        print("-" * 40)
        
        # 导入数据获取函数
        from data_fetch.sensor import fetch_sensor_data, fetch_sensor_history_data_30mins
        from data_fetch.weather import fetch_weather_data
        from data_fetch.device import fetch_device_data, fetch_status_adjust_records
        from data_fetch.predictRDO import fetch_rdo_predict_data
        
        data = {}
        
        # 并行获取所有数据
        tasks = {
            "sensor": fetch_sensor_data(),
            "weather": fetch_weather_data(),
            "device": fetch_device_data(),
            "history": fetch_sensor_history_data_30mins(),
            "status_records": fetch_status_adjust_records(),
        }
        
        for name, task in tasks.items():
            try:
                data[name] = await task
                print(f"  ✓ {name}: 获取成功")
            except Exception as e:
                print(f"  ✗ {name}: 失败 - {e}")
                data[name] = None
        
        # 添加固定数据
        data["fish_info"] = {"种类": "鲤鱼", "数量": 45, "阶段": "成鱼"}
        data["timestamp"] = datetime.now().isoformat()
        
        self._log_stage("数据采集", data, success=True)
        return data
    async def stage2_small_model_prediction(self, data: Dict) -> Dict:
        """阶段2：小模型预测（增强版：包含25分钟降级方案）"""
        print("\n[Stage 2] 小模型预测层")
        print("-" * 40)

        predictions = {}
        device_status = data.get("device", {}).get("状态", "未知")

        if device_status == "关闭":
            # 原有逻辑：增氧机关闭时调用预测模型
            print("  增氧机关闭，执行DO预测...")
            from data_fetch.predictRDO import fetch_rdo_predict_data
            from historical_predictor import HistoricalPredictor

            try:
                rdo_result = await fetch_rdo_predict_data()
                if rdo_result and "predictions" in rdo_result:
                    # 成功获取预测
                    predictions["do_after_30min"] = rdo_result["predictions"][0]
                    predictions["confidence"] = "high"
                    predictions["method"] = "lstm_model"
                    predictions["scenario"] = "aerator_off_continue"
                    print(f"  ✓ 预测30分钟后DO: {predictions['do_after_30min']:.2f}mg/L（LSTM模型）")
                else:
                    # 数据不足，使用降级方案
                    print("  ⚠ 数据不足（<25分钟），启用历史推算...")
                    
                    # 获取必要参数
                    current_do = float(data.get("sensor", {}).get("溶解氧浓度", 5.0))
                    water_temp = float(data.get("sensor", {}).get("水温", 25.0))
                    current_hour = datetime.now().hour
                    history_data = data.get("history", {})
                    
                    # 计算已关闭时长（从status_records获取）
                    closed_duration = 0
                    status_records = data.get("status_records", [])
                    if status_records and len(status_records) > 0:
                        # 查找最近的关闭记录
                        for record in status_records:
                            if record.get("status") == 0:  # 0表示关闭
                                try:
                                    start_time = datetime.fromisoformat(record.get("startTime", ""))
                                    closed_duration = int((datetime.now() - start_time).total_seconds() / 60)
                                    break
                                except:
                                    pass
                    
                    # 使用历史推算
                    predictor = HistoricalPredictor()
                    historical_result = predictor.predict_from_history(
                        current_do=current_do,
                        water_temp=water_temp,
                        current_hour=current_hour,
                        history_data=history_data,
                        closed_duration=closed_duration
                    )
                    
                    # 更新预测结果
                    predictions["do_after_30min"] = historical_result["predicted_do"]
                    predictions["confidence"] = historical_result["confidence"]
                    predictions["method"] = historical_result["method"]
                    predictions["decline_rate"] = historical_result["decline_rate"]
                    predictions["scenario"] = "aerator_off_continue"
                    predictions["reasoning"] = historical_result["reasoning"]
                    predictions["context"] = historical_result["context"]
                    
                    print(f"  ✓ 历史推算30分钟后DO: {predictions['do_after_30min']:.2f}mg/L")
                    print(f"    - 下降速率: {predictions['decline_rate']:.3f}mg/L/min")
                    print(f"    - 置信度: {predictions['confidence']}")
                    print(f"    - 依据: {predictions['context']['temperature']}, {predictions['context']['time_period']}")
                    
            except Exception as e:
                print(f"  ✗ 预测失败: {e}")
                predictions["error"] = str(e)
                predictions["do_after_30min"] = None
                predictions["confidence"] = "failed"
                
        else:
            # 增强逻辑：增氧机开启时也要提供分析！
            print("  增氧机开启中，提供情景分析...")

            # 基于历史数据估算
            current_do = float(data.get("sensor", {}).get("溶解氧浓度", 5.0))
            water_temp = float(data.get("sensor", {}).get("水温", 25.0))
            current_hour = datetime.now().hour
            history = data.get("history", {})

            # 使用历史推算器计算如果关闭的情况
            from historical_predictor import HistoricalPredictor
            predictor = HistoricalPredictor()
            
            # 如果现在关闭，30分钟后的预测
            off_prediction = predictor.predict_from_history(
                current_do=current_do,
                water_temp=water_temp,
                current_hour=current_hour,
                history_data=history,
                closed_duration=0  # 假设刚关闭
            )

            predictions["scenario_analysis"] = {
                "current_status": "aerator_on",
                "current_do": current_do,
                "if_turn_off_now": {
                    "estimated_30min_do": off_prediction["predicted_do"],
                    "decline_rate": off_prediction["decline_rate"],
                    "risk_assessment": "high" if off_prediction["predicted_do"] < 5.0 else "low",
                    "reasoning": off_prediction["reasoning"]
                },
                "if_keep_on": {
                    "estimated_30min_do": round(min(current_do + 0.03 * 30, 7.0), 2),
                    "increase_rate": 0.03,
                    "energy_cost": "持续耗能"
                }
            }

            # 给大模型的参考建议
            if_off_do = off_prediction["predicted_do"]
            predictions["recommendation"] = {
                "action_suggestion": "keep_on" if if_off_do < 5.0 else "consider_off",
                "reasoning": f"基于历史推算，关闭后预计DO降至{if_off_do:.1f}mg/L"
            }

            print(f"  ✓ 情景分析: 关闭后30分钟预计{if_off_do:.1f}mg/L")
            print(f"    - 推算依据: {off_prediction['context']['temperature']}, {off_prediction['context']['time_period']}")
            print(f"  ✓ 建议: {predictions['recommendation']['action_suggestion']}")

        self._log_stage("小模型预测", predictions, success=True)
        return predictions

    async def stage3_memory_retrieval(self, data: Dict, trigger_reason: str) -> Dict:
        """阶段3：记忆检索（增强版：加入向量检索）"""
        print("\n[Stage 3] 记忆检索层")
        print("-" * 40)
    
        memory = {}
        
        recent_decisions = self.memory_manager.get_recent_decisions(hours=6)
        memory["recent_decisions"] = recent_decisions
        print(f"  ✓ 短期记忆: {len(recent_decisions)}条最近决策")
        
        efficiency = self._calculate_aeration_efficiency(recent_decisions)
        memory["efficiency"] = efficiency
        print(f"  ✓ 历史效率: {efficiency:.3f} mg/L/min")
        
        if not hasattr(self, 'vector_retrieval'):
            self.vector_retrieval = VectorRetrieval()
            case_file = "cases/vector_cases.json"
            if os.path.exists(case_file):
                self.vector_retrieval.load_from_file(case_file)
        
        current_context = {
            "current_do": float(data.get("sensor", {}).get("溶解氧浓度", 5.0)),
            "water_temp": float(data.get("sensor", {}).get("水温", 25.0)),
            "ph": float(data.get("sensor", {}).get("pH值", 7.0)),
            "device_status": data.get("device", {}).get("状态", "未知"),
            "trigger_reason": trigger_reason,
            "time_hour": datetime.now().hour,
            "fish_count": data.get("fish_info", {}).get("数量", 45)
        }
        
        similar_cases = self.vector_retrieval.retrieve_similar_cases(
            current_context, 
            top_k=3  # 检索最相似的3个案例
        )
        
        memory["similar_cases"] = []
        for case, similarity in similar_cases:
            memory["similar_cases"].append({
                "similarity": similarity,
                "action": case.get("action"),
                "duration": case.get("duration"),
                "effect": case.get("evaluation", {}).get("summary", "未知")
            })
        
        if similar_cases:
            print(f"  ✓ 长期记忆: 检索到{len(similar_cases)}个相似案例")
            for i, (case, sim) in enumerate(similar_cases[:3]):
                print(f"    案例{i+1}: 相似度{sim:.2f}, 动作={case.get('action')}")
        else:
            print("  ⚠ 长期记忆: 暂无相似案例")
        
        memory["patterns"] = self._analyze_decision_patterns(recent_decisions)
        
        self._log_stage("记忆检索", memory, success=True)
        return memory
    
    def build_enhanced_llm_context(self, data, predictions, memory, trigger_reason):
        """构建增强的大模型上下文，明确包含小模型分析"""
        
        current_do = float(data.get("sensor", {}).get("溶解氧浓度", 5.0))
        device_status = data.get("device", {}).get("状态", "未知")
        
        # 构建小模型分析部分（导师要求的重点！）
        small_model_section = """
    【小模型预测与分析】*重要参考*
    """
        
        if predictions.get("do_after_30min") is not None:
            # 增氧机关闭时的真实预测
            small_model_section += f"""
    - 预测类型：基于LSTM深度学习模型
    - 30分钟后预测DO：{predictions['do_after_30min']:.2f}mg/L
    - 预测置信度：{predictions.get('confidence', 'unknown')}
    - 场景：增氧机持续关闭
    ⚠️ 重要：预测值{predictions['do_after_30min']:.2f}mg/L，{'低于阈值需立即干预' if predictions['do_after_30min'] < 5.0 else '仍在安全范围'}
    """
        elif predictions.get("scenario_analysis"):
            # 增氧机开启时的情景分析
            analysis = predictions["scenario_analysis"]
            if_off = analysis["if_turn_off_now"]
            small_model_section += f"""
    - 分析类型：情景模拟分析
    - 当前状态：增氧机开启中
    - 当前DO：{analysis['current_do']:.2f}mg/L
    
    【情景1】如果现在关闭增氧机：
      - 30分钟后预计：{if_off['estimated_30min_do']}mg/L
      - 下降速率：{if_off['decline_rate']}mg/L/min
      - 风险评估：{if_off['risk_assessment']}
      
    【情景2】如果保持开启：
      - 30分钟后预计：{analysis['if_keep_on']['estimated_30min_do']}mg/L
      - 能源消耗：持续耗能
    
    【小模型建议】：{predictions['recommendation']['action_suggestion']}
    理由：{predictions['recommendation']['reasoning']}
    """
        else:
            small_model_section += """
    - 无预测数据可用
    """
        
        # 相似案例参考
        similar_cases_section = ""
        if memory.get("similar_cases"):
            similar_cases_section = "\n【历史相似案例参考】\n"
            for i, case in enumerate(memory["similar_cases"][:3], 1):
                similar_cases_section += f"""
    案例{i}（相似度{case['similarity']:.2f}）：
      - 决策：{case['action']}
      - 时长：{case.get('duration', 'N/A')}分钟
      - 效果：{case.get('effect', '未知')}
    """
        
        # 完整上下文
        full_context = f"""
    你是水产养殖增氧控制专家，请基于以下数据进行三层决策分析：
    
    【当前实时状态】
    - 溶解氧浓度：{current_do}mg/L
    - 增氧机状态：{device_status}
    - 触发原因：{trigger_reason}
    
    {small_model_section}
    
    {similar_cases_section}
    
    【决策要求】
    1. 你必须明确参考小模型的预测/分析结果
    2. 在reasoning.small_model_ref中详细说明如何使用了小模型的分析
    3. 如果小模型预测DO将低于阈值，必须采取预防措施
    4. 平衡安全性与节能需求
    
    输出JSON格式：
{{
    "risk_level": "LOW/MEDIUM/HIGH/CRITICAL",
    "risk_reasoning": "风险评估依据",
    "threshold": {{"min": 5.2, "max": 6.5}},
    "threshold_reasoning": "阈值计算依据",
    "action": "aerator_on/keep_off/smart_wait",
    "duration": null或整数(分钟),
    "next_check": 整数(分钟),
    "reasoning": {{
        "main": "主要决策依据",
        "small_model_ref": "【必填】详细说明如何参考了小模型的情景分析或预测结果",
        "energy_saving": "节能考虑"
    }}
}}

特别注意：
1. reasoning.small_model_ref是必填项，必须明确说明参考了小模型的哪些分析！
2. 仅输出JSON，不要调用任何工具（aerator_on/off）
3. 工具调用将在后续步骤中根据你的决策自动执行，必须明确说明参考了小模型的哪些分析！
    """
        return full_context


    async def stage4_multi_level_decision(
            self, data: Dict, predictions: Dict, memory: Dict, trigger_reason: str
        ) -> Dict:
            """阶段4：大模型多阶段决策（核心）- 真正的AI决策"""
            print("\n[Stage 4] 大模型多层决策")
            print("-" * 40)
            
            decision = {}
            
            # 准备当前状态数据
            current_do = float(data.get("sensor", {}).get("溶解氧浓度", 5.0))
            water_temp = float(data.get("sensor", {}).get("水温", 25.0))
            ph_value = float(data.get("sensor", {}).get("pH值", 7.0))
            device_status = data.get("device", {}).get("状态", "未知")
            
            # 构建给大模型的完整上下文
            llm_context = self.build_enhanced_llm_context(data, predictions, memory, trigger_reason)

            # 调用真正的大模型！
            from client import mcp_client_instance
            if mcp_client_instance:
                try:
                    print("  [调用大模型分析中...]")
                    
                    if mcp_client_instance:
                        # 调用大模型
                        model_response = await mcp_client_instance.process_query(llm_context)
                        
                        # 解析JSON响应
                        import json
                        try:
                            # 清理markdown代码块标记
                            if '```json' in model_response:
                                model_response = model_response.split('```json')[1].split('```')[0].strip()
                            elif '```' in model_response:
                                model_response = model_response.split('```')[1].split('```')[0].strip()
                            
# 解析JSON响应后，添加安全检查
                            # 清理响应：移除markdown代码块和额外内容
                            if '```json' in model_response:
                                model_response = model_response.split('```json')[1].split('```')[0].strip()
                            elif '```' in model_response:
                                model_response = model_response.split('```')[1].split('```')[0].strip()
                            # 移除可能的工具调用部分
                            if '{' in model_response and '}' in model_response:
                                # 提取第一个完整的JSON对象
                                start = model_response.index('{')
                                depth = 0
                                for j, char in enumerate(model_response[start:]):
                                    if char == '{': depth += 1
                                    elif char == '}': depth -= 1
                                    if depth == 0:
                                        model_response = model_response[start:start+j+1]
                                        break
                            
                            ai_decision = json.loads(model_response)

                            # 强制安全逻辑：如果预测值低于阈值，必须开启
                            if predictions.get('do_after_30min'):
                                predicted_do = predictions['do_after_30min']
                                threshold_min = ai_decision.get("threshold", {}).get("min", 5.0)
                                
                                if predicted_do < threshold_min and ai_decision.get("action") != "aerator_on":
                                    print(f"  [安全覆盖] 预测值{predicted_do:.2f}<阈值{threshold_min:.2f}，强制开启增氧机")
                                    ai_decision["action"] = "aerator_on"
                                    ai_decision["duration"] = 30  # 默认30分钟
                                    ai_decision["reasoning"]["safety_override"] = f"预测DO将降至{predicted_do:.2f}mg/L，低于阈值{threshold_min:.2f}mg/L，必须提前干预"
                            print(f"  [AI决策] {ai_decision.get('action', 'unknown')}")
                            print(f"  [小模型参考] {ai_decision.get('reasoning', {}).get('small_model_ref', 'N/A')}")
                        except json.JSONDecodeError:
                            print("  [警告] AI响应格式错误，使用规则决策")
                            ai_decision = self._fallback_rule_decision(current_do, predictions, memory, trigger_reason)
                        
                        # 构建决策结果
                        decision["risk"] = {
                            "level": ai_decision.get("risk_level", "UNKNOWN"),
                            "current_do": current_do,
                            "predict_do": predictions.get('do_after_30min'),
                            "reason": ai_decision.get("risk_reasoning", "")
                        }
                        
                        decision["threshold"] = ai_decision.get("threshold", {"min": 5.0, "max": 6.0})
                        decision["threshold"]["reasoning"] = ai_decision.get("threshold_reasoning", "")
                        
                        decision["control"] = {
                            "action": ai_decision.get("action", "keep_off"),
                            "duration": ai_decision.get("duration"),
                            "next_check": ai_decision.get("next_check", 30),
                            "reasoning": ai_decision.get("reasoning", {})
                        }
                        
                    else:
                        print("  [警告] MCP客户端未初始化，使用规则决策")
                        decision = self._fallback_rule_decision(current_do, predictions, memory, trigger_reason)
                        
                except Exception as e:
                    print(f"  [错误] 大模型调用失败: {e}")
                    decision = self._fallback_rule_decision(current_do, predictions, memory, trigger_reason)
            else:
                # 降级到规则决策
                decision = self._fallback_rule_decision(current_do, predictions, memory, trigger_reason)
            
            # 打印决策摘要
            print(f"  [4.1] 风险评估: {decision['risk']['level']}")
            print(f"       - 当前DO: {decision['risk']['current_do']:.1f}mg/L")
            print(f"       - 预测DO: {decision['risk']['predict_do']}")
            print(f"  [4.2] 动态阈值: {decision['threshold']['min']:.1f}-{decision['threshold']['max']:.1f}mg/L")
            print(f"       理由: {decision['threshold'].get('reasoning', 'N/A')}")
            print(f"  [4.3] 控制决策: {decision['control']['action']}")
            if decision['control'].get('duration'):
                print(f"       运行时长: {decision['control']['duration']}分钟")
            print(f"       下次检查: {decision['control']['next_check']}分钟后")
            
            self._log_stage("多层决策", decision, success=True)
            return decision
        
    def _format_history_trend(self, history_data: Dict) -> str:
            """格式化历史趋势数据"""
            if not history_data:
                return "无历史数据"
            
            trend_text = []
            # 只取关键指标
            key_metrics = ['溶解氧浓度', '水温', 'pH值']
            for metric in key_metrics:
                if metric in history_data:
                    values = history_data[metric]
                    if isinstance(values, str):
                        trend_text.append(f"- {metric}趋势: {values}")
            
            return "\n".join(trend_text) if trend_text else "无有效趋势数据"
        
    def _fallback_rule_decision(self, current_do, predictions, memory, trigger_reason):
            """降级的规则决策（当AI不可用时）"""
            # 保持原有的简单规则逻辑
            risk_assessment = self._assess_risk_level({"sensor": {"溶解氧浓度": current_do}}, predictions)
            threshold = self._calculate_dynamic_threshold({"sensor": {"溶解氧浓度": current_do}}, memory)
            control = self._make_control_decision(risk_assessment, threshold, predictions, memory, trigger_reason)
            
            return {
                "risk": risk_assessment,
                "threshold": threshold,
                "control": control
            }
    
    async def stage5_dynamic_parameter_calculation(
        self, decision: Dict, data: Dict, memory: Dict
    ) -> Dict:
        """阶段5：动态参数计算（大模型智能决策版）"""
        print("\n[Stage 5] 动态参数优化（AI智能计算）")
        print("-" * 40)
        
        optimized = decision.copy()
        
        # 准备基础数据
        do_change_rate = self._calculate_do_change_rate(data)
        print(f"  ✓ DO变化速率: {do_change_rate:.3f} mg/L/min")
        
        efficiency = memory.get("efficiency", 0.05)
        print(f"  ✓ 增氧效率: {efficiency:.3f} mg/L/min")
        
        # 只有需要开启增氧机时才计算duration
        if decision["control"]["action"] == "aerator_on":
            # 构建大模型计算duration的上下文
            current_do = float(data.get("sensor", {}).get("溶解氧浓度", 5.0))
            target_do = decision["threshold"]["min"] + 0.5
            gap = target_do - current_do
            water_temp = float(data.get("sensor", {}).get("水温", 25.0))
            
            duration_prompt = f"""
你是水产养殖专家，请基于以下数据计算增氧机最优运行时长：

【当前状态】
- 当前溶解氧: {current_do:.2f}mg/L
- 目标溶解氧: {target_do:.2f}mg/L（需提升{gap:.2f}mg/L）
- 历史增氧效率: {efficiency:.3f}mg/L/min
- DO自然下降速率: {do_change_rate:.3f}mg/L/min
- 水温: {water_temp:.1f}℃
- 风险等级: {decision["risk"]["level"]}

【历史经验】
- 最近6小时决策次数: {len(memory.get("recent_decisions", []))}
- 上次运行时长: {memory.get("last_duration", "无")}

【约束条件】
- 最短运行: 10分钟（避免频繁开关）
- 最长运行: 60分钟（避免过度增氧）
- 理论计算: {int(gap/efficiency) if efficiency > 0 else 30}分钟

请综合考虑水温影响、风险等级、历史效率，输出JSON：
{{
    "duration": 整数（分钟）,
    "duration_reasoning": "详细计算过程和考虑因素",
    "confidence": "high/medium/low"
}}

仅输出JSON，不要其他内容。
"""
            
            # 调用大模型计算duration
            if hasattr(self, 'mcp_client_instance') and self.mcp_client_instance:
                try:
                    print("  [调用AI计算duration...]")
                    duration_response = await self.mcp_client_instance.process_query(duration_prompt)
                    
                    # 解析响应
                    import json
                    if '```json' in duration_response:
                        duration_response = duration_response.split('```json')[1].split('```')[0].strip()
                    elif '```' in duration_response:
                        duration_response = duration_response.split('```')[1].split('```')[0].strip()
                    
                    duration_result = json.loads(duration_response)
                    optimized["control"]["duration"] = duration_result["duration"]
                    optimized["control"]["duration_reasoning"] = duration_result["duration_reasoning"]
                    
                    print(f"  ✓ AI计算Duration: {duration_result['duration']}分钟")
                    print(f"    理由: {duration_result['duration_reasoning'][:80]}...")
                    
                except Exception as e:
                    print(f"  ⚠ AI计算失败，使用默认值: {e}")
                    optimized["control"]["duration"] = max(10, min(60, int(gap/efficiency))) if efficiency > 0 else 30
            else:
                # 降级方案
                optimized["control"]["duration"] = max(10, min(60, int(gap/efficiency))) if efficiency > 0 else 30
        
        # 计算next_check（所有情况都需要）
        next_check_prompt = f"""
你是水产养殖专家，请基于以下数据计算下次检查的最优间隔：

【当前决策】
- 决策动作: {decision["control"]["action"]}
- 风险等级: {decision["risk"]["level"]}
- 当前DO: {float(data.get("sensor", {}).get("溶解氧浓度", 5.0)):.2f}mg/L
- 预测30分钟后: {data.get("predictions", {}).get("do_after_30min", "无")}mg/L
- 阈值范围: {decision["threshold"]["min"]:.1f}-{decision["threshold"]["max"]:.1f}mg/L

【历史模式】
- 最近6小时决策频率: {len(memory.get("recent_decisions", []))}次
- DO变化速率: {do_change_rate:.3f}mg/L/min
- 上次检查间隔: {decision["control"]["next_check"]}分钟

【决策原则】
- CRITICAL风险: 8-10分钟密集监控
- HIGH风险: 12-15分钟频繁检查
- MEDIUM风险: 20-25分钟常规检查
- LOW风险: 30-40分钟宽松监控
- 频繁调控（>5次/6小时）应缩短间隔

请输出JSON：
{{
    "next_check": 整数（分钟）,
    "next_check_reasoning": "基于风险、趋势、历史的综合考虑"
}}

仅输出JSON。
"""
        
        # 调用大模型计算next_check
        if hasattr(self, 'mcp_client_instance') and self.mcp_client_instance:
            try:
                print("  [调用AI计算next_check...]")
                check_response = await self.mcp_client_instance.process_query(next_check_prompt)
                
                # 解析响应
                import json
                if '```json' in check_response:
                    check_response = check_response.split('```json')[1].split('```')[0].strip()
                elif '```' in check_response:
                    check_response = check_response.split('```')[1].split('```')[0].strip()
                
                check_result = json.loads(check_response)
                optimized["control"]["next_check"] = check_result["next_check"]
                optimized["control"]["next_check_reasoning"] = check_result["next_check_reasoning"]
                
                print(f"  ✓ AI计算next_check: {check_result['next_check']}分钟")
                print(f"    理由: {check_result['next_check_reasoning'][:80]}...")
                
            except Exception as e:
                print(f"  ⚠ AI计算失败，使用规则: {e}")
                # 降级到原来的规则
                if decision["risk"]["level"] == "CRITICAL":
                    optimized["control"]["next_check"] = 10
                elif decision["risk"]["level"] == "HIGH":
                    optimized["control"]["next_check"] = 15
                else:
                    optimized["control"]["next_check"] = decision["control"]["next_check"]
        
        # 输出优化总结
        print("\n  [优化总结]")
        if decision["control"]["action"] == "aerator_on":
            print(f"    Duration: {decision['control'].get('duration', '无')} → {optimized['control'].get('duration', '无')}分钟")
        print(f"    Next Check: {decision['control']['next_check']} → {optimized['control']['next_check']}分钟")
        
        self._log_stage("参数优化", optimized, success=True)
        return optimized
    async def stage6_execute_control(self, params: Dict, data: Dict = None) -> Dict:
        """阶段6：执行控制"""
        print("\n[Stage 6] 执行控制层")
        print("-" * 40)
        
        result = {"status": "pending"}
        action = params["control"]["action"]
        
        if action == "aerator_on":
            from server import aerator_on
            response = await aerator_on()
            result["status"] = "executed"
            result["response"] = response
            result["duration"] = params["control"].get("duration")
            print(f"  ✓ 执行: 开启增氧机 {result['duration']}分钟")
        elif action == "keep_off":
            # keep_off意思是应该保持关闭，检查实际状态
            if data:
                device_status = data.get("device", {}).get("状态", "未知")
                if device_status == "开启":
                    # 增氧机开着但应该关闭，执行关闭
                    from server import aerator_off
                    await aerator_off()
                    result["status"] = "executed_off"
                    current_do = float(data.get("sensor", {}).get("溶解氧浓度", 0))
                    print(f"  ✓ 执行: 关闭增氧机（DO={current_do:.1f}mg/L超标，节能）")
                else:
                    result["status"] = "already_off"
                    print("  ✓ 执行: 增氧机已关闭，保持状态")
            else:
                result["status"] = "no_data"
                print("  ⚠ 执行: 无数据，跳过")
        elif action == "smart_wait":  # 智能等待 - 真正节能
            result["status"] = "smart_waiting"
            
            # 🔍 检查是否需要关闭增氧机以节能
            if data:  # 确保有数据
                current_do = float(data.get("sensor", {}).get("溶解氧浓度", 0))
                threshold_max = params.get("threshold", {}).get("max", 6.8)
                device_status = data.get("device", {}).get("状态", "未知")
                
                if current_do > threshold_max and device_status == "开启":
                    # ⚡ DO超标且增氧机还在开 → 关闭节能
                    from server import aerator_off
                    try:
                        off_response = await aerator_off()
                        result["aerator_action"] = "closed_for_saving"
                        result["off_response"] = off_response
                        print("  ✓ 执行: 智能等待 - 关闭增氧机节能")
                        print(f"    原因: DO({current_do:.1f}) > 上限({threshold_max:.1f})")
                    except Exception as e:
                        print(f"  ✗ 关闭失败: {e}")
                        result["aerator_action"] = "close_failed"
                else:
                    result["aerator_action"] = "keep_status"
                    print("  ✓ 执行: 智能等待 - 保持现状")
                    print(f"    当前DO: {current_do:.1f}, 上限: {threshold_max:.1f}")
            else:
                print("  ⚠ 执行: 智能等待模式（无数据，无法判断）")
            
            print(f"    理由: {params['control']['reasoning'].get('energy_saving', '节能优先')}")
        else:
            result["status"] = "unknown_action"
            print(f"  ⚠ 未知动作: {action}")
        
        result["timestamp"] = datetime.now().isoformat()
        self._log_stage("执行控制", result, success=True)
        return result
    
    async def stage7_schedule_management(self, params: Dict) -> Dict:
        """阶段7：调度管理（闭环关键）"""
        print("\n[Stage 7] 调度管理层")
        print("-" * 40)
        
        schedule = {
            "jobs": [],
            "next_trigger": None
        }
        
        # 这里应该调用闭环控制器
        # 注意：实际实现时需要传入controller实例
        
        if params["control"]["action"] == "aerator_on":
            duration = params["control"]["duration"]
            schedule["jobs"].append({
                "type": "aerator_off",
                "time": (datetime.now() + timedelta(minutes=duration)).isoformat()
            })
            print(f"  ✓ 已调度: {duration}分钟后关闭增氧机")
        
        next_check = params["control"]["next_check"]
        schedule["jobs"].append({
            "type": "next_check",
            "time": (datetime.now() + timedelta(minutes=next_check)).isoformat()
        })
        schedule["next_trigger"] = next_check
        print(f"  ✓ 已调度: {next_check}分钟后下次检查")
        
        self._log_stage("调度管理", schedule, success=True)
        return schedule
    
    async def stage8_memory_update(
        self, data: Dict, predictions: Dict, decision: Dict, execution: Dict
    ) -> Dict:
        """阶段8：记忆更新与效果评估"""
        print("\n[Stage 8] 记忆更新层")
        print("-" * 40)
        
        # 构建决策记录
        record = {
            "timestamp": datetime.now().isoformat(),
            "trigger_reason": decision.get("trigger_reason"),
            "action": decision["control"]["action"],
            "current_do": float(data.get("sensor", {}).get("溶解氧浓度", 0)),
            "predict_do": predictions.get("do_after_30min"),
            "threshold": decision["threshold"],
            "risk_level": decision["risk"]["level"],
            "duration": decision["control"].get("duration"),
            "next_check": decision["control"]["next_check"],
            "execution_status": execution.get("status"),
        }
        
        # 保存到短期记忆
        self.memory_manager.add_decision(record)
        print("  ✓ 已更新短期记忆")
        
        # 效果评估（关键！）
        evaluation = self._evaluate_decision_effect(record)
        record["evaluation"] = evaluation
        print(f"  ✓ 效果评估: {evaluation['summary']}")
        
        # 决定是否归档到长期记忆
        if evaluation["significance"] == "high":
            # TODO: 归档到案例库
            print("  ✓ 标记为重要案例，待归档")
        
        self._log_stage("记忆更新", record, success=True)
        return record
    
    # ========== 辅助方法 ==========
    
    def _assess_risk_level(self, data: Dict, predictions: Dict) -> Dict:
        """风险评估逻辑"""
        current_do = float(data.get("sensor", {}).get("溶解氧浓度", 5.0))
        predict_do = predictions.get("do_after_30min")
        
        assessment = {
            "current_do": current_do,
            "predict_do": predict_do,
            "level": "UNKNOWN"
        }
        
        # 分级标准
        if current_do < 4.0 or (predict_do and predict_do < 4.0):
            assessment["level"] = "CRITICAL"
            assessment["reason"] = "接近致死线"
        elif current_do < 4.5 or (predict_do and predict_do < 4.5):
            assessment["level"] = "HIGH"
            assessment["reason"] = "严重偏低"
        elif current_do < 5.0 or (predict_do and predict_do < 5.0):
            assessment["level"] = "MEDIUM"
            assessment["reason"] = "略低于安全线"
        else:
            assessment["level"] = "LOW"
            assessment["reason"] = "正常范围"
        
        return assessment
    
    def _calculate_dynamic_threshold(self, data: Dict, memory: Dict) -> Dict:
        """智能计算动态阈值"""
        base_min = 5.0
        base_max = 6.0
        
        # 考虑因素
        adjustments = []
        
        # 1. 养殖密度
        fish_count = data.get("fish_info", {}).get("数量", 45)
        density = fish_count / 1.2  # 水体1.2m³
        if density > 45:
            adjustment = 0.3
            base_min += adjustment
            base_max += adjustment
            adjustments.append(f"高密度(+{adjustment})")
        
        # 2. 水温
        water_temp = float(data.get("sensor", {}).get("水温", 25))
        if water_temp > 28:
            adjustment = 0.2
            base_min += adjustment
            base_max += adjustment
            adjustments.append(f"高温(+{adjustment})")
        
        # 3. 时段
        current_hour = datetime.now().hour
        if 8 <= current_hour <= 9 or 14 <= current_hour <= 15:
            adjustment = 0.2
            base_min += adjustment
            base_max += adjustment
            adjustments.append(f"喂食期(+{adjustment})")
        
        return {
            "min": round(base_min, 1),
            "max": round(base_max, 1),
            "reasoning": f"基础5.0-6.0 + {', '.join(adjustments) if adjustments else '无调整'}",
            "valid_until": (datetime.now() + timedelta(hours=6)).isoformat()
        }
    
    def _make_control_decision(
        self, risk: Dict, threshold: Dict, predictions: Dict, memory: Dict, trigger: str
    ) -> Dict:
        """做出控制决策"""
        current_do = risk["current_do"]
        predict_do = risk["predict_do"]
        
        decision = {
            "action": "keep_off",
            "duration": None,
            "next_check": 30,
            "reasoning": {}
        }
        
        # 决策逻辑
        if risk["level"] == "CRITICAL":
            decision["action"] = "aerator_on"
            decision["duration"] = 45
            decision["next_check"] = 10
            decision["reasoning"]["why"] = "危急风险，立即增氧"
        elif risk["level"] == "HIGH":
            if current_do < threshold["min"]:
                decision["action"] = "aerator_on"
                decision["duration"] = 30
                decision["next_check"] = 15
                decision["reasoning"]["why"] = f"当前{current_do:.1f}低于阈值{threshold['min']}"
            elif predict_do and predict_do < threshold["min"]:
                # 智能判断：不是立即开启
                time_to_threshold = self._estimate_time_to_threshold(
                    current_do, threshold["min"], memory
                )
                if time_to_threshold < 15:
                    decision["action"] = "aerator_on"
                    decision["duration"] = 25
                    decision["reasoning"]["why"] = f"预测{time_to_threshold}分钟后低于阈值"
                else:
                    decision["next_check"] = 15
                    decision["reasoning"]["why"] = "预测值偏低但还有时间，15分钟后复查"
        
        # 体现小模型预测的影响
        if predictions.get("do_after_30min"):
            decision["reasoning"]["small_model_ref"] = (
                f"参考预测：30分钟后{predict_do:.1f}mg/L"
            )
        
        return decision
    
    def _calculate_do_change_rate(self, data: Dict) -> float:
        """计算DO变化速率"""
        history = data.get("history", {})
        if not history:
            return -0.05  # 默认下降速率
        
        # TODO: 从历史数据拟合
        return -0.05
    
    def _calculate_aeration_efficiency(self, decisions: List) -> float:
        """计算增氧效率"""
        if not decisions:
            return 0.05  # 默认值
        
        # TODO: 从历史记录学习
        return 0.06
    
    def _get_correction_factors(self, data: Dict, risk: Dict) -> Dict:
        """获取修正系数"""
        factors = {"total": 1.0}
        
        # 水温修正
        water_temp = float(data.get("sensor", {}).get("水温", 25))
        if water_temp > 28:
            factors["temp"] = 1.2  # 高温效率降低
        elif water_temp < 20:
            factors["temp"] = 0.9  # 低温效率提高
        else:
            factors["temp"] = 1.0
        
        # 风险修正
        if risk["level"] == "CRITICAL":
            factors["risk"] = 1.3
        elif risk["level"] == "HIGH":
            factors["risk"] = 1.1
        else:
            factors["risk"] = 1.0
        
        factors["total"] = factors.get("temp", 1.0) * factors.get("risk", 1.0)
        return factors
    
    def _estimate_time_to_threshold(self, current: float, threshold: float, memory: Dict) -> int:
        """估算到达阈值的时间"""
        rate = abs(memory.get("do_change_rate", -0.05))
        if rate > 0:
            return int((current - threshold) / rate)
        return 30
    
    def _analyze_decision_patterns(self, decisions: List) -> Dict:
        """分析决策模式"""
        if not decisions:
            return {"pattern": "no_data"}
        
        # TODO: 实现模式分析
        return {
            "frequency": f"{len(decisions)} decisions in 6 hours",
            "dominant_action": "aerator_on" if len(decisions) > 3 else "monitoring"
        }
    
    def _evaluate_decision_effect(self, record: Dict) -> Dict:
        """评估决策效果"""
        evaluation = {
            "summary": "待评估",
            "significance": "normal"
        }
        
        # 判断重要性
        if record["risk_level"] == "CRITICAL":
            evaluation["significance"] = "high"
            evaluation["summary"] = "危机处理决策"
        elif record["action"] == "aerator_on" and record.get("duration", 0) > 40:
            evaluation["significance"] = "high"
            evaluation["summary"] = "长时间增氧决策"
        
        return evaluation
    
    def _log_stage(self, stage_name: str, data: Any, success: bool):
        """记录阶段信息"""
        self.pipeline_log.append({
            "stage": stage_name,
            "timestamp": datetime.now().isoformat(),
            "success": success,
            "duration_ms": int((datetime.now() - self.start_time).total_seconds() * 1000)
        })
    
    def _generate_pipeline_report(self) -> Dict:
        """生成Pipeline执行报告"""
        return {
            "total_stages": len(self.pipeline_log),
            "success_rate": sum(1 for log in self.pipeline_log if log["success"]) / len(self.pipeline_log),
            "total_time_ms": self.pipeline_log[-1]["duration_ms"] if self.pipeline_log else 0,
            "stages": self.pipeline_log
        }

print("✅ Pipeline V2 创建完成 - 8阶段智能决策系统")