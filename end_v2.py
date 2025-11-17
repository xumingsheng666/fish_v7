# 第一步：先设置CUDA环境变量，必须在所有导入之前！
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # 仅可见GPU 7
import torch

import asyncio
import os
import json
import time
from datetime import datetime, timedelta
import base64
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
from client import init_mcp_client  # 新增：第二个模型客户端初始化
from data_fetch.sensor import fetch_sensor_data, fetch_sensor_history_data,fetch_sensor_history_data_30mins
from data_fetch.predictRDO import fetch_rdo_predict_data
from data_fetch.device import fetch_device_data,fetch_freq_adjust_records,fetch_status_adjust_records
from data_fetch.weather import fetch_weather_data
from data_fetch.image_capture import capture_image
from data_fetch.image_process_anomaly import process_image
from data_fetch.image_process_quantity import predict_fish_quantity
from utils import format_context, save_case_to_json
from retrive.utils import data_to_natural_language,data_to_natural_language_do,build_analysis_context,build_save_context
from retrive.case_library import CaseLibrary
from memory_manager import MemoryManager
from decision_pipeline_v2 import DecisionPipelineV2
from dynamic_threshold_generator import DynamicThresholdGenerator
from closed_loop_controller import ClosedLoopController
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.date import DateTrigger
from server import aerator_off

# 初始化FastAPI应用
app = FastAPI()

# 全局配置 - 溶解氧目标范围
TARGET_DO_RANGE = {
    "min": 6.0,
    "max": 7.0
}

# 全局状态变量
global_state = {
    "last_check_time": None,          # 上次检查时间
    "next_check_time": None,          # 下次检查时间
    "aerator_status": "off",          # 增氧机状态：on/off
    "aerator_timer": None,            # 增氧机定时关闭任务ID
    "windows": 25,                    # 预测模型所需数据窗口（分钟）
    "dynamic_threshold": TARGET_DO_RANGE  # 动态溶解氧阈值
}

# 添加CORS中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 全局变量
tool_msg = ""
mcp_client_instance = None  # 第一个大模型客户端（决策用）
second_mcp_client_instance = None  # 第二个大模型客户端（JSON格式化用）
scheduler = AsyncIOScheduler()  # 定时任务调度器
memory_manager = MemoryManager()  # 记忆管理器实例

# 新增：高级功能模块
enhanced_pipeline = None  # 8阶段Pipeline
threshold_generator = DynamicThresholdGenerator()  # 动态阈值生成器
loop_controller = ClosedLoopController()  # 增强闭环控制器
CASE_DIR = "cases/aquaculture_cases"
os.makedirs(CASE_DIR, exist_ok=True)

# 请求体模型
class DescriptionRequest(BaseModel):
    description: str

# 路由处理
@app.get("/")
async def read_root():
    return FileResponse("static/index.html")

@app.get("/system-state")
async def get_system_state():
    """获取系统当前状态（调试用）"""
    return {
        "溶解氧目标范围": global_state["dynamic_threshold"],
        "增氧机状态": global_state["aerator_status"],
        "上次检查时间": global_state["last_check_time"],
        "下次检查时间": global_state["next_check_time"],
        "数据窗口需求": f"{global_state['windows']}分钟"
    }

@app.post("/trigger-tool/")
async def trigger_tool(request: DescriptionRequest):
    print(f"收到请求: {request.description}")
    if mcp_client_instance is None:
        raise HTTPException(status_code=500, detail="MCP Client 未初始化")

    try:
        result = await mcp_client_instance.process_query(request.description)
        return {"tool_response": result}
    except Exception as e:
        print(f"触发工具调用时发生错误: {str(e)}")
        raise HTTPException(status_code=500, detail=f"调用工具失败: {str(e)}")

async def query_first_model(image_base64, context, current_do, predict_do):
    """第一个大模型：负责决策和工具调用"""
    try:
        response = await mcp_client_instance.session.list_tools()
        available_tools = [{
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema
            }
        } for tool in response.tools]
    except Exception as e:
        print(f"❌ 获取工具失败: {str(e)}")
        return None, None
    
    # 系统提示 - 强调决策逻辑
    system_content = f"""
    您是水产养殖增氧控制专家，需维持溶解氧在{global_state['dynamic_threshold']['min']}~{global_state['dynamic_threshold']['max']}mg/L。
    核心任务：根据当前溶解氧值、30分钟后预测值，结合鱼类信息、环境数据等综合因素，判断是否开启增氧机及下次检查间隔，在保证养殖安全的前提下优先考虑节能。

    决策逻辑：
    1. 若当前溶解氧在目标范围内，且预测30分钟后仍在目标范围内：
       - 输出下次检查间隔（10-30分钟，整数）
       - 示例："当前溶解氧稳定，无需开启增氧机，建议20分钟后再次检查"
    
    2. 若当前溶解氧在目标范围内，但预测30分钟后将低于下限：
       - 计算预测值与下限的差值：若差值较小，且鱼类处于低耗氧状态（如夜间、幼鱼阶段），可延迟检查
       - 若差值较大或鱼类处于高耗氧状态（如白天摄食期、成鱼），则需提前准备开启增氧机
       - 示例："预测30分钟后溶解氧略低于阈值，但当前状态稳定，建议15分钟后再次检查"
    
    3. 若预测30分钟后将显著低于下限（如≤4.5mg/L）：
       - 需开启增氧机，同时指定开启时长（X分钟，确保溶解氧回升至安全范围）
       - 示例："预测溶解氧将显著低于阈值，建议开启增氧机X分钟，运行结束后30分钟再次检查"
    
    4. 若当前已在目标范围外且预测继续恶化：
       - 立即开启增氧机，明确开启时长和下次检查时间
       - 示例："当前溶解氧已偏低且持续下降，需立即开启增氧机20分钟，运行结束后30分钟再次检查"

    特别注意：
    - 鱼类种类、数量、生长阶段对耗氧量影响显著，需重点参考
    - 鲤鱼成鱼在水温25℃左右时耗氧量中等，可适当放宽检查间隔
    - 仅在必要时开启增氧机，通过优化检查频率实现节能
    - 输出应包含：是否开启增氧机、开启时长（如需要）、下次检查间隔，语言自然但信息明确。
    """
    
    user_content = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_base64}"},
        },
        {
           "type": "text",
            "text": f"""
            当前溶解氧：{current_do}mg/L，30分钟后预测值：{predict_do}mg/L
            目标范围：{global_state['dynamic_threshold']['min']}~{global_state['dynamic_threshold']['max']}mg/L
            请根据以上数据、环境信息{context}以及鱼类的种类、数量等详细情况，综合给出增氧机操作建议和下次检查时间。
            特别考虑：当前溶解氧处于安全范围，预测值仅略低于阈值时，优先选择适当缩短检查间隔而非立即开启增氧机。
            """
        },
    ]
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_content}]},
        {"role": "user", "content": user_content}
    ]
    
    completion = mcp_client_instance.client.chat.completions.create(
        model=mcp_client_instance.model,
        messages=messages,
        tools=available_tools,
        # max_tokens=1000
    )
    print("[INFO] 第一次模型调用返回：",completion)
    content = completion.choices[0]
    return content

async def query_second_model(first_model_response):
    """第二个大模型：专门将第一个模型的回复格式化为JSON"""
    if second_mcp_client_instance is None:
        print("[ERROR] 第二个大模型客户端未初始化")
        return None
    
    # 系统提示 - 明确JSON格式化要求
    system_content = """
    您是一个格式转换专家，负责将水产养殖增氧机控制建议转换为标准JSON格式。
    请严格按照以下结构输出，仅包含必要字段，值为null表示无此信息：
    {
        "need_aerator": true/false,  // 是否需要开启增氧机
        "duration": int,             // 增氧机开启时长（分钟），不需要时为null
        "next_check_interval": int,  // 下次检查间隔（分钟）
        "reason": "字符串"           // 决策原因简述
    }
    
    输出必须是纯净的JSON，不包含任何解释、注释或额外文本，确保可直接解析。
    """
    
    # 构建提示信息
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_content}]},
        {"role": "user", "content": [{"type": "text", "text": f"请将以下内容转换为JSON：{first_model_response}"}]}
    ]
    
    try:
        completion = second_mcp_client_instance.client.chat.completions.create(
            model=second_mcp_client_instance.model,
            messages=messages,
            response_format={"type": "json_object"},  # 强制返回JSON
            # max_tokens=500
        )
        
        # 清理并解析JSON
        json_str = completion.choices[0].message.content.strip()
        # 移除可能的代码块标记
        if json_str.startswith('```json'):
            json_str = json_str[7:-3].strip()
        
        return json.loads(json_str)
    except Exception as e:
        print(f"[ERROR] 第二个大模型格式化失败: {str(e)}")
        print(f"[原始响应] {completion.choices[0].message.content}")
        return None

async def set_aerator_timer(duration, next_check_interval=None):
    """设置增氧机定时关闭任务"""
    global global_state
    
    # 取消现有定时器
    if global_state["aerator_timer"]:
        scheduler.remove_job(global_state["aerator_timer"])
    
    # 计算关闭时间
    stop_time = datetime.now() + timedelta(minutes=duration)
    job_id = f"aerator_stop_{int(time.time())}"
    
    # 创建定时关闭任务
    def stop_aerator_job():
        """关闭增氧机的回调函数"""
        global global_state
        asyncio.run(aerator_off())  # 适用于Python 3.7+ 调用设备控制接口
        global_state["aerator_status"] = "off"
        print(f"[自动关闭] 增氧机已运行{duration}分钟，自动关闭")
        # 计算并记录增氧效率
        if hasattr(memory_manager.short_term_memory, 'last_aerator_start'):
            start_info = memory_manager.short_term_memory.get('last_aerator_start', {})
            if start_info and 'do_before' in start_info:
                # 这里需要获取当前DO值来计算效率
                # efficiency = (current_do - start_info['do_before']) / duration
                pass  # TODO: 获取当前DO并计算效率

        
        # 安排windows分钟后的下一次检查
        check_interval = next_check_interval if next_check_interval else global_state["windows"]
        next_check_time = datetime.now() + timedelta(minutes=check_interval)
        scheduler.add_job(
            dynamic_monitoring_task,
            trigger=DateTrigger(run_date=next_check_time),
            id=f"next_check_{int(time.time())}"
        )
        global_state["next_check_time"] = next_check_time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[调度计划] {check_interval}分钟后再次检查")
    
    # 添加定时任务
    scheduler.add_job(
        stop_aerator_job,
        trigger=DateTrigger(run_date=stop_time),
        id=job_id
    )
    
    global_state["aerator_timer"] = job_id
    global_state["aerator_status"] = "on"
    print(f"[定时任务] 增氧机将运行{duration}分钟，于{stop_time.strftime('%H:%M:%S')}自动关闭")

async def dynamic_monitoring_task():
    """动态监控任务：根据当前状态调整下次检查时间"""
    global global_state
    print(f"\n{'='*60}")
    print(f"[动态监控任务] 开始执行 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 1. 获取实时数据
        weather_data = await fetch_weather_data()
        if not weather_data:
            weather_data = {"天气": "未知", "温度": "20"}  # 默认值
        sensor_data = await fetch_sensor_data()
        current_do = sensor_data.get("溶解氧浓度", 0)  # 当前溶解氧值
        # sensor_history_data = await fetch_sensor_history_data()
        sensor_history_data = await fetch_sensor_history_data_30mins()
        device_data = await fetch_device_data()
        status_records = await fetch_status_adjust_records()
        global_state["aerator_status"] = device_data.get("增氧机状态", "off")
        
        print("device_data",device_data)
        status = 0
        # 2. 获取溶解氧预测数据（30分钟后），只有增氧机关闭时预测才有效，预测模型预测的是增氧机关闭状态下溶解氧的变化
        if device_data['状态']  =='开启':
            status=1
        print("当前status为:",status)
        predict_rdo_raw = await fetch_rdo_predict_data()
        predict_do = None
        if predict_rdo_raw and "predictions" in predict_rdo_raw:
            predict_do = predict_rdo_raw["predictions"]
        
        # 3. 处理图像数据
        image_base64, image_file = await capture_image(0)
        if image_base64 is None:
            print("[WARNING] 图像获取失败，使用空白图片替代")
            from io import BytesIO
            from PIL import Image
            blank_image = Image.new('RGB', (10, 10), color='white')
            buffered = BytesIO()
            blank_image.save(buffered, format="PNG")
            image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        # 4. 构建上下文
        fish_info_data = {"种类": "鲤鱼", "数量": 45}
        raw_content={
            "weather_data": weather_data,
            "fish_info_data": fish_info_data,
            "sensor_data": sensor_data,
            "sensor_history_data":sensor_history_data,
            "predict_rdo": predict_rdo_raw,
            "device_data": device_data,
            "status_records":status_records,
            "dynamic_threshold_max":global_state['dynamic_threshold']['max'],
            "dynamic_threshold_min":global_state['dynamic_threshold']['min'],
        }
        text_context = data_to_natural_language(raw_content)
        print("text_context",text_context)
        save_context = build_save_context(raw_content)
        
        
        # 5. 调用第一个大模型决策
        if mcp_client_instance is None:
            print("[ERROR] 第一个大模型客户端未初始化，跳过本次检查")
            return
        
        print(f"[决策依据] 当前溶解氧：{current_do}mg/L，预测30分钟后：{predict_do}mg/L")
        first_model_result = await query_first_model(
            image_base64, text_context, current_do, predict_do
        )
        
        if not first_model_result:
            print("[ERROR] 第一个大模型未返回有效结果")
            return
        
        first_model_response = first_model_result.message.content
        print(f"[第一个大模型响应] {first_model_response}")
        
        # 处理工具调用
        if first_model_result.finish_reason == "tool_calls" and first_model_result.message.tool_calls is not None:
            for tool_call in first_model_result.message.tool_calls:
                tool_name = tool_call.function.name
                tool_result = await mcp_client_instance.session.call_tool(tool_name)
                tool_result_text = tool_result.content[0].text
                print(f"[INFO] 工具 {tool_name} 执行成功：{tool_result_text}")

        # 6. 调用第二个大模型进行JSON格式化
        formatted_result = await query_second_model(first_model_response)
        if not formatted_result:
            print("[ERROR] 第二个大模型格式化失败，使用默认策略")
            # 设置默认策略以防格式化失败
            formatted_result = {
                "need_aerator": False,
                "duration": None,
                "next_check_interval": 30,
                "reason": "格式化失败，采用默认间隔"
            }
        
        print(f"[格式化结果] {json.dumps(formatted_result, ensure_ascii=False)}")
        
        # 7. 根据格式化结果执行操作
        # 处理增氧机控制
        if formatted_result["need_aerator"] and formatted_result["duration"]:
            await set_aerator_timer(
                formatted_result["duration"],
                formatted_result.get("next_check_interval")
            )
        else:
            # 安排下次检查
            next_check_interval = formatted_result["next_check_interval"] or 30  # 默认30分钟
            next_check_time = datetime.now() + timedelta(minutes=next_check_interval)
            scheduler.add_job(
                dynamic_monitoring_task,
                trigger=DateTrigger(run_date=next_check_time),
                id=f"next_check_{int(time.time())}"
            )
            global_state["next_check_time"] = next_check_time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"[调度计划] 下次检查时间：{global_state['next_check_time']}")
        
        # 8. 保存案例数据
        global_state["last_check_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_case = {
                    "imagefile":image_file,
                    'raw_data': raw_content,  # 原始数据（可选，便于回溯）
                    'natural_language': save_context,
                    'llm_answer': first_model_response,
                    'llm_json_answer':formatted_result,
                    'timestamp': datetime.now().strftime("%Y/%m/%d %H:%M:%S")
                }
        case_lib = CaseLibrary(db_path="/mnt/nvme_data/fish_project/cases/control_cases/cases.json")
        case_lib.save_case(new_case)
        
        # 记录到短期记忆
        memory_record = {
            "action": "aerator_on" if formatted_result.get("need_aerator") else "keep_off",
            "current_do": current_do,
            "predict_do": predict_do,
            "duration": formatted_result.get("duration"),
            "next_check": formatted_result.get("next_check_interval"),
            "threshold": global_state["dynamic_threshold"],
            "reason": formatted_result.get("reason", ""),
            "context": {
                "water_temp": sensor_data.get("水温"),
                "ph": sensor_data.get("pH值"),
                "weather": weather_data.get("天气"),
                "fish_count": fish_info_data.get("数量")
            }
        }
        memory_manager.add_decision(memory_record)
        
        # 如果开启了增氧机，记录开始状态（用于后续计算效率）
        if formatted_result.get("need_aerator") and formatted_result.get("duration"):
            memory_manager.short_term_memory["last_aerator_start"] = {
                "time": datetime.now().isoformat(),
                "do_before": current_do,
                "duration": formatted_result.get("duration")
            }
        
        print(f"[任务完成] 上次检查时间：{global_state['last_check_time']}")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"[ERROR] 动态监控任务出错: {str(e)}")
        # 出错时默认30分钟后重试
        next_check_time = datetime.now() + timedelta(minutes=30)
        scheduler.add_job(
            dynamic_monitoring_task,
            trigger=DateTrigger(run_date=next_check_time),
            id=f"error_retry_{int(time.time())}"
        )
        global_state["next_check_time"] = next_check_time.strftime("%Y-%m-%d %H:%M:%S")
        

async def dynamic_monitoring_task_v2():
    """升级版动态监控任务：使用Pipeline架构"""
    global global_state
    print(f"\n{'='*60}")
    print(f"[Pipeline监控] 启动 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    try:
        # 初始化Pipeline
        from decision_pipeline import DecisionPipeline
        pipeline = DecisionPipeline(memory_manager)
        
        # ============ 阶段1: 数据采集 ============
        fetch_functions = {
            "weather_data": fetch_weather_data,
            "sensor_data": fetch_sensor_data,
            "sensor_history": fetch_sensor_history_data_30mins,
            "device_data": fetch_device_data,
            "status_records": fetch_status_adjust_records,
            "predict_rdo_raw": fetch_rdo_predict_data,
        }
        
        stage1_data = await pipeline.stage1_data_collection(fetch_functions)
        
        # 处理图像
        image_base64, image_file = await capture_image(0)
        if image_base64 is None:
            from io import BytesIO
            from PIL import Image
            blank_image = Image.new('RGB', (10, 10), color='white')
            buffered = BytesIO()
            blank_image.save(buffered, format="PNG")
            image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        
        stage1_data['image_base64'] = image_base64
        stage1_data['image_file'] = image_file
        stage1_data['fish_info_data'] = {"种类": "鲤鱼", "数量": 45}
        stage1_data['threshold'] = global_state["dynamic_threshold"]
        
        # ============ 阶段2: 小模型预测 ============
        predictions = await pipeline.stage2_small_model_prediction(stage1_data)
        
        # ============ 阶段3: 记忆检索 ============
        memory_context = await pipeline.stage3_memory_retrieval(stage1_data)
        
        # ============ 阶段4: 多层决策 ============
        decision_result = await pipeline.stage4_multi_level_decision(
            stage1_data, predictions, memory_context
        )
        
        # ============ 阶段5: 动态参数计算 ============
        final_decision = await pipeline.stage5_dynamic_parameter_calculation(
            decision_result, memory_context
        )
        
        # ============ 阶段6: 执行控制 ============
        print(f"\n[Pipeline-Stage6] 执行控制...")
        decision_data = final_decision.get('decision', {})
        # 获取真正的decision（在decision_data['decision']['decision']）
        if 'decision' in decision_data:
            decision = decision_data['decision'].get('decision', {})
        else:
            decision = decision_data
        
        if decision.get('action') == 'aerator_on' and decision['duration']:
            # 开启增氧机
            print(f"  → 开启增氧机 {decision['duration']} 分钟")
            await set_aerator_timer(decision['duration'], decision['next_check'])
        else:
            # ============ 阶段7: 调度下次检查 ============
            print(f"\n[Pipeline-Stage7] 调度管理...")
            next_check_time = datetime.now() + timedelta(minutes=decision['next_check'])
            scheduler.add_job(
                dynamic_monitoring_task_v2,  # 使用新版本
                trigger=DateTrigger(run_date=next_check_time),
                id=f"next_check_{int(time.time())}"
            )
            global_state["next_check_time"] = next_check_time.strftime("%Y-%m-%d %H:%M:%S")
            print(f"  → 下次检查: {global_state['next_check_time']}")
        
        # ============ 阶段8: 记忆更新 ============
        print(f"\n[Pipeline-Stage8] 记忆更新...")
        memory_record = {
            "action": decision['action'],
            "current_do": float(stage1_data.get('sensor_data', {}).get('溶解氧浓度', 0)),
            "predict_do": predictions.get('do_after_30min'),
            "duration": decision.get('duration'),
            "next_check": decision.get('next_check'),
            "threshold": global_state["dynamic_threshold"],
            "reasoning": decision.get('reasoning', ''),
            "pipeline_summary": pipeline.get_pipeline_summary()
        }
        memory_manager.add_decision(memory_record)
        
        # 保存完整案例
        new_case = {
            "imagefile": image_file,
            "pipeline_stages": pipeline.get_pipeline_summary(),
            "decision": decision,
            "timestamp": datetime.now().strftime("%Y/%m/%d %H:%M:%S")
        }
        
        case_lib = CaseLibrary(db_path="/mnt/nvme_data/fish_project/cases/pipeline_cases/cases.json")
        case_lib.save_case(new_case)
        
        print(f"\n{'='*60}")
        print(f"[Pipeline完成] 执行了{len(pipeline.stages_record)}个阶段")
        print(f"决策: {decision['action']} | 理由: {decision['reasoning']}")
        print("="*60)
        
    except Exception as e:
        print(f"[ERROR] Pipeline执行出错: {str(e)}")
        import traceback
        traceback.print_exc()
        # 出错时默认30分钟后重试
        next_check_time = datetime.now() + timedelta(minutes=30)
        scheduler.add_job(
            dynamic_monitoring_task_v2,
            trigger=DateTrigger(run_date=next_check_time),
            id=f"error_retry_{int(time.time())}"
        )



async def dynamic_monitoring_task_v3(trigger_reason="manual"):
    '''使用新模块的增强版监控任务'''
    global global_state, enhanced_pipeline
    print(f"\n{'='*60}")
    print(f"[增强Pipeline V3] 启动 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    try:
        # 使用新的8阶段Pipeline
        result = await enhanced_pipeline.execute_full_pipeline(
            trigger_reason="scheduled_check"
        )
        
        # 提取决策
        decision = result["decision"]["control"]
        
        # 使用增强闭环控制器
        if decision["action"] == "aerator_on":
            await loop_controller.schedule_aerator_off(
                duration_minutes=decision["duration"],
                callback_func=lambda reason: dynamic_monitoring_task_v3()
            )
        
        await loop_controller.schedule_next_check(
            minutes_later=decision["next_check"],
            decision_func=dynamic_monitoring_task_v3
        )
        
        print(f"[增强Pipeline] 完成 - 决策: {decision['action']}")
        
    except Exception as e:
        print(f"[ERROR] 增强Pipeline出错: {e}")
        # 降级到v2
        await dynamic_monitoring_task_v2()

async def generate_do_threshold():
    """
    调用单独大模型，生成当日鲤鱼养殖最佳溶解氧阈值（min/max），并更新全局变量
    """
    global GLOBAL_DO_THRESHOLD
    print(f"\n{'='*60}")
    print(f"[阈值生成任务] 开始执行 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 1. 获取生成阈值所需的多源数据
    try:
        fish_quantity = 45  # 实际项目中替换为predict_fish_quantity的结果
        fish_info_data = {"种类": "鲤鱼", "数量": fish_quantity, "生长阶段": "成鱼"}
        weather_data = await fetch_weather_data()
        if not weather_data:
            weather_data = {"天气": "未知", "温度": "20"}  # 默认值
        sensor_data = await fetch_sensor_data()  # 含当前水温、pH等
        sensor_history_data = await fetch_sensor_history_data() #6h，间隔30mins，可调节api
        device_data = await fetch_device_data()  # 含增氧机状态
        
        # 3. 处理图像数据
        image_base64, image_file = await capture_image(1)
        if image_base64 is None:
            print("[WARNING] 图像获取失败，使用空白图片替代")
            from io import BytesIO
            from PIL import Image
            blank_image = Image.new('RGB', (10, 10), color='white')
            buffered = BytesIO()
            blank_image.save(buffered, format="PNG")
            image_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        

        raw_content = {
            "weather_data": weather_data,
            "fish_info_data": fish_info_data,
            "sensor_data": sensor_data,
            "sensor_history_data":sensor_history_data,
            "device_data": device_data,
        }
        
        text_context = build_analysis_context(raw_content)
        save_context = build_save_context(raw_content)

        print(f"[阈值生成任务] 大模型输入上下文：\n{text_context}")
    except Exception as e:
        print(f"[阈值生成任务] 获取数据失败：{str(e)}，使用默认阈值")
        return

    # 3. 调用大模型生成阈值
    try:
        if mcp_client_instance is None:
            print("[阈值生成任务] MCP客户端未初始化，无法调用大模型")
            return
        
         # 系统提示 - 明确JSON格式化要求
        system_content = """
            你是一位资深水产养殖专家，专注于鲤鱼养殖的水质管理，尤其擅长溶解氧阈值计算。
            你的任务是根据提供的所有信息（包括文本数据和图片），精准计算鲤鱼最适宜的溶解氧范围。
            请严格遵循知识库中的专业规则，同时结合实时数据和图片中的鱼类状态进行综合判断。
            仅输出符合格式要求的JSON，不添加任何额外解释或文字。
        """

        system_content = """
        您是一位资深水产养殖专家，专注于**室内循环水鲤鱼养殖**的溶解氧阈值智能计算。

        ## 核心计算原则

        ### 1. 室内养殖特殊性（无光合作用）
        - **完全依赖增氧设备**：无自然氧气补充，阈值设定必须保守
        - **环境可控但设备依赖**：水温稳定但设备故障风险直接影响生存
        - **密度效应显著**：封闭环境中鱼类耗氧集中

        ### 2. 多因素智能权衡（按优先级排序）

        **第一优先级 - 安全生存（必须保证）**
        - 图像观察：如有浮头、聚集等缺氧行为，立即提高阈值
        - 设备状态：如增氧机效率下降或故障，提高安全余量
        - 致死风险：绝对避免接近3.0mg/L致死线

        **第二优先级 - 关键水质指标**
        - ORP<150mV：水质恶化，需提高阈值0.3-0.5mg/L
        - 氨氮>0.2mg/L：毒性风险，需提高阈值0.2-0.3mg/L  
        - pH异常(<6.5或>8.5)：影响溶氧利用，需调整0.2-0.3mg/L

        **第三优先级 - 主要影响因素**
        - 水温：>28℃时每升高1℃需提高0.1-0.2mg/L
        - 密度：>45尾/m³时需显著提高阈值
        - 喂食时段：喂食后2小时内需适当提高

        **第四优先级 - 次要调整因素**
        - 季节时段：夏季夜间、冬季白天等模式调整
        - 室内环境：湿度>85%时微调
        - 历史趋势：基于数据波动情况调整

        ### 3. 冲突处理逻辑
        - **安全vs节能**：永远优先安全，宁可能耗稍高
        - **数据矛盾**：传感器数据与图像观察冲突时，相信图像
        - **模糊边界**：处于临界值时采取保守策略
        - **趋势预判**：基于历史数据预测未来1-2小时需求

        ### 4. 阈值边界控制
        - **绝对下限**：min≥4.0mg/L（预留1.0mg/L安全余量）
        - **绝对上限**：max≤8.0mg/L（避免过饱和风险）
        - **合理宽度**：0.8-1.5mg/L（平衡调控频率与稳定性）
        - **渐变调整**：单次调整幅度≤0.5mg/L

        ## 输出要求

        请返回标准JSON格式：
        {
            "min": 5.2,    // 溶氧下限，1位小数，必须在4.0-7.0之间
            "max": 6.5,    // 溶氧上限，1位小数，必须在5.0-8.0之间  
            "reason": "详细分析说明，必须包含：1)关键影响因素识别 2)优先级判断依据 3)安全余量考量 4)趋势预判逻辑"
        }

        注意：min必须小于max，且max-min≥0.8mg/L
        """

        user_content = [
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_base64}"},
        },
        {
           "type": "text",
            "text": text_context
        },
        ]
        
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_content}]},
            {"role": "user", "content": user_content}
        ]
        
        # 调用大模型
        response = mcp_client_instance.client.chat.completions.create(
            model=mcp_client_instance.model,
            messages=messages,
            response_format={"type": "json_object"},  # 强制JSON输出
            # max_tokens=200
        )
        
        print("response",response)
        new_case = {
                    "imagefile":image_file,
                    'raw_data': raw_content,  # 原始数据（可选，便于回溯）
                    'natural_language': save_context,
                    'llm_answer': json.loads(response.choices[0].message.content.strip()),
                    'timestamp': datetime.now().strftime("%Y/%m/%d %H:%M:%S")
                }
        case_lib = CaseLibrary(db_path="/mnt/nvme_data/fish_project/cases/reality_do_cases/cases.json")
        case_lib.save_case(new_case)
        # 4. 解析大模型响应，更新全局阈值
        threshold_json = json.loads(response.choices[0].message.content.strip())
        # 验证JSON格式
        if all(key in threshold_json for key in ["min", "max"]) and isinstance(threshold_json["min"], (int, float)) and isinstance(threshold_json["max"], (int, float)):
            new_min = round(threshold_json["min"], 1)  # 保留1位小数
            new_max = round(threshold_json["max"], 1)
            # 合理性校验（鲤鱼DO通常3~10mg/L）
            if new_min < new_max and new_min >= 3.0 and new_max <= 10.0:
                GLOBAL_DO_THRESHOLD = {
                    "min": new_min,
                    "max": new_max,
                    "last_updated": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                global_state["dynamic_threshold"] = GLOBAL_DO_THRESHOLD
                print(f"[阈值生成任务] 成功更新全局阈值：min={new_min} mg/L, max={new_max} mg/L")
            else:
                print(f"[阈值生成任务] 大模型返回阈值不合理（{new_min}~{new_max}），使用上次值")
        else:
            print(f"[阈值生成任务] 大模型返回格式错误，使用上次值")
    except Exception as e:
        print(f"[阈值生成任务] 调用大模型失败：{str(e)}，使用上次值")

@app.on_event("startup")
async def startup_event():
    """应用启动初始化"""
    global tool_msg, mcp_client_instance, second_mcp_client_instance
    
    # 初始化第一个大模型客户端（决策用）
    mcp_client_instance = await init_mcp_client("server.py")
    if not mcp_client_instance:
        print("❌ 第一个MCP Client 初始化失败")
        return
    
    # 初始化第二个大模型客户端（JSON格式化用）
    second_mcp_client_instance = await init_mcp_client("server_second.py")  # 假设使用不同配置
    if not second_mcp_client_instance:
        print("❌ 第二个MCP Client 初始化失败")
        return
    
    # 初始化动态阈值
    await generate_do_threshold()
    
    # 启动调度器
    scheduler.start()

    # 初始化增强模块
    global enhanced_pipeline, loop_controller
    enhanced_pipeline = DecisionPipelineV2(memory_manager, mcp_client=mcp_client_instance)
    loop_controller.start()
    print("✅ 增强模块已初始化")
    print("✅ 定时任务调度器启动")
    
    # 立即执行第一次监控任务
    asyncio.create_task(dynamic_monitoring_task_v3())  # 使用Pipeline版本
    
    # 设置每日阈值更新任务
    scheduler.add_job(generate_do_threshold, "cron", hour=6, minute=0)
    scheduler.add_job(generate_do_threshold, "cron", hour=12, minute=0)
    scheduler.add_job(generate_do_threshold, "cron", hour=18, minute=0)
    scheduler.add_job(generate_do_threshold, "cron", hour=0, minute=0)

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    if torch.cuda.is_available():
        print(f"可用GPU数量: {torch.cuda.device_count()}")
    else:
        print("使用CPU")

    import uvicorn
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=8007, 
        ssl_keyfile="server.key", 
        ssl_certfile="server.pem"
    )
