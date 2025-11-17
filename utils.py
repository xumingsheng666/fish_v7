import os,sys
# 确保当前目录正确
current_dir = os.path.dirname(os.path.abspath(__file__))
print(f"utils.py 当前工作目录: {current_dir}")
# 添加小模型路径
# datasets_path = os.path.join(current_dir, "small_models/AnomalyCLIP")
# sys.path.append(datasets_path)

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import aiohttp
import asyncio
import json
import hashlib
import hmac
import time,datetime
import uuid
from io import BytesIO

app = FastAPI()

# TP-Link 授权信息
AK = 'b7d7e1b468994da79ff8817fdf83f550'
SK = '83c2b52a3e7c4d62a7df6da58fb43afa'
host = "api-smbcloud.tp-link.com.cn"
algorithm = "HmacSHA256"
method = "POST"

# 签名生成函数
def generate_signature(AK, SK, path, payload):
    timestamp = int(time.time())
    nonce = uuid.uuid4().hex
    string_to_sign = f"{algorithm}\n{timestamp}\n{method} {path} tp-link_request\n{hashlib.sha256(payload.encode('utf-8')).hexdigest()}"
    
    def sign(key, msg):
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

    secret_date = sign(SK.encode("utf-8"), str(timestamp))
    secret_service = sign(secret_date, path)
    secret_signing = sign(secret_service, "tp-link")
    signature = hmac.new(secret_signing, string_to_sign.encode('utf-8'), hashlib.sha256).hexdigest()

    authorization = f"Timestamp={timestamp},Nonce={nonce},AccessKey={AK},Signature={signature},TerminalId={uuid.uuid4().hex}"
    return authorization

# 提交任务
async def submit_capture_task(qrCode, channelId, capture_type):
    url = f"https://{host}/vms/open/videoFetchService/v1/submitCaptureImageTask"
    payload = {
        "qrCode": qrCode,
        "channelId": channelId,
        "type": capture_type
    }
    payload_json = json.dumps(payload)
    authorization = generate_signature(AK, SK, "/vms/open/videoFetchService/v1/submitCaptureImageTask", payload_json)

    headers = {
        'X-Authorization': authorization,
        'Content-Type': 'application/json; charset=utf-8',
        'Host': host
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(url, headers=headers, data=payload_json) as response:
            data = await response.json()
            print("data",data)
            return data["result"]["taskId"] if data["error_code"] == 0 else None

# 获取任务状态
async def wait_for_task_and_get_file(task_id):
    url_info = f"https://{host}/vms/open/videoFetchService/v1/getTaskInfo"
    url_file = f"https://{host}/vms/open/videoFetchService/v1/getTaskFilePage"

    for _ in range(10):  # 最多尝试10次
        await asyncio.sleep(3)
        payload_info = json.dumps({"taskId": task_id})
        auth_info = generate_signature(AK, SK, "/vms/open/videoFetchService/v1/getTaskInfo", payload_info)
        headers = {'X-Authorization': auth_info, 'Content-Type': 'application/json; charset=utf-8', 'Host': host}

        async with aiohttp.ClientSession() as session:
            async with session.post(url_info, headers=headers, data=payload_info) as res:
                data = await res.json()
                if data["error_code"] == 0 and data["result"]["fileCount"] > 0:
                    # 有文件就请求文件列表
                    payload_file = json.dumps({
                        "taskId": task_id, "pageIndex": 0, "pageSize": 1, "urlRequired": True
                    })
                    auth_file = generate_signature(AK, SK, "/vms/open/videoFetchService/v1/getTaskFilePage", payload_file)
                    headers['X-Authorization'] = auth_file

                    async with session.post(url_file, headers=headers, data=payload_file) as file_res:
                        file_data = await file_res.json()
                        file_url = file_data["result"]["list"][0]["urls"][0]
                        return file_url
    return None

# 图片下载并返回字节
async def fetch_image_bytes(image_url):
    async with aiohttp.ClientSession() as session:
        async with session.get(image_url) as resp:
            if resp.status == 200:
                return await resp.read()
            else:
                return None

# FastAPI 路由
@app.get("/get_image")
async def get_image(qrCode: str = "05D4CD8577511F1E3", channelId: int = 1, capture_type: int = 1):
    task_id = await submit_capture_task(qrCode, channelId, capture_type)
    if not task_id:
        return {"error": "任务提交失败"}

    image_url = await wait_for_task_and_get_file(task_id)
    if not image_url:
        return {"error": "获取图片地址失败"}

    image_bytes = await fetch_image_bytes(image_url)
    if not image_bytes:
        return {"error": "下载图片失败"}

    return StreamingResponse(BytesIO(image_bytes), media_type="image/jpeg")

# 构建大模型上下文
# series
def format_context(weather_data, sensor_data, sensor_history_data, predict_rdo, device_data, fish_info_data):
    """
    将各数据结构格式化为指定文本形式
    
    参数:
        weather_data: 天气数据字典，包含'weather'和'temperature'键
        sensor_data: 传感器实时数据字典
        sensor_history_data: 传感器历史数据字典
        predict_rdo: 溶解氧预测数据（字符串或数值）
        device_data: 增氧机设备数据字典
    返回:
        格式化后的文本字符串
    """
    # 构建天气数据部分
    weather_text = f"【天气数据】\n"
    weather_text += f"天气: {weather_data['天气']}\n"
    weather_text += f"温度: {weather_data['温度']}°C\n\n"
    
    # 构建传感器实时数据部分
    sensor_text = f"【传感器数据】\n"
    sensor_text += f"水温: {sensor_data['水温']}°C\n"
    sensor_text += f"pH值: {sensor_data['pH值']}\n"
    sensor_text += f"溶解氧浓度: {sensor_data['溶解氧浓度']}mg/L\n"
    sensor_text += f"溶解氧饱和度: {sensor_data['溶解氧饱和度']}%Sat\n"
    sensor_text += f"氧化还原单位: {sensor_data['氧化还原单位']}mv\n"  # 注意原数据键名是"氧化还原单位"
    sensor_text += f"氧分压: {sensor_data['氧分压']}Torr\n"
    sensor_text += f"电导率: {sensor_data['电导率']}uS/cm\n"
    sensor_text += f"盐度: {sensor_data['盐度']}PSU\n"
    sensor_text += f"浊度: {sensor_data['浊度']}NTU\n"
    sensor_text += f"室内温度: {sensor_data['室内温度']}°C\n"
    sensor_text += f"室内湿度: {sensor_data['室内湿度']}%\n\n"
    
    # 构建历史传感器趋势数据部分
    history_text = f"【最近两小时传感器趋势数据】\n"
    history_text += f"水温变化序列（℃）：{sensor_history_data['水温']}\n"
    history_text += f"pH值变化序列：{sensor_history_data['pH值']}\n"
    history_text += f"溶解氧浓度变化序列（mg/L）：{sensor_history_data['溶解氧浓度']}\n"
    history_text += f"溶解氧饱和度变化序列（%）：{sensor_history_data['溶解氧饱和度']}\n"
    history_text += f"氧化还原电位变化序列（mV）：{sensor_history_data['氧化还原电位']}\n"  # 注意历史数据键名是"氧化还原电位"
    history_text += f"氧分压（Torr）变化序列：{sensor_history_data['氧分压']}\n"
    history_text += f"电导率（uS/cm）变化序列：{sensor_history_data['电导率']}\n"
    history_text += f"盐度（PSU）变化序列：{sensor_history_data['盐度']}\n"
    history_text += f"浊度（NTU）变化序列：{sensor_history_data['浊度']}\n"  # 补充括号
    history_text += f"室内温度（℃）变化序列：{sensor_history_data['室内温度']}\n"
    history_text += f"室内湿度（%）变化序列：{sensor_history_data['室内湿度']}\n"
    history_text += f"时间变化序列：{sensor_history_data['时间']}\n\n"  # 历史数据中的时间序列
    
    # 构建增氧机状态部分
    device_text = f"【增氧机状态】\n"
    device_text += f"状态: {device_data['状态']}\n"
    device_text += f"故障码: {device_data['故障码']}\n"
    device_text += f"电压: {device_data['电压']}\n"
    device_text += f"电流: {device_data['电流']}\n"
    device_text += f"电功率: {device_data['电功率']}\n"
    device_text += f"用电量: {device_data['用电量']}\n\n"

    # 构建溶解氧预测部分
    predict_text = f"【溶解氧浓度短期预测】\n"
    if predict_rdo == None:
        predict_text += f"暂无数据\n\n"
    else:
        predict_text += f"- 未来30分钟内溶解氧浓度(mg/L)的变化趋势为{predict_rdo}mg/L\n\n"
        # predict_text += f"- 未来30分钟后溶解氧浓度约为{predict_rdo}mg/L\n\n"
    
    # 鱼类识别信息（示例数据，可根据实际情况补充来源）
    fish_text = f"【鱼类识别信息】\n"
    fish_text += f"种类：{fish_info_data['种类']}\n"
    fish_text += f"数量：{fish_info_data['数量']}\n\n"
    
    # 组合所有部分
    full_text = weather_text + fish_text + sensor_text + history_text + device_text + predict_text 

    return full_text

# 将案例数据保存为JSON文件
def save_case_to_json(
    weather_data,
    sensor_data,
    sensor_history_data,
    predict_rdo,
    device_data,
    fish_info_data,
    first_response,
    model_response
):
    # 创建保存目录（如果不存在）
    save_dir = "./cases/aquaculture_cases"
    os.makedirs(save_dir, exist_ok=True)
    
    # 生成唯一文件名（基于当前时间戳）
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"case_{timestamp}.json"
    file_path = os.path.join(save_dir, filename)
    
    # 构建要保存的数据结构
    case_data = {
        "timestamp": datetime.datetime.now().isoformat(),  # 保存ISO格式时间
        "weather_data": weather_data or {},  # 确保为空时保存空字典
        "fish_info_data": fish_info_data or {},
        "sensor_data": sensor_data or {},
        "sensor_history_data": sensor_history_data or {},
        "predict_rdo": predict_rdo,
        "device_data": device_data or {},
        "first_response":first_response,
        "model_response": model_response
    }
    
    # 保存为JSON文件
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            # 确保中文正常显示，使用indent格式化输出
            json.dump(case_data, f, ensure_ascii=False, indent=2)
        print(f"[INFO] 案例已保存至: {file_path}")
    except Exception as e:
        print(f"[ERROR] 保存案例失败: {str(e)}")

# def build_query_text(query_content):
#     """
#     严格按照指定格式转换query_content数据，精确匹配字段和单位要求
#     """
#     # 提取各部分数据，确保缺失时为字典避免KeyError
#     weather_data = query_content.get('weather_data', {})
#     sensor_data = query_content.get('sensor_data', {})
#     history_data = query_content.get('sensor_history_trend', {})
#     device_status = query_content.get('device_status', {})
#     predict_rdo = query_content.get('predict_rdo', '')
#     fish_info = query_content.get('fish_info_data', {})
    
#     # 【天气情况】- 温度带°C单位
#     weather_text = "【天气情况】\n"
#     weather_text += f"天气: {weather_data.get('天气', '无')}\n"
#     temp_val = weather_data.get('温度', '无')
#     weather_text += f"温度: {temp_val}{'°C' if temp_val != '无' else ''}\n\n"
    
#     # 【实时传感器数据】- 所有字段无单位
#     sensor_text = "【实时传感器数据】\n"
#     sensor_text += f"水温: {sensor_data.get('水温', '无')}\n"
#     sensor_text += f"pH值: {sensor_data.get('pH值', '无')}\n"
#     sensor_text += f"溶解氧浓度: {sensor_data.get('溶解氧浓度', '无')}\n"
#     sensor_text += f"溶解氧饱和度: {sensor_data.get('溶解氧饱和度', '无')}\n"
#     sensor_text += f"氧化还原单位: {sensor_data.get('氧化还原单位', '无')}\n"
#     sensor_text += f"氧分压: {sensor_data.get('氧分压', '无')}\n"
#     sensor_text += f"电导率: {sensor_data.get('电导率', '无')}\n"
#     sensor_text += f"盐度: {sensor_data.get('盐度', '无')}\n"
#     sensor_text += f"浊度: {sensor_data.get('浊度', '无')}\n"
#     sensor_text += f"室内温度: {sensor_data.get('室内温度', '无')}\n"
#     sensor_text += f"室内湿度: {sensor_data.get('室内湿度', '无')}\n\n"
    
#     # 【历史传感器趋势数据】- 仅保留指定字段，无额外单位
#     history_text = "【历史传感器趋势数据】\n"
#     history_text += f"溶解氧浓度：{history_data.get('溶解氧浓度', '无')}\n"
#     history_text += f"水温：{history_data.get('水温', '无')}\n"
#     history_text += f"pH值：{history_data.get('pH值', '无')}\n"
#     history_text += f"盐度：{history_data.get('盐度', '无')}\n"
#     history_text += f"电导率：{history_data.get('电导率', '无')}\n"
#     history_text += f"室内湿度：{history_data.get('室内湿度', '无')}\n\n"
    
#     # 【增氧机状态】- 所有字段无单位（移除原始数据中的单位）
#     device_text = "【增氧机状态】\n"
#     device_text += f"状态: {device_status.get('状态', '无')}\n"
#     device_text += f"故障码: {device_status.get('故障码', '无')}\n"
#     # 移除可能存在的单位（V/A/W/kWh）
#     voltage = str(device_status.get('电压', '无')).replace(' V', '')
#     device_text += f"电压: {voltage}\n"
#     current = str(device_status.get('电流', '无')).replace(' A', '')
#     device_text += f"电流: {current}\n"
#     power = str(device_status.get('电功率', '无')).replace(' W', '')
#     device_text += f"电功率: {power}\n"
#     energy = str(device_status.get('用电量', '无')).replace(' kWh', '')
#     device_text += f"用电量: {energy}\n\n"
    
#     # 【溶解氧预测】- 固定带mg/L单位
#     predict_text = "【溶解氧预测】\n"
#     if predict_rdo not in ('', '无', None):
#         predict_text += f"{predict_rdo}mg/L\n\n"
#     else:
#         predict_text += "无\n\n"
    
#     # 【鱼类信息】- 保持原始格式
#     fish_text = "【鱼类信息】\n"
#     fish_text += f"种类：{fish_info.get('种类', '无')}\n"
#     fish_text += f"数量：{fish_info.get('数量', '无')}\n"
    
#     return weather_text + sensor_text + history_text + device_text + predict_text + fish_text

def format_historycase_context(weather_data, sensor_data, sensor_history_data, predict_rdo, device_data, fish_quantity_data, first_response, model_response):
    """
    将各数据结构格式化为指定文本形式
    
    参数:
        weather_data: 天气数据字典，包含'weather'和'temperature'键
        sensor_data: 传感器实时数据字典
        sensor_history_data: 传感器历史数据字典
        predict_rdo: 溶解氧预测数据（字符串或数值）
        device_data: 增氧机设备数据字典
    返回:
        格式化后的文本字符串
    """
    # 构建天气数据部分
    weather_text = f"【天气数据】\n"
    weather_text += f"天气: {weather_data['weather']}\n"
    weather_text += f"温度: {weather_data['temperature']}°C\n\n"
    
    # 构建传感器实时数据部分
    sensor_text = f"【传感器数据】\n"
    sensor_text += f"水温: {sensor_data['水温']}°C\n"
    sensor_text += f"pH值: {sensor_data['pH值']}\n"
    sensor_text += f"溶解氧浓度: {sensor_data['溶解氧浓度']}mg/L\n"
    sensor_text += f"溶解氧饱和度: {sensor_data['溶解氧饱和度']}%Sat\n"
    sensor_text += f"氧化还原单位: {sensor_data['氧化还原单位']}mv\n"  # 注意原数据键名是"氧化还原单位"
    sensor_text += f"氧分压: {sensor_data['氧分压']}Torr\n"
    sensor_text += f"电导率: {sensor_data['电导率']}uS/cm\n"
    sensor_text += f"盐度: {sensor_data['盐度']}PSU\n"
    sensor_text += f"浊度: {sensor_data['浊度']}NTU\n"
    sensor_text += f"室内温度: {sensor_data['室内温度']}°C\n"
    sensor_text += f"室内湿度: {sensor_data['室内湿度']}%\n\n"
    
    # 构建历史传感器趋势数据部分
    history_text = f"【历史传感器趋势数据】\n"
    history_text += f"水温变化序列（℃）：{sensor_history_data['水温']}\n"
    history_text += f"pH值变化序列：{sensor_history_data['pH值']}\n"
    history_text += f"溶解氧浓度变化序列（mg/L）：{sensor_history_data['溶解氧浓度']}\n"
    history_text += f"溶解氧饱和度变化序列（%）：{sensor_history_data['溶解氧饱和度']}\n"
    history_text += f"氧化还原电位变化序列（mV）：{sensor_history_data['氧化还原电位']}\n"  # 注意历史数据键名是"氧化还原电位"
    history_text += f"氧分压（Torr）变化序列：{sensor_history_data['氧分压']}\n"
    history_text += f"电导率（uS/cm）变化序列：{sensor_history_data['电导率']}\n"
    history_text += f"盐度（PSU）变化序列：{sensor_history_data['盐度']}\n"
    history_text += f"浊度（NTU）变化序列：{sensor_history_data['浊度']}\n"  # 补充括号
    history_text += f"室内温度（℃）变化序列：{sensor_history_data['室内温度']}\n"
    history_text += f"室内湿度（%）变化序列：{sensor_history_data['室内湿度']}\n"
    history_text += f"时间变化序列：{sensor_history_data['时间']}\n\n"  # 历史数据中的时间序列
    
    # 构建增氧机状态部分
    device_text = f"【增氧机状态】\n"
    device_text += f"状态: {device_data['状态']}\n"
    device_text += f"故障码: {device_data['故障码']}\n"
    device_text += f"电压: {device_data['电压']}\n"
    device_text += f"电流: {device_data['电流']}\n"
    device_text += f"电功率: {device_data['电功率']}\n"
    device_text += f"用电量: {device_data['用电量']}\n\n"
    
    # 构建溶解氧预测部分
    predict_text = f"【溶解氧预测（未来5分钟）】\n"
    # 移除预测数据中的单位（原数据包含"mg/L"）
    # predict_value = predict_rdo.replace('mg/L', '').strip()
    predict_text += f"{predict_rdo}mg/L\n\n"
    
    # 鱼类识别信息（示例数据，可根据实际情况补充来源）
    fish_text = f"【鱼类识别信息】\n"
    fish_text += f"种类：鲤鱼\n"
    fish_text += f"数量：{fish_quantity_data}\n\n"
    
    # 组合所有部分
    full_text = weather_text + sensor_text + history_text + device_text + predict_text + fish_text
    if first_response:
        # 鱼类识别信息（示例数据，可根据实际情况补充来源）
        first_response_text = f"【大模型分析过程】\n"
        first_response_text += f"{first_response}\n"
        full_text+=first_response_text

    if model_response:
        # 鱼类识别信息（示例数据，可根据实际情况补充来源）
        model_response_text = f"【大模型JSON结果】\n"
        model_response_text += f"{model_response}\n"
        full_text+=model_response_text

    return full_text