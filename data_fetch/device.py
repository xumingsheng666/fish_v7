import httpx
from datetime import datetime

DEVICE_API_URL = "http://1.92.106.62:8006/api/deviceinfo/?id=1007"
DEVICE_CONTROL_API_URL = "http://1.92.106.62:8006/api/deviceInfo/control/?id=1007" #开关状态和数据库一致
SWITCH_API_URL = "http://1.92.106.62:8006/api/switch/?id=1007"

def format_device_data(device_result, switch_result):
    """将设备数据格式化为字典形式"""
    # 初始化结果字典
    device_info = {
        "状态": "未知",
        "故障码": "N/A",
        "电压": "N/A",
        "电流": "N/A",
        "电功率": "N/A",
        "用电量": "N/A",
        "时间戳": datetime.utcnow().isoformat()
    }

    # 处理时间戳
    timestamp = (device_result or {}).get('timestamp') or (switch_result or {}).get('timestamp')
    if timestamp:
        try:
            dt = datetime.fromisoformat(timestamp.replace('Z', '+00:00'))
            device_info["时间戳"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            device_info["时间戳"] = timestamp

    # 处理设备状态数据
    if device_result and 'data' in device_result:
        device_data = device_result['data']
        status = device_data.get('status')
        freq = device_data.get('freq')
        # 转换状态为"开启"/"关闭"/"未知"
        if status == 1:
            device_info["状态"] = "开启"
        else:
            device_info["状态"] = "关闭"
        # 更新故障码
        device_info["故障码"] = str(device_data.get('dtc', 'N/A'))

    # 处理开关电气数据
    if switch_result and 'data' in switch_result:
        switch_data = switch_result['data']
        device_info["电压"] = f"{switch_data.get('voltage_a', 'N/A')} V"
        device_info["电流"] = f"{switch_data.get('current', 'N/A')} A"
        device_info["电功率"] = f"{switch_data.get('power', 'N/A')} W"
        device_info["用电量"] = f"{switch_data.get('consumption', 'N/A')} kWh"

    return device_info

async def fetch_device_data():
    """获取设备数据并返回格式化字典"""
    try:
        async with httpx.AsyncClient() as client:
            device_result = None
            switch_result = None

            # 获取设备状态
            try:
                response_device = await client.get(DEVICE_CONTROL_API_URL)
                if response_device.status_code == 200:
                    device_result = response_device.json()
            except Exception as e:
                print(f"[WARN] 设备状态接口异常: {e}")

            # 获取电气参数
            try:
                response_switch = await client.get(SWITCH_API_URL)
                if response_switch.status_code == 200:
                    switch_result = response_switch.json()
            except Exception as e:
                print(f"[WARN] 电气参数接口异常: {e}")

            # 格式化并返回结果
            return format_device_data(device_result, switch_result)

    except Exception as e:
        print(f"[ERROR] 设备数据获取失败: {e}")
        return {"状态": "获取失败", "故障码": "N/A", "电压": "N/A", "电流": "N/A", "电功率": "N/A", "用电量": "N/A"}


# 新增：开关调节记录接口URL
STATUS_RECORD_API_URL = "http://1.92.106.62:8006/api/deviceinfo/control_status"

async def fetch_status_adjust_records(device_id=1007, n=3):
    """获取最近n次开关调节记录及溶解氧数据"""
    try:
        async with httpx.AsyncClient() as client:
            params = {"id": device_id, "n": 3}
            response = await client.get(STATUS_RECORD_API_URL, params=params)
            if response.status_code == 200:
                result = response.json()
                # 仅返回有效数据（过滤空值）
                return result.get("data", []) if result.get("code") == 0 else []
            else:
                print(f"[WARN] 开关调节记录接口返回状态码: {response.status_code}")
                return []
    except Exception as e:
        print(f"[ERROR] 开关调节记录接口调用失败: {e}")
        return []
    
# 新增：频率调节记录接口URL
FREQ_RECORD_API_URL = "http://1.92.106.62:8006/api/deviceinfo/control_freq"

async def fetch_freq_adjust_records(device_id=1007, n=3):
    """获取最近n次频率调节记录及溶解氧数据"""
    try:
        async with httpx.AsyncClient() as client:
            params = {"id": device_id, "n": 3}
            response = await client.get(FREQ_RECORD_API_URL, params=params)
            if response.status_code == 200:
                result = response.json()
                # 仅返回有效数据（过滤空值）
                return result.get("data", []) if result.get("code") == 0 else []
            else:
                print(f"[WARN] 频率调节记录接口返回状态码: {response.status_code}")
                return []
    except Exception as e:
        print(f"[ERROR] 频率调节记录接口调用失败: {e}")
        return []
    
# 测试代码
if __name__ == "__main__":
    import asyncio

    async def test():
        device_data = await fetch_device_data()
        print("设备数据:")
        for key, value in device_data.items():
            print(f"{key}: {value}")

    asyncio.run(test())