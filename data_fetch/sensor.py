import httpx
from datetime import datetime

SENSOR_API_URL = "http://1.92.106.62:8006/api/node/?id=1"
# SENSOR_HISTORY_API_URL = "http://1.92.106.62:8006/api/node/dataintervalMinutes?id=1"
SENSOR_HISTORY_API_URL="http://1.92.106.62:8006/api/node/dataintervalMinutes?hours=6&intervalMinutes=30"
SENSOR_HISTORY_API_URL_30Mins="http://1.92.106.62:8006/api/node/dataintervalMinutes?hours=0.33&intervalMinutes=1"

def format_sensor_data(sensor_data):
    """将传感器实时数据格式化为指定字典结构"""
    if not sensor_data or 'data' not in sensor_data:
        return None
    
    sensor_values = sensor_data['data']
    
    # 转换为指定的字典格式
    return {
        "水温": str(sensor_values.get('wendu', 'N/A')),
        "pH值": str(sensor_values.get('ph', 'N/A')),
        "溶解氧浓度": str(sensor_values.get('RDOnongdu', 'N/A')),
        "溶解氧饱和度": str(sensor_values.get('RDObaohedu', 'N/A')),
        "氧化还原单位": str(sensor_values.get('ORP', 'N/A')),
        "氧分压": str(sensor_values.get('yangfenya', 'N/A')),
        "电导率": str(sensor_values.get('diandaolv', 'N/A')),
        "盐度": str(sensor_values.get('yandu', 'N/A')),
        "浊度": str(sensor_values.get('zhuodu', 'N/A')),
        "室内温度": str(sensor_values.get('shineiwendu', 'N/A')),
        "室内湿度": str(sensor_values.get('shineishidu', 'N/A'))
    }

async def fetch_sensor_data():
    """获取实时传感器数据并返回格式化字典"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(SENSOR_API_URL)
            if response.status_code == 200:
                return format_sensor_data(response.json())
            return None
    except Exception as e:
        print(f"[ERROR] 获取实时传感器数据失败: {e}")
        return None

def format_sensor_history_as_arrays(fetch_switch_data: dict) -> dict:
    """将历史传感器数据格式化为指定字典结构"""
    if not fetch_switch_data or 'data' not in fetch_switch_data:
        return None

    data_list = fetch_switch_data['data']  # 取所有历史数据
    # print("data_list",data_list)
    # 先处理时间列表
    times = [f"{item['time']}" for item in data_list]
    
    # 提取指定参数的历史序列
    def extract_list(key):
        # 转换为字符串格式并保留两位小数
        return [f"{round(entry.get(key, 0), 2)}" for entry in data_list]
    
    # 转换为指定的字典格式
    return {
        "溶解氧浓度": f"[{', '.join(extract_list('RDOnongdu'))}]",
        "溶解氧饱和度": f"[{', '.join(extract_list('RDObaohedu'))}]",
        "水温": f"[{', '.join(extract_list('wendu'))}]",
        "pH值": f"[{', '.join(extract_list('ph'))}]",
        "电导率": f"[{', '.join(extract_list('diandaolv'))}]",
        "盐度": f"[{', '.join(extract_list('yandu'))}]",
        "浊度": f"[{', '.join(extract_list('zhuodu'))}]",
        "室内温度": f"[{', '.join(extract_list('shineiwendu'))}]",
        "室内湿度": f"[{', '.join(extract_list('shineishidu'))}]",
        "氧化还原电位": f"[{', '.join(extract_list('ORP'))}]",
        "氧分压": f"[{', '.join(extract_list('yangfenya'))}]",
        "时间": f"[{', '.join(times)}]"
    }

async def fetch_sensor_history_data():
    """获取历史传感器数据并返回格式化字典"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(SENSOR_HISTORY_API_URL)
            if response.status_code == 200:
                return format_sensor_history_as_arrays(response.json())
            return None
    except Exception as e:
        print(f"[ERROR] 获取历史传感器数据失败: {e}")
        return None

async def fetch_sensor_history_data_30mins():
    """获取历史传感器数据并返回格式化字典"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(SENSOR_HISTORY_API_URL_30Mins)
            if response.status_code == 200:
                return format_sensor_history_as_arrays(response.json())
            return None
    except Exception as e:
        print(f"[ERROR] 获取历史传感器数据失败: {e}")
        return None

# 测试代码
if __name__ == "__main__":
    import asyncio
    
    async def test():
        # 获取实时数据
        sensor_data = await fetch_sensor_data()
        print("实时传感器数据:")
        print(sensor_data)
        
        # 获取历史数据
        history_data = await fetch_sensor_history_data()
        print("\n历史传感器数据:")
        print(history_data)
    
    asyncio.run(test())
    