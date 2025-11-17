import httpx
from datetime import datetime

WEATHER_API_URL = "https://n63fbvbjfh.re.qweatherapi.com/v7/weather/now?location=101010200&key=44acf3a17b864661be817cb03ca5066f"

def format_weather_data(data):
    """将天气数据格式化为仅包含天气和温度的字典"""
    if not data or data.get("code") != "200":
        return None
    
    now = data.get("now", {})
    
    # 仅保留天气和温度字段，格式化为指定结构
    return {
        "天气": now.get("text", "N/A"),  # 天气状况（如"雾"）
        "温度": now.get("temp", "N/A")  # 温度（如"28"）
    }

async def fetch_weather_data():
    """获取天气数据并返回仅包含天气和温度的字典"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(WEATHER_API_URL)
            if response.status_code == 200:
                return format_weather_data(response.json())
            return None
    except Exception as e:
        print(f"[ERROR] 获取天气数据失败: {e}")
        return None

# 测试代码
if __name__ == "__main__":
    import asyncio
    
    async def test():
        weather_data = await fetch_weather_data()
        print("天气数据:")
        print(weather_data)  # 应输出类似 {"weather": "雾", "temperature": "28"} 的结构
    
    asyncio.run(test())
    