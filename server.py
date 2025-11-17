import json
import httpx
from typing import Any
from mcp.server.fastmcp import FastMCP

# 初始化 MCP 服务器
mcp = FastMCP("鱼类养殖物联网系统")

@mcp.tool(description='打开增氧机')
async def aerator_on() -> str:
    try:
        # 首先获取当前状态
        async with httpx.AsyncClient() as client:
            # 获取当前设备状态
            response = await client.get("http://1.92.106.62:8006/api/deviceInfo/control/?id=1007")
            if response.status_code != 200:
                return f"获取当前状态失败，状态码: {response.status_code}"

            result = response.json()
            device_data = result.get("data", {})
            status = device_data.get("status", -1)
            dtc = device_data.get("dtc", -1)
            current_freq = device_data.get("freq", 0)  # 当前频率(假设接口返回)

            # 判断故障状态
            if dtc != 0:
                return "⚠️ 增氧机出现故障，无法执行操作"

            # 3. 执行开启逻辑
            # 3.1 若当前关闭状态，开启设备
            if status == 0 and dtc == 0:
                open_url = "http://1.92.106.62:8006/api/switch/control?id=1007&status=1"
                open_response = await client.post(open_url)
                if open_response.status_code != 200:
                    return f"❌ 开启增氧机失败，状态码: {open_response.status_code}"
                return f"✅ 打开增氧机"
            else: 
                return "✅ 增氧机已处于开启状态，不需操作"
    except Exception as e:
        return f"打开增氧机时出错: {str(e)}"

# @mcp.tool(description='关闭增氧机')
@mcp.tool(description='当判断溶解氧处于适宜范围且关闭后仍安全，且需节约能耗时，调用此工具关闭增氧机')
async def aerator_off() -> str:
    try:
        # 首先获取当前状态
        async with httpx.AsyncClient() as client:
            # 获取当前设备状态
            response = await client.get("http://1.92.106.62:8006/api/deviceInfo/control/?id=1007")
            if response.status_code != 200:
                return f"获取当前状态失败，状态码: {response.status_code}"

            result = response.json()
            device_data = result.get("data", {})
            status = device_data.get("status", -1)
            dtc = device_data.get("dtc", -1)
            current_freq = device_data.get("freq", 0)  # 当前频率(假设接口返回)

            # 判断故障状态
            if dtc != 0:
                return "⚠️ 增氧机出现故障，无法执行操作"

            # 若设备关闭，无需操作
            if status == 0:
                return "✅ 增氧机已处于关闭状态，不需操作"
            else:
                # 3.2 调节至目标频率
                # freq_url = f"http://1.92.106.62:8006/api/switch/control_freq?freq=0"
                freq_url = f"http://1.92.106.62:8006/api/switch/control?id=1007&status=0"
                freq_response = await client.post(freq_url)
                if freq_response.status_code == 200:
                    return f"✅ 关闭增氧机"
                else:
                    return f"❌ 增氧机控制命令失败，状态码: {freq_response.status_code}"
    except Exception as e:
        return f"关闭增氧机时出错: {str(e)}"

if __name__ == "__main__":
    # 以标准 I/O 方式运行 MCP 服务器
    mcp.run(transport='stdio')
