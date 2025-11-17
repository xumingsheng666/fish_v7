import os
import base64
import os,sys
import asyncio
from datetime import datetime  # 导入datetime模块用于生成时间戳
# 确保当前目录正确
current_dir = os.path.dirname(os.path.abspath(__file__))
# print(f"image_capture.py 当前工作目录: {current_dir}")
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from utils import submit_capture_task, wait_for_task_and_get_file, fetch_image_bytes

QR_CODE = "05D4CD8577511F1E3"
CHANNEL_ID = 1
CAPTURE_TYPE = 1

def encode_image_base64(image_path):
    """将图像编码为Base64格式"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

async def capture_image(type):
    try:
        print("1111")
        task_id = await submit_capture_task(QR_CODE, CHANNEL_ID, CAPTURE_TYPE)
        print("task_id",task_id)
        if not task_id:
            print("任务提交失败")
            return None, None

        image_url = await wait_for_task_and_get_file(task_id)
        if not image_url:
            print("获取图片地址失败")
            return None, None

        print("image_url",image_url)
        image_bytes = await fetch_image_bytes(image_url)
        if not image_bytes:
            print("下载图片失败")
            return None, None

        # os.makedirs("uploaded_images", exist_ok=True)
        # filename = "/home/gaowen/code/mcp_code_qushi_addrdo_retrive/uploaded_images/temp_image.png"
        # with open(filename, "wb") as f:
        #     f.write(image_bytes)

        # 创建保存目录
        save_dir = "./uploaded_images/reality_images"
        if type == 0:
            save_dir = "./cases/control_cases/images"
        else:
            save_dir = "./cases/reality_do_cases/images"
        os.makedirs(save_dir, exist_ok=True)
        
        # 生成时间戳作为文件名（格式：年-月-日_时-分-秒.png）
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(save_dir, f"{timestamp}.png")
        
        # 保存图片
        with open(filename, "wb") as f:
            f.write(image_bytes)

        print(f"[保存成功] 图片已保存至：{filename}")
        image_base64 = encode_image_base64(filename)

        return image_base64, filename
    except Exception as e:
        print(f"[ERROR] 捕获图像失败: {str(e)}")
        return None, None

# 主程序入口 - 修复异步调用问题
if __name__ == "__main__":
    # 正确运行异步函数的方式
    asyncio.run(capture_image())