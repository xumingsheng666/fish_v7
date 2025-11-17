import httpx
import pandas as pd
import numpy as np
import tensorflow as tf
import os
import joblib
import json
from datetime import datetime
import sys
import asyncio

# ----------------------------
# 1. 路径配置与模块导入
# ----------------------------
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
model_utils_dir = os.path.join(current_dir, "../small_models/Predict_RDO")
model_utils_dir_abs = os.path.abspath(model_utils_dir)
sys.path.append(model_utils_dir_abs)

# 从合并后的模块导入核心类
from ssa_bilstm_attention import Config, SSABiLSTMAttentionModel


# ----------------------------
# 2. 预测函数（优化版）
# ----------------------------
async def fetch_rdo_predict_data(
    api_url="http://1.92.106.62:8006/api/node/dataintervalMinutesForPredict",
    device_id="1007",
    model_dir="/mnt/nvme_data/fish_project/small_models/Predict_RDO",
    scaler_path="/mnt/nvme_data/fish_project/small_models/Predict_RDO/scalers"
):
    """溶解氧预测函数（基于合并后的模块，参数与Config统一）"""
    try:
        # 加载全局配置（从合并后的Config类获取，避免硬编码）
        config = Config()
        # 模型专属参数（直接从Config中获取，与训练时完全一致）
        model_params = config.SSA_BiLSTM_ATTENTION_PARAMS
        
        # 整理全局参数（从Config提取，确保与模型类中使用的参数一致）
        global_params = {
            "WINDOW_SIZE": config.WINDOW_SIZE,
            "PRED_STEPS": config.PRED_STEPS,
            "FEATURE_COLS": config.FEATURE_COLS,
            "TARGET_COL": config.TARGET_COL,
            "STATE_COL": config.STATE_COL,
            "FEATURE_NUM": len(config.FEATURE_COLS) + 1  # FEATURE_COLS + TARGET_COL
        }
        
        print("加载参数（与训练Config一致）：")
        print(f"全局参数: {global_params}")
        print(f"模型专属参数: {model_params}")
        
    except Exception as e:
        print(f"参数初始化失败: {str(e)}")
        return None
    
    # ----------------------------
    # 步骤1：从API获取数据（基于Config的WINDOW_SIZE）
    # ----------------------------
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(
                f"{api_url}?num={global_params['WINDOW_SIZE']}&deviceId={device_id}",
                timeout=30
            )
        
        if response.status_code != 200:
            print(f"API请求失败，状态码: {response.status_code}")
            return None
        
        data = response.json()
        if not data or 'data' not in data:
            print("API返回格式不正确，缺少'data'字段")
            return None
        
        raw_data = data['data']
        if len(raw_data) != global_params['WINDOW_SIZE']:
            print(f"数据量不符，需要{global_params['WINDOW_SIZE']}条，实际获取{len(raw_data)}条")
            return None
    
    except Exception as e:
        print(f"获取数据失败: {str(e)}")
        return None
    
    # ----------------------------
    # 步骤2：数据预处理（基于Config的特征列）
    # ----------------------------
    try:
        df = pd.DataFrame(raw_data)
        df['timestamp'] = pd.to_datetime(df['time'])
        
        # 检查必要字段（从Config的特征列和目标列获取）
        required_cols = global_params["FEATURE_COLS"] + global_params["TARGET_COL"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"缺少必要字段: {missing_cols}")
            return None
        
        df = df.sort_values('timestamp').reset_index(drop=True)
    except Exception as e:
        print(f"数据预处理失败: {str(e)}")
        return None
    
    # ----------------------------
    # 步骤3：准备模型输入（形状与Config匹配）
    # ----------------------------
    try:
        X_scaler = joblib.load(os.path.join(scaler_path, "X_scaler.pkl"))
        # 特征列：Config中的FEATURE_COLS + TARGET_COL（与训练时一致）
        feature_cols = global_params["FEATURE_COLS"] + global_params["TARGET_COL"]
        X = df[feature_cols].values  # 形状：(WINDOW_SIZE, FEATURE_NUM)
        
        # 标准化（与训练时展平逻辑一致）
        X_flat = X.reshape(-1, X.shape[-1])
        X_scaled = X_scaler.transform(X_flat).reshape(X.shape)
        
        # 模型输入形状：(1, WINDOW_SIZE, FEATURE_NUM)
        model_input = X_scaled.reshape(1, global_params["WINDOW_SIZE"], global_params["FEATURE_NUM"])
        print(f"模型输入形状: {model_input.shape}")  # 应输出 (1, 25, 2)
    except Exception as e:
        print(f"模型输入准备失败: {str(e)}")
        return None
    
    # ----------------------------
    # 步骤4：模型预测（参数完全来自Config）
    # ----------------------------
    try:
        tf.keras.backend.clear_session()
        
        # SSA参数从模型专属参数中提取（与训练时一致）
        ssa_params = {
            "window_size": model_params["window_size"],
            "num_components": model_params["num_components"]
        }
        
        # 实例化模型（输入形状与Config的WINDOW_SIZE、FEATURE_NUM匹配）
        model = SSABiLSTMAttentionModel(
            name="SSA_BiLSTM_ATTENTION",
            input_shape=(global_params["WINDOW_SIZE"], global_params["FEATURE_NUM"]),
            ssa_params=ssa_params
        )
        
        # 构建模型（参数完全来自Config的模型专属参数）
        model.build_model(
            units=model_params["units"],
            dropout=model_params["dropout"],
            n_heads=model_params["n_heads"],
            learning_rate=model_params["learning_rate"],
            window_size=ssa_params["window_size"],
            num_components=ssa_params["num_components"]
        )
        
        # 加载模型权重
        weights_path = os.path.join(model_dir, "model.h5")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"模型权重文件不存在: {weights_path}")
        model.model.load_weights(weights_path)
        
        # 执行预测（自动应用SSA分解）
        predictions = model.predict(model_input)
        print(f"预测结果形状: {predictions.shape}")  # 应输出 (1, 1)（与Config的PRED_STEPS一致）
    except Exception as e:
        print(f"模型预测失败: {str(e)}")
        return None
    
    # ----------------------------
    # 步骤5：反标准化并构建结果
    # ----------------------------
    try:
        y_scaler = joblib.load(os.path.join(scaler_path, "y_scaler.pkl"))
        y_pred_flat = predictions.reshape(-1, 1)  # 展平为 (PRED_STEPS, 1)
        predictions_original = y_scaler.inverse_transform(y_pred_flat).flatten()
        # 核心：将数组元素转为 Python 原生浮点数（float 类型）
        predictions_float = [round(float(val), 2) for val in predictions_original]
        
        # 生成预测时间戳
        last_time = pd.to_datetime(df['time'].iloc[-1])
        prediction_times = [
            (last_time + pd.Timedelta(minutes=config.PRED_DELAY)).strftime("%Y-%m-%d %H:%M:%S")
        ]
        
        # 构建结果
        prediction_result = {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input_data_points": len(raw_data),
            "prediction_steps": global_params["PRED_STEPS"],
            "predictions": predictions_float, 
            "prediction_times": prediction_times,
            "unit": "mg/L",
            "device_id": device_id,
            "aerator_state": str(df[global_params["STATE_COL"]].iloc[-1])
        }
        
        print("最终预测结果:", prediction_result)
        return prediction_result
    except Exception as e:
        print(f"结果构建失败: {str(e)}")
        return None


# 测试代码（本地运行）
if __name__ == "__main__":
    asyncio.run(fetch_rdo_predict_data(
        model_dir="/mnt/nvme_data/fish_project/small_models/Predict_RDO",
        scaler_path="/mnt/nvme_data/fish_project/small_models/Predict_RDO/scalers"
    ))