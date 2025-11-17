import re
import numpy as np
from scipy.signal import find_peaks
from datetime import datetime

def safe_parse_list(input_str):
    """安全解析列表字符串，处理时间格式和数值列表的特殊情况"""
    if not input_str or input_str.strip() == '[]':
        return []
    
    # 处理可能导致语法错误的前导零（仅针对整数，不处理小数部分）
    def replace_leading_zero(match):
        # 分组1: 整数部分，分组2: 小数部分（可能不存在）
        integer_part = match.group(1)
        decimal_part = match.group(2) or ''
        
        # 仅处理整数部分的前导零
        if len(integer_part) > 1 and integer_part.startswith('0'):
            integer_part = integer_part.lstrip('0') or '0'  # 避免将"000"变成空字符串
        
        return f"{integer_part}{decimal_part}"
    
    # 正则模式说明：
    # (\d+) 匹配整数部分（可能有前导零）
    # (\.\d+)? 可选的小数部分（.后跟数字，保留原样）
    # 仅匹配纯数字（整数或小数）
    processed = re.sub(r'(\d+)(\.\d+)?', replace_leading_zero, input_str)
    
    try:
        # 尝试使用ast.literal_eval解析（更安全）
        import ast
        return ast.literal_eval(processed)
    except:
        # 备用方案：手动分割列表并处理字符串
        if input_str.startswith('[') and input_str.endswith(']'):
            # 移除首尾括号
            content = input_str[1:-1]
            # 分割元素（处理可能的引号）
            items = re.split(r',\s*(?=(?:[^"\']*["\'][^"\']*["\'])*[^"\']*$)', content)
            # 清理每个元素的引号和空格
            return [item.strip().strip("'\"") for item in items]
        return []
    
def get_position_desc(index, total_length):
    """判断峰值/谷值位置（偏前/居中/偏后）"""
    if total_length <= 1:
        return "位置未知"
    ratio = index / (total_length - 1)  # 计算相对位置比例（0-1）
    if ratio < 0.3:
        return "位置偏前"
    elif ratio > 0.7:
        return "位置偏后"
    else:
        return "位置居中"

def analyze_trend(values):
    """分析数据序列的复杂趋势，支持峰值/谷值位置判断（偏前/居中/偏后）"""
    if not values:
        return "无数据"
    
    # 转换为数值
    try:
        values = [float(v) for v in values]
    except ValueError:
        return "数据格式错误"
    
    # 基本统计值
    start = values[0]
    end = values[-1]
    max_val = max(values)
    min_val = min(values)
    total_length = len(values)
    
    # 计算整体变化
    change = end - start
    change_percent = (change / start) * 100 if start != 0 else 0
    
    # 检查是否有明显的峰值和谷值（用于识别复杂趋势）
    # prominence控制峰值显著性，值越大要求越高
    peaks, _ = find_peaks(values, prominence=0.1)
    valleys, _ = find_peaks([-v for v in values], prominence=0.1)
    
    # 简单趋势判断（无明显峰值/谷值）
    if len(peaks) == 0 and len(valleys) == 0:
        if abs(change) < 0.01:  # 微小变化视为稳定
            return f"保持稳定（{start:.2f}）"
        elif change > 0:
            if change_percent > 10:  # 显著上升
                return f"显著上升（{start:.2f}→{end:.2f}，增幅{change_percent:.1f}%），最高{max_val:.2f}"
            else:  # 缓慢上升
                return f"缓慢上升（{start:.2f}→{end:.2f}）"
        else:
            if abs(change_percent) > 10:  # 显著下降
                return f"显著下降（{start:.2f}→{end:.2f}，降幅{abs(change_percent):.1f}%），最低{min_val:.2f}"
            else:  # 缓慢下降
                return f"缓慢下降（{start:.2f}→{end:.2f}）"
    
    # 复杂趋势判断
    trend_parts = []
    
    # 先升后降（有一个主要峰值）
    if len(peaks) >= 1 and 0 < peaks[0] < len(values)-1:
        peak_index = peaks[0]
        peak_val = values[peak_index]
        position_desc = get_position_desc(peak_index, total_length)
        
        rise_start = start
        rise_end = peak_val
        fall_end = end
        trend_parts.append(
            f"先升后降（{rise_start:.2f}→{rise_end:.2f}→{fall_end:.2f}），"
            f"峰值{rise_end:.2f}（{position_desc}）"
        )
    
    # 先降后升（有一个主要谷值）
    elif len(valleys) >= 1 and 0 < valleys[0] < len(values)-1:
        valley_index = valleys[0]
        valley_val = values[valley_index]
        position_desc = get_position_desc(valley_index, total_length)
        
        fall_start = start
        fall_end = valley_val
        rise_end = end
        trend_parts.append(
            f"先降后升（{fall_start:.2f}→{fall_end:.2f}→{rise_end:.2f}），"
            f"谷值{fall_end:.2f}（{position_desc}）"
        )
    
    # 多次波动（有多个峰值和谷值）
    elif len(peaks) + len(valleys) >= 3:
        # 分析主要峰值位置
        main_peak_desc = ""
        if len(peaks) > 0:
            main_peak_idx = peaks[np.argmax([values[p] for p in peaks])]
            main_peak_val = values[main_peak_idx]
            main_peak_pos = get_position_desc(main_peak_idx, total_length)
            main_peak_desc = f"主要峰值{main_peak_val:.2f}（{main_peak_pos}），"
        
        overall_trend = "上升" if change > 0 else "下降" if change < 0 else "平稳"
        trend_parts.append(
            f"波动明显（范围{min_val:.2f}-{max_val:.2f}），{main_peak_desc}"
            f"整体{overall_trend}（{start:.2f}→{end:.2f}）"
        )
    
    # 组合趋势描述
    if trend_parts:
        return "；".join(trend_parts)
    
    # fallback到基本描述
    overall_trend = "上升" if change > 0 else "下降" if change < 0 else "平稳"
    return f"整体{overall_trend}（{start:.2f}→{end:.2f}）"

# text-content
def data_to_natural_language(data):
    """将sample_data转换为自然语言描述（修复格式错误）"""
    nl_parts = []
    
    # 1. 环境与养殖对象基础信息
    nl_parts.append("【环境与养殖对象基础信息】")
    weather = data.get('weather_data', {})
    nl_parts.append(f"- 天气：{weather.get('天气', '未知')}，室外温度{weather.get('温度', '未知')}°C")

    fish_info = data.get('fish_info_data', {})
    fish_quantity = fish_info.get('数量', 0)
    water_volume = 1.2  # 固定水体体积
    fish_density = round(fish_quantity / water_volume, 1) if water_volume > 0 else 0
    
    nl_parts.append(f"- 养殖对象：{fish_info.get('种类', '未知')}，数量{fish_info.get('数量', '未知')}尾，密度{fish_density}尾/m³")
    nl_parts.append("")
    
    # 2. 实时传感器参数
    nl_parts.append("【实时传感器参数】")
    sensor_data = data.get('sensor_data', {})
    all_sensors = [
        f"水温：{sensor_data.get('水温', '未知')}°C",
        f"pH值：{sensor_data.get('pH值', '未知')}",
        f"溶解氧浓度：{sensor_data.get('溶解氧浓度', '未知')}mg/L",
        f"溶解氧饱和度：{sensor_data.get('溶解氧饱和度', '未知')}%",
        f"氧化还原单位：{sensor_data.get('氧化还原单位', '未知')}mV",
        f"氧分压：{sensor_data.get('氧分压', '未知')}Torr",
        f"电导率：{sensor_data.get('电导率', '未知')}uS/cm",
        f"盐度：{sensor_data.get('盐度', '未知')}PSU",
        f"浊度：{sensor_data.get('浊度', '未知')}NTU",
        f"室内温度：{sensor_data.get('室内温度', '未知')}°C",
        f"室内湿度：{sensor_data.get('室内湿度', '未知')}%"
    ]

    # 每行3个参数，提高可读性
    for i in range(0, len(all_sensors), 3):
        nl_parts.append(f"- {', '.join(all_sensors[i:i+3])}")
    nl_parts.append("")
    
    # 3. 近半小时指标趋势
    # nl_parts.append("【近半小时指标趋势】")
    # trends = data.get('sensor_history_trend', {})
    # # 解析时间范围
    # time_list = safe_parse_list(trends.get('时间', '[]'))
    # time_range = f"{time_list[0]}至{time_list[-1]}" if len(time_list)>=2 else "时间未知"
    # nl_parts.append(f"- 监测时段：{time_range}")
    
    # # 解析各指标趋势（使用安全解析函数）
    # indicator_units = {
    #     '溶解氧浓度': 'mg/L',
    #     '水温': '°C',
    #     'pH值': '',
    #     '盐度': 'PSU',
    #     '电导率': 'uS/cm',
    #     '室内湿度': '%',
    #     '溶解氧饱和度': '%',
    #     '氧化还原电位': 'mV',
    #     '氧分压': 'Torr',
    #     '浊度': 'NTU',
    #     '室内温度': '°C'
    # }
    # for indicator, unit in indicator_units.items():
    #     if indicator in trends:
    #         # 安全解析数值列表
    #         values_str = trends[indicator]
    #         values_list = safe_parse_list(values_str)
    #         # 转换为数值（处理可能的空值）
    #         try:
    #             values = [float(v) for v in values_list]
    #         except ValueError:
    #             nl_parts.append(f"- {indicator}：数据格式错误")
    #             continue
    #         # 调用趋势分析函数（之前的analyze_trend）
    #         trend = analyze_trend(values)
    #         nl_parts.append(f"- {indicator}：{trend}{unit}")
    # nl_parts.append("")

    nl_parts.append("【设备状态】")
    device = data.get('device_data', {})
    device_info = [
        f"状态：{device.get('状态', '未知')}",
        f"故障码：{device.get('故障码', '未知')}",
        f"电压：{device.get('电压', '未知')}",
        f"电流：{device.get('电流', '未知')}",
        f"电功率：{device.get('电功率', '未知')}",
        f"用电量：{device.get('用电量', '未知')}",
        f"时间戳：{device.get('时间戳', '未知')}"
    ]
    nl_parts.append(f"- 增氧机：{', '.join(device_info)}")
    nl_parts.append("")

    # 5. 最近开关调节记录
    nl_parts.append("【最近开关调节记录】")
    status_records = data.get('status_records', [])  # 从数据中获取频率调节记录
    # print("status_records",status_records)
    if not status_records:
        nl_parts.append("- 暂无开关调节记录")
    else:
        for idx, record in enumerate(status_records, 1):
            # 解析单条记录的核心信息
            status = record.get('status', '未知')
            # 处理 status：0→关闭，非0→开启；若为“未知”或非数字，保持“未知”
            try:
                # 先将 status 转为数字（兼容 status 是字符串格式的数字，如 "0"）
                status_num = int(status)
                # Python 三元表达式：条件成立取前面值，否则取后面值
                status = "关闭" if status_num == 0 else "开启"
            except (ValueError, TypeError):
                # 若无法转成数字（如 status 是“未知”“异常”等字符串），保持原状态
                pass
            
            start_time = record.get('startTime', '未知')
            end_time = record.get('endTime', '未知')
            duration = record.get('duration', '未知')
            do_stats = record.get('dissolvedOxygen', {})
            # 解析溶解氧列表并分析趋势
            do_list = [item['concentration'] for item in do_stats.get('list', []) if 'concentration' in item]
            do_trend = analyze_trend(do_list) if do_list else "无有效数据"

            # ----------------------------
            # 关键修改：判断 do_list 是否非空，避免索引越界
            # ----------------------------
            if do_list:
                # 有有效数据：取首尾元素显示变化
                do_change_desc = f"{do_list[0]}mg/L->{do_list[-1]}mg/L"
            else:
                # 无有效数据：显示提示，不访问索引
                do_change_desc = "无有效溶解氧数据"
            
            # 组合成自然语言描述
            nl_parts.append(
                f"- 第{idx}次：增氧机{status},（{start_time}至{end_time}，持续{duration}分钟）\n"
                # f"  溶解氧：最高{do_stats.get('max', '未知')}，最低{do_stats.get('min', '未知')}\n"
                # f"  溶解氧：平均{do_stats.get('avg', '未知')}，最高{do_stats.get('max', '未知')}，最低{do_stats.get('min', '未知')}\n"
                f"  趋势：{do_change_desc}【{do_trend}】"
            )
            nl_parts.append("若当前增氧机关闭，且打算开启增氧机，开启时间需要综合考虑")
            
    nl_parts.append("【溶解氧浓度短期预测】")
    predict = data.get('predict_rdo')
    if predict == None:
        nl_parts.append(f"- 暂无数据")   
    else:
        prediction = predict.get('predictions')
        nl_parts.append(f"- 增氧机（{device.get('状态')}）状态下,未来30分钟后溶解氧浓度约为{prediction}mg/L")
    return "\n".join(nl_parts)

TEXT_KNOWLEDGE = """
# 鲤鱼室内循环水养殖溶氧阈值专业知识库
## 一、水质参数与溶氧关系

### 1. 水温影响
- 适宜水温15-25℃：基础溶氧需求5.0-6.0mg/L
- 水温每升高1℃：鲤鱼代谢率提高10-15%，溶氧需求相应增加
- 水温>28℃：溶氧需提高0.5-1.0mg/L
- 水温<15℃：溶氧可适当降低0.3-0.5mg/L
- 温度突变：24小时内变化>3℃时，溶氧需求临时提高0.2-0.3mg/L

### 2. 溶解氧饱和度
- 20℃饱和值: 9.08 mg/L | 25℃: 8.26 mg/L | 30℃: 7.56 mg/L
- 实际应用：饱和度维持70-90%为佳，>95%有气泡病风险

### 3. pH值关联
- 适宜范围7.0-7.5（弱碱性）
- pH<6.5：影响鳃部吸氧效率，溶氧需求提高0.2mg/L
- pH>8.5：溶氧溶解度下降但鱼类耗氧增加，需提高0.3mg/L

### 4. 氧化还原电位(ORP)
- 正常范围：150-250 mV
- ORP<150mV：水质恶化风险，微生物耗氧增加，溶氧需求提高0.3mg/L
- ORP>300mV：可能存在氧化剂污染

### 5. 盐度影响
- 淡水鲤鱼适宜盐度：0.2-1.0 PSU
- 盐度每增加1 PSU：溶氧溶解度下降约2%
- 盐度>3 PSU：鲤鱼应激，溶氧需求提高0.2mg/L

### 6. 氨氮影响
- 安全阈值：氨氮<0.2 mg/L
- 预警阈值：0.2-0.5 mg/L，溶氧需求提高0.2mg/L
- 危险阈值：>0.5 mg/L，溶氧需求提高0.5mg/L

## 二、养殖密度标准

### 密度分级
- 低密度(<35尾/m³)：溶氧需求5.0-5.5mg/L
- 中密度(35-45尾/m³)：溶氧需求5.5-6.0mg/L  
- 高密度(45-55尾/m³)：溶氧需求6.0-6.8mg/L
- 超高密度(>55尾/m³)：溶氧需求≥7.0mg/L

### 密度计算
- 实际密度 = 当前鲤鱼数量 ÷ 1.2m³（固定水体）
- 密度压力系数：每增加5尾/m³，溶氧需求提高0.2mg/L

## 三、室内养殖时间规律

### 日内耗氧周期
**夜间持续耗氧期（20:00-08:00）：**
- 无人工光照，鱼类代谢相对平稳但仍持续耗氧
- 溶氧自然下降速率：0.1-0.3 mg/L/小时
- 增氧机是唯一氧气来源

**白天活动期（08:00-20:00）：**
- 人工光照开启，鱼类活动增加
- 喂食时段（08:00, 14:00）耗氧显著增加
- 喂食后1.5小时内耗氧增加20-30%
- 工作人员活动可能引起鱼类应激

**重点关注时段：**
- 凌晨04:00-06:00：夜间耗氧累积至最低点
- 喂食后1-2小时：消化活动耗氧高峰
- 人工光照开关前后：鱼类活动模式变化

### 季节性影响
**夏季（6-9月）：**
- 室内温度易升高，水温相应上升
- 空调运行可能影响局部水温分布
- 目标范围：5.5-6.5mg/L

**冬季（12-2月）：**
- 室内供暖维持稳定水温
- 增氧可能导致水温损失，需平衡考虑
- 目标范围：4.5-5.5mg/L

**过渡季节：**
- 室内外温差大，通风管理重要
- 目标范围：5.0-6.0mg/L

## 四、鲤鱼行为学特征

### 正常健康行为
- 均匀分布在水体中下层
- 游动姿态平稳有力
- 鳃盖开合规律（20-30次/分钟）
- 摄食积极，反应敏捷
- 对人工光照变化反应平和

### 缺氧预警行为
**初级预警（溶氧5.0-4.0mg/L）：**
- 聚集在进水口或增氧机周围
- 水面探头频率增加
- 游动速度减缓
- 摄食积极性下降

**中度缺氧（溶氧4.0-3.0mg/L）：**
- 明显浮头，嘴巴露出水面
- 呼吸急促，鳃盖开合加快(>40次/分钟)
- 游动无力，失去平衡
- 体色变暗

**严重缺氧（溶氧<3.0mg/L）：**
- 侧翻、翻肚、螺旋游动
- 沉底不动，反应迟钝
- 开始出现死亡

### 室内特有行为
**光照相关行为：**
- 人工光照开启：短暂活跃期
- 持续光照：活动模式趋于稳定
- 突然关灯：可能引起短暂应激

**人工干扰反应：**
- 工作人员靠近：可能聚集期待喂食
- 设备噪音：初期可能惊吓，逐渐适应
- 水体扰动：增氧机附近鱼类聚集

## 五、室内环境因素

### 空气质量
- 通风状况：影响水体与空气的气体交换效率
- 环境湿度：>85%时可能影响增氧机散热

### 人工管理影响
- 喂食管理：定时定量，避免过量
- 换水操作：换水后溶氧可能短暂波动
- 设备维护：定期清洁，保证运行效率

## 七、安全边界标准
- 绝对最低：min≥3.0mg/L（鲤鱼致死线）
- 绝对最高：max≤10.0mg/L（气泡病风险）
- 合理区间：max-min≥0.5mg/L（避免调控频繁）
- 预警阈值：低于目标下限0.5mg/L时需高度关注
"""

def get_indoor_time_period(current_time):
    """获取室内养殖时段分类"""
    hour = current_time.hour
    if 20 <= hour < 8:
        return "夜间持续耗氧期"
    elif 8 <= hour < 12:
        return "上午活动期（喂食后）"
    elif 12 <= hour < 14:
        return "午间稳定期"
    elif 14 <= hour < 16:
        return "下午活动期（喂食后）"
    else:
        return "傍晚过渡期"

def get_season_stage(current_time):
    """获取季节阶段"""
    month = current_time.month
    if month in [6, 7, 8, 9]:
        return "夏季"
    elif month in [12, 1, 2]:
        return "冬季" 
    else:
        return "过渡季节"
    
def build_analysis_context(data):
    print("data",data)
    """构建供大模型分析的上下文，仅呈现原始数据和知识库，不包含硬编码规则判断"""
    parts = []
    
    # 任务引导
    parts.append("【智能溶氧阈值分析任务 - 室内循环水养殖】")
    parts.append("请基于以下室内养殖数据和专业知识库，完成溶氧阈值计算：")
    parts.append("")
    
    # 分析维度说明（室内养殖特点）
    parts.append("【室内养殖分析重点】")
    parts.append("1. 无光合作用 - 溶氧完全依赖增氧设备，需精确控制")
    parts.append("2. 人工环境稳定 - 水温、光照可控，但设备依赖性强")
    parts.append("3. 密度效应显著 - 封闭环境下载鱼量直接影响溶氧消耗")
    parts.append("4. 行为观察重要 - 图像识别是缺氧预警的关键手段")
    parts.append("5. 设备可靠性 - 增氧机故障将直接威胁鱼类生存")
    parts.append("")
    
    # 知识库参考
    parts.append("【室内养殖专业知识库】")
    parts.append(TEXT_KNOWLEDGE)
    parts.append("")
    
   # 当前养殖数据分析
    parts.append("【当前室内养殖状态分析】")
    
    # 养殖基础信息
    weather = data.get('weather_data', {})
    fish_info = data.get("fish_info_data", {})
    fish_count = fish_info.get("数量", 40)
    density = round(fish_count / 1.2, 1)
    current_time = datetime.now()
    
    parts.append("1. 养殖基础信息：")
    parts.append(f"   - 种类：{fish_info.get('种类', '鲤鱼')}（成鱼）")
    parts.append(f"   - 数量：{fish_count}尾 → 养殖密度：{density}尾/m³")
    parts.append(f"   - 当前时间：{current_time.strftime('%Y-%m-%d %H:%M')}")
    parts.append(f"   - 当前天气：{weather.get('天气', '未知')}，室外温度{weather.get('温度', '未知')}°C")
    parts.append(f"   - 时段分类：{get_indoor_time_period(current_time)}")
    parts.append(f"   - 季节阶段：{get_season_stage(current_time)}")
    parts.append("")
    
    # 实时传感器数据
    sensors = data.get("sensor_data", {})
    parts.append("2. 实时环境数据：")
    sensor_list = [
        ("溶解氧浓度", sensors.get("溶解氧浓度", "5.0"), "mg/L"),
        ("溶解氧饱和度", sensors.get("溶解氧饱和度", "70.0"), "%"),
        ("水温", sensors.get("水温", "25.0"), "℃"),
        ("pH值", sensors.get("pH值", "7.4"), ""),
        ("盐度", sensors.get("盐度", "0.2"), "PSU"),
        ("氧化还原单位", sensors.get("氧化还原单位", "0.15"), "mV"),
        ("氧分压", sensors.get("氧分压", "75"), "Torr"),
        ("室内温度", sensors.get("室内温度", "26.0"), "℃"),
        ("室内湿度", sensors.get("室内湿度", "75.0"), "%")
    ]
    for name, val, unit in sensor_list:
        parts.append(f"   - {name}：{val}{unit}")
    parts.append("")
    
   # 历史趋势分析
    parts.append("3. 历史趋势分析（近6小时）：")
    trends = data.get('sensor_history_data', {})
    # 解析时间范围
    time_list = safe_parse_list(trends.get('时间', '[]'))
    time_range = f"{time_list[0]}至{time_list[-1]}" if len(time_list)>=2 else "时间未知"
    parts.append(f"- 监测时段：{time_range}")
    
    # 解析各指标趋势（使用安全解析函数）
    indicator_units = {
        '溶解氧浓度': 'mg/L',
        '水温': '°C',
        'pH值': '',
        '盐度': 'PSU',
        '电导率': 'uS/cm',
        '溶解氧饱和度': '%',
        '氧化还原电位': 'mV',
        '氧分压': 'Torr',
        # '浊度': 'NTU',
        '室内温度': '°C',
        '室内湿度': '%',
    }
    for indicator, unit in indicator_units.items():
        if indicator in trends:
            # 安全解析数值列表
            values_str = trends[indicator]
            values_list = safe_parse_list(values_str)
            # 转换为数值（处理可能的空值）
            try:
                values = [float(v) for v in values_list]
            except ValueError:
                parts.append(f"- {indicator}：数据格式错误")
                continue
            # 调用趋势分析函数（之前的analyze_trend）
            trend = analyze_trend(values)
            parts.append(f"- {indicator}({unit})：{values},【{trend}】")
    parts.append("")
    
    
    # 设备与图像信息
    device = data.get("device_data", {})
    parts.append("4. 设备信息：")
    parts.append(f"   - 增氧机状态：{device.get('状态', '正常')}（故障码：{device.get('error_code', '无')}）")
    parts.append("")
    
     # 输出格式规范
    parts.append("【输出格式规范】")
    parts.append("请严格按照以下JSON格式输出，不包含任何额外文本：")
    parts.append('{')
    parts.append('  "min": 5.0,  # 溶氧下限（1位小数，必须≥3.0）')
    parts.append('  "max": 6.0,  # 溶氧上限（1位小数，必须≤10.0）')
    parts.append('  "reason": "详细分析说明，重点包含："')
    parts.append('         "1. 室内养殖特点考量（无光合作用）"')
    parts.append('         "2. 当前时段耗氧特征分析"')
    parts.append('         "3. 设备依赖性与可靠性评估"')
    parts.append('         "4. 密度与水质参数综合影响"')
    parts.append('}')

    return "\n".join(parts)

def build_save_context(data):
    """构建存储的上下文信息"""
    parts = []
   # 当前养殖数据分析
    parts.append("【当前室内养殖状态分析】")
    
    # 养殖基础信息
    weather = data.get('weather_data', {})
    fish_info = data.get("fish_info_data", {})
    fish_count = fish_info.get("数量", 40)
    density = round(fish_count / 1.2, 1)
    current_time = datetime.now()
    
    parts.append("1. 养殖基础信息：")
    parts.append(f"   - 种类：{fish_info.get('种类', '鲤鱼')}（成鱼）")
    parts.append(f"   - 数量：{fish_count}尾 → 养殖密度：{density}尾/m³")
    parts.append(f"   - 当前时间：{current_time.strftime('%Y-%m-%d %H:%M')}")
    parts.append(f"   - 当前天气：{weather.get('天气', '未知')}，室外温度{weather.get('温度', '未知')}°C")
    parts.append(f"   - 时段分类：{get_indoor_time_period(current_time)}")
    parts.append(f"   - 季节阶段：{get_season_stage(current_time)}")
    parts.append("")
    
    # 实时传感器数据
    sensors = data.get("sensor_data", {})
    parts.append("2. 实时环境数据：")
    sensor_list = [
        ("溶解氧浓度", sensors.get("溶解氧浓度", "5.0"), "mg/L"),
        ("溶解氧饱和度", sensors.get("溶解氧饱和度", "70.0"), "%"),
        ("水温", sensors.get("水温", "25.0"), "℃"),
        ("pH值", sensors.get("pH值", "7.4"), ""),
        ("盐度", sensors.get("盐度", "0.2"), "PSU"),
        ("氧化还原单位", sensors.get("氧化还原单位", "0.15"), "mV"),
        ("氧分压", sensors.get("氧分压", "75"), "Torr"),
        ("室内温度", sensors.get("室内温度", "26.0"), "℃"),
        ("室内湿度", sensors.get("室内湿度", "75.0"), "%")
    ]
    for name, val, unit in sensor_list:
        parts.append(f"   - {name}：{val}{unit}")
    parts.append("")
    
   # 历史趋势分析
    parts.append("3. 历史趋势分析：")
    trends = data.get('sensor_history_data', {})
    # 解析时间范围
    time_list = safe_parse_list(trends.get('时间', '[]'))
    time_range = f"{time_list[0]}至{time_list[-1]}" if len(time_list)>=2 else "时间未知"
    parts.append(f"- 监测时段：{time_range}")
    
    # 解析各指标趋势（使用安全解析函数）
    indicator_units = {
        '溶解氧浓度': 'mg/L',
        '水温': '°C',
        'pH值': '',
        '盐度': 'PSU',
        '电导率': 'uS/cm',
        '溶解氧饱和度': '%',
        '氧化还原电位': 'mV',
        '氧分压': 'Torr',
        # '浊度': 'NTU',
        '室内温度': '°C',
        '室内湿度': '%',
    }
    for indicator, unit in indicator_units.items():
        if indicator in trends:
            # 安全解析数值列表
            values_str = trends[indicator]
            values_list = safe_parse_list(values_str)
            # 转换为数值（处理可能的空值）
            try:
                values = [float(v) for v in values_list]
            except ValueError:
                parts.append(f"- {indicator}：数据格式错误")
                continue
            # 调用趋势分析函数（之前的analyze_trend）
            trend = analyze_trend(values)
            parts.append(f"- {indicator}({unit})：{values},【{trend}】")
    parts.append("")
    
    # 设备与图像信息
    device = data.get("device_data", {})
    parts.append("4. 设备信息：")
    parts.append(f"   - 增氧机状态：{device.get('状态', '正常')}（故障码：{device.get('error_code', '无')}）")
    parts.append("")

    return "\n".join(parts)

def data_to_natural_language_do(data, is_image_valid=True):
    """将多源数据转换为自然语言描述，并整合知识库内容"""
    nl_parts = []
    
    # 1. 引入完整知识库
    nl_parts.append("【养殖知识库】")
    nl_parts.append(TEXT_KNOWLEDGE)
    nl_parts.append("")
    
    # 2. 时间相关判断
    nl_parts.append("【实时时间与场景判断】")
    now = datetime.now()
    current_time = now.strftime("%H:%M")
    current_hour = now.hour + now.minute / 60
    
    # 判断是否在喂食后高耗氧期
    feeding_remark = ""
    if (8.0 <= current_hour <= 9.5) or (18.0 <= current_hour <= 19.5):
        feeding_remark = f"当前时间{current_time}，处于喂食后1.5小时高耗氧期"
    else:
        feeding_remark = f"当前时间{current_time}，非喂食高耗氧期"
    
    # 判断是否在凌晨低溶氧期
    time_period_remark = ""
    if 2.0 <= current_hour <= 6.0:
        time_period_remark = "处于凌晨2:00-6:00低溶氧期，需按知识库提高0.2mg/L"
    elif 14.0 <= current_hour <= 18.0:
        time_period_remark = "处于下午14:00-18:00高温期，溶氧溶解度略降，需提高0.1mg/L"
    else:
        time_period_remark = "当前时段无特殊溶氧调整需求"
    
    nl_parts.append(f"- {feeding_remark}")
    nl_parts.append(f"- {time_period_remark}")
    nl_parts.append("")
    
    # 3. 环境与养殖对象基础信息
    nl_parts.append("【环境与养殖对象基础信息】")
    weather = data.get('weather_data', {})
    nl_parts.append(f"- 天气：{weather.get('天气', '未知')}，室外温度{weather.get('温度', '未知')}°C")
    
    fish_info = data.get('fish_info_data', {})
    fish_quantity = fish_info.get('数量', 0)
    water_volume = 1.2  # 固定水体体积
    fish_density = round(fish_quantity / water_volume, 1) if water_volume > 0 else 0
    
    # 密度判断及规则提示
    density_remark = ""
    if fish_density < 35:
        density_remark = "（密度<35尾/m³，按基础阈值5.0-6.0mg/L）"
    elif 35 <= fish_density <= 45:
        density_remark = "（密度35-45尾/m³，需提高0.1-0.2mg/L）"
    else:
        density_remark = "（密度>45尾/m³，需提高0.3-0.5mg/L）"
    
    nl_parts.append(f"- 养殖对象：{fish_info.get('种类', '未知')}，数量{fish_info.get('数量', '未知')}尾，密度{fish_density}尾/m³ {density_remark}")
    nl_parts.append("")
    
    # 4. 实时传感器参数及规则提示
    nl_parts.append("【实时传感器参数及规则提示】")
    sensor_data = data.get('sensor_data', {})
    
    # 水温及规则提示
    water_temp = sensor_data.get('水温', '未知')
    temp_remark = ""
    try:
        temp_val = float(water_temp)
        if temp_val > 28:
            temp_remark = "（>28℃，需提高0.5-0.6mg/L）"
        elif temp_val < 15:
            temp_remark = "（<15℃，可降低0.2-0.3mg/L）"
        else:
            temp_remark = "（15-25℃，基础范围5.0-6.0mg/L）"
    except (ValueError, TypeError):
        temp_remark = "（无法解析水温数据）"
    
    # pH值及规则提示
    ph_value = sensor_data.get('pH值', '未知')
    ph_remark = ""
    try:
        ph_val = float(ph_value)
        if ph_val < 6.5 or ph_val > 8.5:
            ph_remark = "（超出正常范围，需提高0.2-0.3mg/L）"
        else:
            ph_remark = "（正常范围，无需调整）"
    except (ValueError, TypeError):
        ph_remark = "（无法解析pH数据）"
    
    # 其他关键传感器数据
    all_sensors = [
        f"水温：{water_temp}°C {temp_remark}",
        f"pH值：{ph_value} {ph_remark}",
        f"溶解氧浓度：{sensor_data.get('溶解氧浓度', '未知')}mg/L",
        f"溶解氧饱和度：{sensor_data.get('溶解氧饱和度', '未知')}%",
        f"氧化还原单位：{sensor_data.get('氧化还原单位', '未知')}mV",
        f"氧分压：{sensor_data.get('氧分压', '未知')}Torr",
        f"电导率：{sensor_data.get('电导率', '未知')}uS/cm",
        f"盐度：{sensor_data.get('盐度', '未知')}PSU",
        f"浊度：{sensor_data.get('浊度', '未知')}NTU",
        f"室内温度：{sensor_data.get('室内温度', '未知')}°C",
        f"室内湿度：{sensor_data.get('室内湿度', '未知')}%"
    ]

    # 每行3个参数，提高可读性
    for i in range(0, len(all_sensors), 3):
        nl_parts.append(f"- {', '.join(all_sensors[i:i+3])}")
    nl_parts.append("")
    
    # 5. 传感器历史趋势（简化版）
    nl_parts.append("【近1小时传感器趋势】")
    history_data = data.get('sensor_history_data', {})
    
    # 简单趋势判断函数
    def get_trend(values):
        if not values or len(values) < 3:
            return "数据不足"
        try:
            nums = [float(v) for v in values if v not in ['未知', 'N/A']]
            if len(nums) < 3:
                return "数据不足"
            if nums[-1] > nums[0] * 1.05:
                return "上升"
            elif nums[-1] < nums[0] * 0.95:
                return "下降"
            else:
                return "稳定"
        except ValueError:
            return "数据异常"
    
    # 提取主要指标趋势
    temp_trend = get_trend(history_data.get('水温', []))
    do_trend = get_trend(history_data.get('溶解氧浓度', []))
    ph_trend = get_trend(history_data.get('pH值', []))
    
    nl_parts.append(f"- 水温趋势：{temp_trend}，溶解氧趋势：{do_trend}，pH值趋势：{ph_trend}")
    nl_parts.append("")
    
    # 6. 设备状态
    nl_parts.append("【设备状态】")
    device = data.get('device_data', {})
    device_status = device.get('状态', '未知')
    device_remark = ""
    if device_status != "正常":
        device_remark = "（设备异常，需按知识库提高0.3mg/L）"
    
    device_info = [
        f"状态：{device_status} {device_remark}",
        f"故障码：{device.get('故障码', '未知')}",
        f"电压：{device.get('电压', '未知')}",
        f"电流：{device.get('电流', '未知')}",
        f"电功率：{device.get('电功率', '未知')}"
    ]
    nl_parts.append(f"- 增氧机：{', '.join(device_info)}")
    nl_parts.append("")
    
    # 7. 图像信息提示
    nl_parts.append("【图像观察提示】")
    if is_image_valid:
        nl_parts.append("- 图像有效，请重点观察：")
        nl_parts.append("  - 是否有鱼类浮头现象（若有，需至少提高0.5mg/L）")
        nl_parts.append("  - 鱼类活动是否正常（迟缓可能表示缺氧）")
        nl_parts.append("  - 水体是否有异常颜色或泡沫")
    else:
        nl_parts.append("- 图像无效（空白替代），无法提供视觉参考")
    nl_parts.append("")
    
    # 8. 输出格式要求（强调）
    nl_parts.append("【必须遵守的输出要求】")
    nl_parts.append("- 仅返回JSON格式，不包含任何解释、注释或额外文字")
    nl_parts.append("- JSON必须包含3个字段：")
    nl_parts.append("  1. \"min\"：溶氧下限（保留1位小数，≥3.0mg/L）")
    nl_parts.append("  2. \"max\"：溶氧上限（保留1位小数，≤10.0mg/L，且>min）")
    nl_parts.append("  3. \"reason\"：计算依据（需关联知识库规则+实时数据）")
    nl_parts.append("- 示例：{\"min\":5.2,\"max\":6.2,\"reason\":\"基于成鱼15-25℃+中密度，溶氧5.2-6.2mg/L\"}")
    
    return "\n".join(nl_parts)
    

# 示例用法
if __name__ == "__main__":
    # 示例数据（与您提供的格式一致）
    sample_data = {
        'weather_data': {'天气': '中雨', '温度': '23'},
        'sensor_data': {
            '水温': '25.61', 'pH值': '7.56', '溶解氧浓度': '6.16',
            '溶解氧饱和度': '75.43', '氧化还原单位': '44.4', '氧分压': '116.18',
            '电导率': '313.56', '盐度': '0.15', '浊度': '0.61',
            '室内温度': '29.1', '室内湿度': '70.6'
        },
        'sensor_history_trend': {
            '溶解氧浓度': '[5.05, 5.03, 5.01, 5.06, 5.15, 5.34, 5.48, 5.71, 5.88, 5.96, 6.05, 6.15, 6.25, 6.28, 6.34, 6.34, 6.43, 6.45, 6.47, 6.51, 6.38, 6.4, 6.32, 6.23]',
            '水温': '[25.84, 25.83, 25.82, 25.8, 25.78, 25.76, 25.75, 25.73, 25.72, 25.71, 25.71, 25.7, 25.69, 25.68, 25.67, 25.67, 25.66, 25.65, 25.64, 25.64, 25.63, 25.62, 25.62, 25.62]',
            'pH值': '[7.36, 7.67, 7.58, 7.72, 7.61, 7.83, 7.75, 8.13, 7.8, 8.17, 8.1, 7.78, 7.54, 8.11, 8.06, 8.08, 7.97, 8.18, 8, 8.23, 7.91, 8.13, 8.17, 7.75]',
            '盐度': '[0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15]',
            '电导率': '[314.09, 314.69, 314.69, 314.47, 314.47, 314.27, 314.12, 314.01, 314.11, 314.51, 314.42, 314.26, 314.26, 314.19, 314.21, 314.24, 314.3, 314.3, 313.9, 314.08, 313.81, 314.09, 314.1, 313.56]',
            '室内湿度': '[67.2, 64.1, 62.7, 61.6, 61.7, 62.7, 63.2, 64, 68, 69.2, 69.9, 70.2, 69, 70.1, 70.3, 70.4, 67.5, 69.5, 70.2, 70.5, 70.4, 68.6, 70.2, 70.6]',
            '溶解氧饱和度': '[62.17, 61.87, 61.55, 62.23, 63.26, 65.6, 67.29, 70.12, 72.13, 73.2, 74.24, 75.42, 76.65, 76.97, 77.78, 77.7, 78.8, 79.07, 79.36, 79.73, 78.15, 78.43, 77.39, 76.29]',
            '氧化还原电位': '[43.19, -75.63, -30.53, -37.5, -30.7, -79.69, -32.91, -88.52, -31.82, -92.5, -202.66, -6.83, 45.54, -84.87, -207.07, -81.91, -32.83, -83.7, -34.49, -83.73, -28.17, -85.17, -226.69, -4.6]',
            '氧分压': '[95.72, 95.26, 94.77, 95.81, 97.41, 101, 103.62, 107.98, 111.08, 112.73, 114.33, 116.14, 118.04, 118.53, 119.78, 119.66, 121.37, 121.78, 122.23, 122.8, 120.37, 120.79, 119.21, 117.51]',
            '浊度': '[1.12, 1.16, 1.86, 1.01, 1.11, 1.61, 0.93, 1.19, 1.57, 1.18, 1.03, 1.24, 1.21, 1.66, 1, 1.44, 0.72, 1.11, 1.53, 1.08, 2.08, 1.54, 0.84, 0.89]',
            '室内温度': '[30, 29.8, 29.5, 29.2, 29, 29, 29, 28.9, 29, 29.1, 29.1, 29.2, 29.2, 29.2, 29.2, 29.3, 29.2, 29.1, 29.2, 29.2, 29.2, 29.2, 29.1, 29.2]',
            '时间': '[2025/7/28 21:53:57, 2025/7/28 21:58:27, 2025/7/28 22:03:36, 2025/7/28 22:08:25, 2025/7/28 22:13:36, 2025/7/28 22:18:27, 2025/7/28 22:23:36, 2025/7/28 22:28:26, 2025/7/28 22:33:36, 2025/7/28 22:38:27, 2025/7/28 22:43:36, 2025/7/28 22:48:26, 2025/7/28 22:53:35, 2025/7/28 22:58:26, 2025/7/28 23:03:36, 2025/7/28 23:08:27, 2025/7/28 23:13:36, 2025/7/28 23:18:27, 2025/7/28 23:23:36, 2025/7/28 23:28:26, 2025/7/28 23:33:36, 2025/7/28 23:38:27, 2025/7/28 23:43:36, 2025/7/28 23:48:26]'
        },
        'predict_rdo': None,
        'device_status': {
            '状态': '关闭', '故障码': '0', '电压': '223 V',
            '电流': '0 A', '电功率': '0 W', '用电量': '71310 kWh',
            '时间戳': '2025/7/28 23:49:25'
        },
        'fish_info_data': {'种类': '鲤鱼', '数量': 45}
    }
    
    # 转换为自然语言
    natural_language = data_to_natural_language(sample_data)
    print(natural_language)