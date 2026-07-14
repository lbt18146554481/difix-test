import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

# 加载action.json文件
def load_action_json(json_file_path):
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    return data

# 加载原始JSON文件
def load_original_json(json_file_path):
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    return data

# 从action.json中提取xy轨迹
def extract_action_trajectory(action_data):
    x = []
    y = []
    timestamps = []
    
    for item in action_data:
        # 提取ego_pos的[0][2]作为xy
        ego_pos = item.get('ego_pos', [])
        if ego_pos:
            # 假设ego_pos是一个包含位置信息的列表
            # 使用ego_pos作为位置数据
            if len(ego_pos) >= 3:
                x.append(ego_pos[0])
                y.append(ego_pos[2])
                timestamps.append(item.get('timestamp', 0))
    
    return x, y, timestamps

# 从原始JSON文件中提取xy轨迹
def extract_original_trajectory(original_data):
    x = []
    y = []
    timestamps = []
    
    for item in original_data:
        # 跳过初始时间戳为0的数据
        if item.get('timestamp', 0) == 0.0:
            continue
        
        # 获取车辆名称
        if 'position_info' in item:
            vehicle_name = list(item['position_info'].keys())[0]
            position_info = item['position_info'][vehicle_name]
            if 'x' in position_info and 'y' in position_info:
                x.append(position_info['x'])
                y.append(position_info['y'])
                timestamps.append(item.get('timestamp', 0))
    
    return x, y, timestamps

# 绘制轨迹对比图
def plot_trajectory_comparison(action_x, action_y, original_x, original_y, output_path='trajectory_comparison.png'):
    # 创建画布
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle('Trajectory Comparison', fontsize=16)
    
    # 轨迹对齐：将原始数据起点与action数据起点对齐
    if action_x and action_y and original_x and original_y:
        # 计算偏移量
        offset_x = action_x[0] - original_x[0]
        offset_y = action_y[0] - original_y[0]
        
        # 应用偏移量到原始数据
        aligned_original_x = [x + offset_x for x in original_x]
        aligned_original_y = [y + offset_y for y in original_y]
        
        # 绘制对齐后的原始轨迹
        ax.plot(aligned_original_x, aligned_original_y, 'b-', linewidth=2, label='Original Trajectory (Aligned)')
    else:
        # 如果数据不完整，直接绘制原始数据
        aligned_original_x = original_x
        aligned_original_y = original_y
        ax.plot(aligned_original_x, aligned_original_y, 'b-', linewidth=2, label='Original Trajectory')
    
    # 绘制action轨迹
    ax.plot(action_x, action_y, 'r-', linewidth=2, label='Action Trajectory')
    
    # 标记起点和终点
    if aligned_original_x and aligned_original_y:
        ax.plot(aligned_original_x[0], aligned_original_y[0], 'bo', markersize=10, label='Original Start (Aligned)')
        ax.plot(aligned_original_x[-1], aligned_original_y[-1], 'bs', markersize=10, label='Original End (Aligned)')
    
    if action_x and action_y:
        ax.plot(action_x[0], action_y[0], 'ro', markersize=10, label='Action Start')
        ax.plot(action_x[-1], action_y[-1], 'rs', markersize=10, label='Action End')
    
    # 设置图表属性
    ax.set_title('XY Trajectory Comparison')
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    ax.grid(True, linestyle='--', alpha=0.7)
    ax.legend()
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    
    # 调整轴范围，确保所有点都可见
    all_x = action_x + aligned_original_x
    all_y = action_y + aligned_original_y
    if all_x and all_y:
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        x_pad = (x_max - x_min) * 0.1
        y_pad = (y_max - y_min) * 0.1
        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
    
    # 保存图表
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"轨迹对比图已保存到: {output_path}")
    
    # 显示图表
    plt.show()

# 主函数
def main():
    # 文件路径
    action_json_path = '/root/autodl-tmp/HUGSIM/actions.json'
    original_json_path = '/root/autodl-tmp/openapi-sdk-python/acc_steer_data/14804_59952_1.json'
    output_path = 'trajectory_comparison.png'
    
    # 加载数据
    action_data = load_action_json(action_json_path)
    original_data = load_original_json(original_json_path)
    
    # 提取轨迹
    action_x, action_y, action_timestamps = extract_action_trajectory(action_data)
    original_x, original_y, original_timestamps = extract_original_trajectory(original_data)
    
    # 打印轨迹信息
    print(f"Action trajectory points: {len(action_x)}")
    print(f"Original trajectory points: {len(original_x)}")
    
    # 绘制轨迹对比图
    plot_trajectory_comparison(action_x, action_y, original_x, original_y, output_path)

if __name__ == '__main__':
    main()
