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

# 从action.json中提取数据
def extract_action_data(action_data):
    x = []
    y = []
    timestamps = []
    phis = []
    velocities = []
    
    for item in action_data:
        # 提取位置
        ego_pos = item.get('ego_pos', [])
        if len(ego_pos) >= 3:
            x.append(ego_pos[0])
            y.append(ego_pos[2])
        
        # 提取时间戳
        timestamps.append(item.get('timestamp', 0))
        
        # 提取偏航角
        phi = item.get('phi', 0.0)
        phis.append(phi)
        
        # 提取速度
        u = item.get('u', 0.0)
        velocities.append(u)
    
    return x, y, timestamps, phis, velocities

# 从原始JSON文件中提取数据
def extract_original_data(original_data):
    x = []
    y = []
    timestamps = []
    phis = []
    velocities = []
    
    for item in original_data:
        # 提取位置
        if 'position_info' in item:
            vehicle_name = list(item['position_info'].keys())[0]
            position_info = item['position_info'][vehicle_name]
            if 'x' in position_info and 'y' in position_info:
                x.append(position_info['x'])
                y.append(position_info['y'])
        
        # 提取时间戳
        timestamps.append(item.get('timestamp', 0))
        
        # 提取偏航角
        if 'position_info' in item:
            vehicle_name = list(item['position_info'].keys())[0]
            position_info = item['position_info'][vehicle_name]
            if 'phi' in position_info:
                phis.append(position_info['phi'])
        
        # 提取速度
        if 'moving_info' in item:
            vehicle_name = list(item['moving_info'].keys())[0]
            moving_info = item['moving_info'][vehicle_name]
            if 'u' in moving_info:
                velocities.append(moving_info['u'])
    
    return x, y, timestamps, phis, velocities

# 计算理论位置（使用与hug_sim.py相同的公式）
def calculate_theoretical_position(initial_x, initial_y, timestamps, velocities, phis):
    x = [initial_x]
    y = [initial_y]
    
    for i in range(1, len(timestamps)):
        # 计算时间差
        dt = timestamps[i] - timestamps[i-1]
        if dt <= 0:
            x.append(x[-1])
            y.append(y[-1])
            continue
        
        # 使用hug_sim.py中的公式计算位置更新
        # self.vab[0] = self.vab[0] + self.velo * np.sin(theta) * self.dt
        # self.vab[1] = self.vab[1] + self.velo * np.cos(theta) * self.dt
        theta = phis[i-1]  # 使用前一时刻的偏航角
        velo = velocities[i-1]  # 使用前一时刻的速度
        
        delta_x = velo * np.sin(theta) * dt
        delta_y = velo * np.cos(theta) * dt
        
        x.append(x[-1] + delta_x)
        y.append(y[-1] + delta_y)
    
    return x, y

# 绘制轨迹对比图
def plot_trajectory_comparison(action_x, action_y, original_x, original_y, theoretical_x, theoretical_y, output_path='trajectory_analysis.png'):
    # 创建画布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle('Trajectory Analysis', fontsize=16)
    
    # 绘制原始轨迹和action轨迹
    ax1.plot(original_x, original_y, 'b-', linewidth=2, label='Original Trajectory')
    ax1.plot(action_x, action_y, 'r-', linewidth=2, label='Action Trajectory')
    ax1.plot(theoretical_x, theoretical_y, 'g--', linewidth=2, label='Theoretical Trajectory')
    
    # 标记起点和终点
    if original_x and original_y:
        ax1.plot(original_x[0], original_y[0], 'bo', markersize=10, label='Original Start')
        ax1.plot(original_x[-1], original_y[-1], 'bs', markersize=10, label='Original End')
    
    if action_x and action_y:
        ax1.plot(action_x[0], action_y[0], 'ro', markersize=10, label='Action Start')
        ax1.plot(action_x[-1], action_y[-1], 'rs', markersize=10, label='Action End')
    
    if theoretical_x and theoretical_y:
        ax1.plot(theoretical_x[0], theoretical_y[0], 'go', markersize=10, label='Theoretical Start')
        ax1.plot(theoretical_x[-1], theoretical_y[-1], 'gs', markersize=10, label='Theoretical End')
    
    # 设置图表属性
    ax1.set_title('Trajectory Comparison')
    ax1.set_xlabel('X Position (m)')
    ax1.set_ylabel('Y Position (m)')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    
    # 绘制位置误差图
    if len(action_x) == len(original_x):
        error_x = [abs(action_x[i] - original_x[i]) for i in range(len(action_x))]
        error_y = [abs(action_y[i] - original_y[i]) for i in range(len(action_y))]
        time = [i for i in range(len(action_x))]
        
        ax2.plot(time, error_x, 'r-', linewidth=2, label='X Error')
        ax2.plot(time, error_y, 'b-', linewidth=2, label='Y Error')
        ax2.set_title('Position Error Over Time')
        ax2.set_xlabel('Time Step')
        ax2.set_ylabel('Error (m)')
        ax2.grid(True, linestyle='--', alpha=0.7)
        ax2.legend()
    
    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # 保存图表
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"轨迹分析图已保存到: {output_path}")
    
    # 显示图表
    plt.show()

# 绘制偏航角和速度对比图
def plot_state_comparison(action_phis, original_phis, action_velocities, original_velocities, output_path='state_comparison.png'):
    # 创建画布
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle('State Comparison', fontsize=16)
    
    # 绘制偏航角对比
    time = [i for i in range(len(action_phis))]
    ax1.plot(time, action_phis, 'r-', linewidth=2, label='Action Phi')
    ax1.plot(time[:len(original_phis)], original_phis, 'b-', linewidth=2, label='Original Phi')
    ax1.set_title('Yaw Angle Comparison')
    ax1.set_xlabel('Time Step')
    ax1.set_ylabel('Yaw Angle (rad)')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()
    
    # 绘制速度对比
    ax2.plot(time, action_velocities, 'r-', linewidth=2, label='Action Velocity')
    ax2.plot(time[:len(original_velocities)], original_velocities, 'b-', linewidth=2, label='Original Velocity')
    ax2.set_title('Velocity Comparison')
    ax2.set_xlabel('Time Step')
    ax2.set_ylabel('Velocity (m/s)')
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()
    
    # 调整布局
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    
    # 保存图表
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"状态对比图已保存到: {output_path}")
    
    # 显示图表
    plt.show()

# 主函数
def main():
    # 文件路径
    action_json_path = 'actions.json'
    original_json_path = '/root/autodl-tmp/openapi-sdk-python/acc_steer_data/14804_59952_1.json'
    
    # 加载数据
    action_data = load_action_json(action_json_path)
    original_data = load_original_json(original_json_path)
    
    # 提取数据
    action_x, action_y, action_timestamps, action_phis, action_velocities = extract_action_data(action_data)
    original_x, original_y, original_timestamps, original_phis, original_velocities = extract_original_data(original_data)
    
    # 计算理论位置
    if action_x and action_y and action_timestamps and action_phis and action_velocities:
        initial_x = action_x[0]
        initial_y = action_y[0]
        theoretical_x, theoretical_y = calculate_theoretical_position(
            initial_x, initial_y, action_timestamps, action_velocities, action_phis
        )
    else:
        theoretical_x, theoretical_y = [], []
    
    # 打印数据信息
    print(f"Action data points: {len(action_x)}")
    print(f"Original data points: {len(original_x)}")
    print(f"Theoretical data points: {len(theoretical_x)}")
    
    # 绘制轨迹对比图
    plot_trajectory_comparison(action_x, action_y, original_x, original_y, theoretical_x, theoretical_y)
    
    # 绘制状态对比图
    plot_state_comparison(action_phis, original_phis, action_velocities, original_velocities)

if __name__ == '__main__':
    main()
