import json
import matplotlib.pyplot as plt
import numpy as np

# 读取方向盘数据
steer_data_path = r'/root/autodl-tmp/HUGSIM/steer_data.json'
with open(steer_data_path, 'r', encoding='utf-8') as f:
    steer_data = json.load(f)

# 提取数据
timestamps = []
steer_angles = []
steer_rates = []

for item in steer_data:
    timestamps.append(item['timestamp'])
    steer_angles.append(item['steer_angle'])
    steer_rates.append(item['steer_rate'])

# 将弧度转换为角度（1弧度 = 180/π 度）
steer_angles_deg = [angle * 180 / np.pi for angle in steer_angles]
steer_rates_deg = [rate * 180 / np.pi for rate in steer_rates]

# 绘制曲线图
plt.figure(figsize=(12, 6))

# 绘制方向盘角度曲线
plt.subplot(2, 1, 1)
plt.plot(timestamps, steer_angles_deg, marker='o', markersize=2, linestyle='-', linewidth=1, color='blue')
plt.title('Steer Angle vs Time')
plt.ylabel('Steer Angle (°)')
plt.grid(True, alpha=0.3)

# 绘制方向盘变化率曲线
plt.subplot(2, 1, 2)
plt.plot(timestamps, steer_rates_deg, marker='o', markersize=2, linestyle='-', linewidth=1, color='red')
plt.title('Steer Rate vs Time')
plt.xlabel('Time (s)')
plt.ylabel('Steer Rate (°/s)')
plt.grid(True, alpha=0.3)

plt.tight_layout()

# 保存图表
output_path = r'/root/autodl-tmp/HUGSIM/steer_plots.png'
plt.savefig(output_path)
print(f"图表已保存到: {output_path}")

# 显示图表
plt.show()