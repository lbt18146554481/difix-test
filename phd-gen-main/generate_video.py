import os
import cv2
from glob import glob

# 输入输出路径
input_dir = "/root/autodl-tmp/HUGSIM/output/nusc_scene/scene-0661/images/CAM_FRONT"
output_path = "/root/autodl-tmp/HUGSIM/output/nusc_scene/scene-0661/cam_front.mp4"

# nuScenes 前视相机频率
fps = 12

# 获取所有图片并排序
image_files = sorted(
    glob(os.path.join(input_dir, "*.jpg")) +
    glob(os.path.join(input_dir, "*.png"))
)

if not image_files:
    raise FileNotFoundError(f"未在 {input_dir} 找到图片")

# 读取首帧获取尺寸
first_frame = cv2.imread(image_files[0])
height, width = first_frame.shape[:2]

# 初始化视频写入器
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# 逐帧写入
for idx, img_path in enumerate(image_files):
    frame = cv2.imread(img_path)
    if frame is None:
        print(f"跳过无法读取的图片: {img_path}")
        continue
    if frame.shape[:2] != (height, width):
        frame = cv2.resize(frame, (width, height))
    writer.write(frame)
    if (idx + 1) % 50 == 0:
        print(f"已处理 {idx + 1}/{len(image_files)} 帧")

writer.release()
print(f"视频已保存: {output_path}")
print(f"总帧数: {len(image_files)}, FPS: {fps}, 时长: {len(image_files)/fps:.2f} 秒")
