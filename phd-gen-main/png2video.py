import cv2
import os
import argparse
from pathlib import Path

def images_to_video(image_folder, output_video_path, fps=10, sort_by_name=True):
    """
    将文件夹中的图片转换为视频
    
    Args:
        image_folder: 图片文件夹路径
        output_video_path: 输出视频文件路径
        fps: 视频帧率（默认为10）
        sort_by_name: 是否按文件名排序（默认True）
    """
    
    # 支持的图片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
    
    # 获取文件夹中所有图片
    images = []
    for ext in image_extensions:
        images.extend(Path(image_folder).glob(f'*{ext}'))
        images.extend(Path(image_folder).glob(f'*{ext.upper()}'))
    
    if not images:
        print(f"错误：在文件夹 {image_folder} 中未找到图片")
        return False
    
    # 排序图片
    if sort_by_name:
        images.sort(key=lambda x: x.name)  # 按文件名排序
    else:
        images.sort(key=lambda x: x.stat().st_mtime)  # 按修改时间排序
    
    # 读取第一张图片获取尺寸
    first_img = cv2.imread(str(images[0]))
    if first_img is None:
        print(f"错误：无法读取图片 {images[0]}")
        return False
    
    height, width, _ = first_img.shape
    
    # 定义视频编码器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 或使用 'XVID' 用于avi格式
    video_writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    # 逐张处理图片
    for i, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"警告：跳过无法读取的图片 {img_path}")
            continue
        
        # 如果图片尺寸不一致，进行缩放
        if img.shape[1] != width or img.shape[0] != height:
            img = cv2.resize(img, (width, height))
        
        video_writer.write(img)
        
        # 打印进度
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1}/{len(images)} 张图片")
    
    # 释放资源
    video_writer.release()
    print(f"视频已保存到: {output_video_path}")
    print(f"总图片数: {len(images)}")
    print(f"视频时长: {len(images)/fps:.2f} 秒")
    print(f"帧率: {fps} fps")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='将文件夹中的图片转换为视频')
    parser.add_argument('--input_folder', help='输入图片文件夹路径',default="/root/autodl-tmp/HUGSIM/output/benckmark/out/nuscenesltf/scene-0661_medium_00/scene_0661_tracks_converted_using_for_PHD_Gen_processed/scene_0661_tracks_converted_using_for_PHD_Gen_processed_test_ego_car_1_frames/CAM_FRONT")
    parser.add_argument('-o', '--output', help='输出视频文件路径（默认：同目录下的output.mp4）')
    parser.add_argument('-f', '--fps', type=int, default=10, help='视频帧率（默认：10）')
    parser.add_argument('--no-sort', action='store_true', help='不按文件名排序，按修改时间排序')
    
    args = parser.parse_args()
    
    # 设置输出路径
    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join(args.input_folder, 'output.mp4')
    
    # 确保输出目录存在
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    
    # 转换视频
    success = images_to_video(
        args.input_folder,
        output_path,
        fps=args.fps,
        sort_by_name=not args.no_sort
    )
    
    if not success:
        exit(1)


if __name__ == '__main__':
    main()