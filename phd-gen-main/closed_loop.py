import sys
import os
from PIL import Image
import torch
from pyarrow import json_
sys.path.append(os.getcwd())
# Soft-fail legacy absolute paths from previous machines
for _p in (
    r"/root/autodl-tmp/HUGSIM/sim",
    r"/root/autodl-tmp/HUGSIM/submodules/simple-knn",
    r"/root/autodl-tmp/HUGSIM/submodules/simple-knn/simple-knn",
):
    if os.path.isdir(_p):
        sys.path.append(_p)
# Current repo layout
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.append(_REPO_ROOT)
sys.path.append(os.path.join(_REPO_ROOT, "sim"))
sys.path.append(os.path.join(_REPO_ROOT, "submodules", "simple-knn"))
import gymnasium
import hugsim_env
from argparse import ArgumentParser
from sim.utils.sim_utils import traj2control, traj_transform_to_global
import pickle
import json
import pickle
from sim.utils.launch_ad import launch, check_alive
from omegaconf import OmegaConf
import open3d as o3d
from sim.utils.score_calculator import hugsim_evaluate
import numpy as np
from moviepy import ImageSequenceClip
import random

def to_video(observations, output_path,save_frames=True):
    frames = []
    for frame_idx, obs in enumerate(observations):
        row1 = np.concatenate([obs['CAM_FRONT_LEFT'], obs['CAM_FRONT'], obs['CAM_FRONT_RIGHT']], axis=1)
        row2 = np.concatenate([obs['CAM_BACK_RIGHT'], obs['CAM_BACK'], obs['CAM_BACK_LEFT']], axis=1)
        frame = np.concatenate([row1, row2], axis=0)
        frames.append(frame)
    
    clip = ImageSequenceClip(frames, fps=10)
    clip.write_videofile(output_path)
        
    # 创建文件夹保存每一帧的摄像头图片
    import os
    from PIL import Image

    output_dir = os.path.dirname(output_path)
    video_name = os.path.splitext(os.path.basename(output_path))[0]
    frames_dir = os.path.join(output_dir, f"{video_name}_frames")
    os.makedirs(frames_dir, exist_ok=True)
    print(f"[to_video] saved video: {output_path}")
    print(f"[to_video] frames_dir: {os.path.abspath(frames_dir)}")
    if not save_frames:
        return frames_dir

    # 定义相机列表
    cameras = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 
            'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT']

    # 为每个相机创建子文件夹
    for cam_name in cameras:
        cam_dir = os.path.join(frames_dir, cam_name)
        os.makedirs(cam_dir, exist_ok=True)

    # 保存每一帧的6个摄像头图片
    for frame_idx, obs in enumerate(observations):
        for cam_name in cameras:
            # 图片保存在对应相机的子文件夹中
            frame_filename = os.path.join(frames_dir, cam_name, f"{video_name}_frame{frame_idx:04d}.png")
            # 使用PIL保存图片（PIL使用RGB格式，不需要转换）
            img = Image.fromarray(obs[cam_name])
            img.save(frame_filename)

    print(f"每一帧图片已保存到: {frames_dir}")
    # print(f"相机子文件夹: {', '.join(cameras)}")
    print(f"视频已保存到: {output_path}")
    return frames_dir

def rotate_coords_clockwise2(x, y, phi):        
    x_new = x * np.cos(phi) + y * np.sin(phi)
    y_new = -x * np.sin(phi) + y * np.cos(phi)
    return x_new, y_new


def extract_other_vehicles(frame_data):

    """
    从帧数据中提取其他车辆（周车）信息
    
    Args:
        frame_data: 包含车辆信息的帧数据
    
    Returns:
        其他车辆信息列表
    """
    other_vehicles = []
    for vehicle_name in frame_data['control_info'].keys():
        if '测试' not in vehicle_name:
            # 提取其他车辆的位置和速度信息
            x = 0.0
            y = 0.0
            z = 0.0
            phi_other = 0.0
            u_other = 0.0
            car_name = ""
            
            if 'position_info' in frame_data and vehicle_name in frame_data['position_info']:
                pos_info = frame_data['position_info'][vehicle_name]
                x = pos_info.get('x', 0.0)
                y = pos_info.get('y', 0.0)
                z = pos_info.get('z', 0.0)
                phi_other = pos_info.get('phi', 0.0)
            
            if 'moving_info' in frame_data and vehicle_name in frame_data['moving_info']:
                u_other = frame_data['moving_info'][vehicle_name].get('u', 0.0)
            
            # 确定car_name
            if '2' in vehicle_name:
                car_name = 'car2'
            elif '1' in vehicle_name:
                car_name = 'car1'
            else:
                car_name = 'car2'
            agent_name = vehicle_name
            other_vehicles.append([x, y, z, phi_other, u_other, car_name, "QianXingController",agent_name])
    return other_vehicles
def reshape_control_data(control_data, test_car_name):
    reshape_control_data = []
    for item in control_data:
        car_names = item['car_names']
        if test_car_name not in car_names:
            break
        data_per_time = {}
        data_per_time['relative_time'] = item['relative_time']
        data_per_time['car_names'] = item['car_names']
        data_per_time['timestamp'] = item['timestamp']  # 时间戳（秒）
        data_per_time['x'] = item[test_car_name].get('x', 0.0)
        data_per_time['y'] = item[test_car_name].get('y', 0.0)
        data_per_time['z'] = item[test_car_name].get('z', 0.0)
        data_per_time['acc'] = item[test_car_name].get('lon_acc', 0.0)
        data_per_time['ste_wheel'] = item[test_car_name].get('ste_wheel', 0.0)
        data_per_time['phi'] = item[test_car_name].get('phi', 0.0)
        data_per_time['u'] = item[test_car_name].get('u', 0.0)
        data_per_time['test_car_name'] = test_car_name
        
        data_per_time['other_vehicles'] ={}
        for car_name in item['car_names']:
            if car_name != test_car_name:
                data_per_time['other_vehicles'][car_name] = item[car_name]
        number = random.random()
        

        reshape_control_data.append(data_per_time)
    return reshape_control_data
def read_json(json_file_path, realcar_folder=None):
    # 从3DRealCar文件夹下随机选择一个以"2024"开头的子文件夹（排除最后一个）
    realcar_folder = (
        realcar_folder
        or os.environ.get("REALCAR_PATH")
        or os.environ.get("HUGSIM_REALCAR")
        or '/root/autodl-tmp/HUGSIM/3DRealCar'
    )

    # 获取所有以"2024"开头的子文件夹
    if not os.path.isdir(realcar_folder):
        raise FileNotFoundError(f"3DRealCar folder not found: {realcar_folder}")
    subfolders = [d for d in os.listdir(realcar_folder)
                 if os.path.isdir(os.path.join(realcar_folder, d)) and d.startswith('2024')]

    if not subfolders:
        print(f"在文件夹 {realcar_folder} 中没有找到以'2024'开头的子文件夹")
        raise FileNotFoundError(f"没有找到以'2024'开头的子文件夹 in {realcar_folder}")

    # 排除最后一个子文件夹
    if len(subfolders) > 1:
        subfolders = subfolders[:-1]

    # 在1到N之间取随机数
    N = len(subfolders)

    control_data = []

    with open(json_file_path, 'r') as f:
        json_data = json.load(f)
        json_start_time = json_data[0]['timestamp']
        # 将JSON数据中的时间戳转换为相对于开始时间的秒数
        for item in json_data:
            data_per_time = {}
            data_per_time['relative_time'] = item['timestamp'] - json_start_time
            data_per_time['timestamp'] = item['timestamp']  # 时间戳（秒）
            car_names = [vehicle_name for vehicle_name in item['position_info'].keys()]
            data_per_time['car_names'] = car_names
            for car_name in car_names:
                if 'control_info' in item and car_name in item['control_info']:
                    acc = item['control_info'][car_name].get('lon_acc', 0.0)
                    ste_wheel = item['control_info'][car_name].get('ste_wheel', 0.0)
                else:
                    acc = 0.0
                    ste_wheel = 0.0
                phi = item['position_info'][car_name].get('phi', 0.0) if 'position_info' in item and car_name in item['position_info'] else 0.0
                x = item['position_info'][car_name].get('x', 0.0) if 'position_info' in item and car_name in item['position_info'] else 0.0
                y = item['position_info'][car_name].get('y', 0.0) if 'position_info' in item and car_name in item['position_info'] else 0.0
                z = item['position_info'][car_name].get('z', 0.0) if 'position_info' in item and car_name in item['position_info'] else 0.0
                u = 0.0
                if 'moving_info' in item and car_name in item['moving_info']:
                    u = item['moving_info'][car_name].get('u', 0.0)
                # Prefer an explicit load_car_name if the trajectory provides one
                if 'load_car_name' in item['position_info'][car_name]:
                    load_car_name = item['position_info'][car_name]['load_car_name']
                else:
                    random_index = random.randint(1, N)
                    load_car_name = subfolders[random_index - 1]
                new_x, new_y = rotate_coords_clockwise2(x, y, 0)
                data_per_time[car_name]={
                    'x': new_x,
                    'y': new_y,
                    'z': z,
                    'lon_acc': acc,
                    'ste_wheel': ste_wheel,
                    'phi': phi,
                    'u': u,
                    'load_car_name': load_car_name,
                    'agent_name':car_name
                }
            control_data.append(data_per_time)
    return control_data


def find_nearest_control_data(current_time_diff, control_data):
        """
        找到与当前时间差最接近的控制数据
        
        Args:
            current_time_diff: 当前时间到开始时间的时间差（秒）
            control_data: 控制数据列表，每个元素包含relative_time字段
        
        Returns:
            对应的控制数据
        """
        if not control_data:
            return None
        
        min_time_diff = float('inf')
        nearest_control = None
        
        for control in control_data:
            time_diff = abs(control['relative_time'] - current_time_diff)
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                nearest_control = control
        
        return nearest_control   
def create_gym_env(cfg, output,control_data,test_car_name,basename,save_frames=True, max_frames=60):
    other_vehicles_initial_info = control_data[0].get('other_vehicles', [])
    ego_initial_info = {
        'x': control_data[0]['x'],
        'y': control_data[0]['y'],
        'z': control_data[0]['z'],
        'phi': control_data[0]['phi'],
        'u': control_data[0]['u'],
        'test_car_name':control_data[0]['test_car_name'],
    }
    # ======================================================================================================================================
    # ======================================================================================================================================
    env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output, ego_initial_info=ego_initial_info, other_vehicles_initial_info=other_vehicles_initial_info)

    observations_save, infos_save = [], []
    actions_save = []  # 存储每个时间戳的action
    # 获取初始帧的other_vehicles信息用于reset
    obs, info = env.reset(options = {'other_vehicles': other_vehicles_initial_info})
    # observations_save.append(obs['rgb'])
    # infos_save.append(info)
    done = False
    cnt = 0
    save_data = {'type': 'closeloop', 'frames': []}
    # print('Ready for simulation')

    count =0
    total_pfs = min(len(control_data), max_frames if max_frames and max_frames > 0 else len(control_data))
    first =True
    while not done:
        count+=1

        # if (obs is None or info is None) and first:
        #     first = False
        #     obs, info = env.reset(options={'other_vehicles': initial_other_vehicles})
        
        
        if count > total_pfs:
            break
        # print(count)

        # print('ego pose', info['ego_pos'])

        # 获取当前仿真时间（从info中获取，单位秒）
        sim_time = info['timestamp']
        
        # 动态计算目前时间到开始时间的时间间隔t
        current_time_diff = sim_time
        
        # 寻找json中哪个时间戳和开始时间戳的时间差和t最近
        control = find_nearest_control_data(current_time_diff, control_data)
        
        if control:
            acc = control['acc']
            steer_rate = 0 #-1 * control['steer_rate']  # 保持负号转换
            phi = control.get('phi', 0.0)  # 获取phi值，默认为0.0
            u = control.get('u', 0.0)  # 获取速度U值，默认为0.0
            other_vehicles = control.get('other_vehicles', [])
            # 构建动作字典，包含加速度、方向盘转角率、phi值和速度U
            action = {'x': control['x'], 'y': control['y'], 'acc': acc, 'steer_rate': steer_rate, 'phi':  phi, 'u': u,'other_vehicles':other_vehicles,'car_names':control['car_names']}
            # print("ego_velo:", info['ego_velo'], "ego_steer:", info['ego_steer'],"action",action)
            # 执行动作，获取新的观测、奖励、终止状态、截断状态和信息
            obs, reward, terminated, truncated, info = env.step(action)
            cnt += 1
            observations_save.append(obs['rgb'])
            infos_save.append(info)
            # print("info['b2ws_others_vehicles']：\n",info['b2ws_others_vehicles'])
            done = terminated or truncated or cnt > 200 
            done = False
            # 记录当前时间戳和动作
            try:
                actions_save.append({
                    'timestamp': info['timestamp'],
                    'action': action,
                    'json_timestamp': control['timestamp'],  # JSON中的原始时间戳（秒）
                    'json_relative_time': control['relative_time'],  # JSON中的相对时间（秒）
                    'current_time_diff': current_time_diff,  # 当前仿真时间差（秒）
                    'ste_wheel': control['ste_wheel'],  # 方向盘角度（弧度）
                    #'steer_rate': control['steer_rate'],  # 方向盘偏转率（弧度/秒）
                    'phi': control.get('phi', 0.0),  # phi值
                    'u': u,  # 速度U值
                    'ego_pos': info.get('ego_pos', []),  # 自车位置
                    'other_vehicles':info['b2ws_others_vehicles']  # 其他车辆信息
                })
            except:
                pass
                    

        else:  # 无法找到控制数据
            done = True
        try:
            save_data['frames'].append({
                'time_stamp': info['timestamp'],
                'is_key_frame': True,
                'ego_box': info['ego_box'],
                'obj_boxes': info['obj_boxes'],
                'obj_names': ['car' for _ in info['obj_boxes']],
                'collision': info['collision'],
                'rc': info['rc'],
                'other_vehicles': info.get('other_vehicles', [])  # 其他车辆信息
            })
        except:
            pass
    # 保存动作数据到当前路径的actions.json文件
    current_dir = os.getcwd()
    actions_json_path = os.path.join(current_dir, f'{test_car_name}_actions.json')
    # infos_save_serializable = convert_to_serializable(infos_save)
    with open(actions_json_path, 'w', encoding='utf-8') as f:  # 添加 encoding='utf-8'
        json.dump(actions_save, f, indent=2, ensure_ascii=False)  # 添加 ensure_ascii=False
    print(f"动作数据已保存到: {actions_json_path}")

    with open(os.path.join(output, 'data.pkl'), 'wb') as wf:
        pickle.dump([save_data], wf)
    output_path =os.path.join(output, basename)
    os.makedirs(output_path, exist_ok=True)
    frames_dir = to_video(observations_save, os.path.join(output_path, f'{basename}_{test_car_name}.mp4'),save_frames)
    with open(os.path.join(output_path, 'infos.pkl'), 'wb') as wf:
        pickle.dump(infos_save, wf)
    env.close()
    return frames_dir


if __name__ == "__main__":
    # json_file_path =r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14852_64504_sim1_ITSC-exp1-右变道-scene-0062.json'
    # json_file_path = r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14853_64505_sim1_ITSC-exp1-左道直行-scene-0062.json'
    # json_file_path = r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14856_64508_sim1_ITSC-exp1-提前左变道-scene-0062.json'
    # json_file_path = r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14855_64507_sim1_ITSC-exp1-多智能体-scene-0062.json'
    # json_file_path =r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14858_64510_sim1_ITSC-exp1-交通事件-切入-scene-0062.json'
    # json_file_path = r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14861_64513_sim1_ITSC-exp1-交通事件-车道保持-scene-0062.json'
    # json_file_path = r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14862_64514_sim1_ITSC-exp1-交通事件-超车-scene-0062.json'
    # json_file_path = r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/202060223/transformed/14863_64515_sim1_ITSC-exp1-交通事件-急刹车-scene-0062.json'
    #
    #  json_file_path =r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/20260311/15048_65783_sim1_ITSC-exp1-scene-0063.json'
    # json_file_path =r"/root/autodl-tmp/openapi-sdk-python/acc_steer_data/20260311/15050_65785_sim1_ITSC-exp1-scene-0063.json"
    # json_file_path = r"/root/autodl-tmp/openapi-sdk-python/acc_steer_data/20260311/15114_65854_sim1_ITSC-exp1-scene-0063.json"
    # json_file_path =r"/root/autodl-tmp/openapi-sdk-python/acc_steer_data/20260327/15260_67288_sim1_ITSC-exp1-scene-0661.json"
    # json_file_path = r"/root/autodl-tmp/openapi-sdk-python/acc_steer_data/20260426/tracks_converted.json"
    # json_file_path = r'/root/autodl-tmp/openapi-sdk-python/acc_steer_data/20260529/scene_0661_tracks_converted_using_for_PHD_Gen_processed.json'

    # Set up command line argument parser
    
    parser = ArgumentParser(description="Testing script parameters")
    parser.add_argument("--scenario_path", type=str, required=True)
    parser.add_argument("--base_path", type=str, required=True)
    parser.add_argument("--camera_path", type=str, required=True)
    parser.add_argument("--kinematic_path", type=str, required=True)
    parser.add_argument('--ad', default="uniad")
    parser.add_argument('--ad_cuda', default="1")
    parser.add_argument('--scene_json_pth', default=str, required=True)
    parser.add_argument('--save_frames', default=True, action='store_true')
    parser.add_argument('--render_only', action='store_true',
                        help='Skip launching AD client; only render simulation video')
    parser.add_argument('--max_frames', type=int, default=60,
                        help='Max simulation frames to render (demo-friendly default: 60)')
    parser.add_argument('--realcar_path', type=str, default=None,
                        help='Override 3DRealCar path (also used inside trajectory car sampling)')
    args = parser.parse_args()
    save_frames = args.save_frames
    json_file_path = args.scene_json_pth
    basename= os.path.basename(json_file_path).split('.')[0]

    scenario_config = OmegaConf.load(args.scenario_path)
    base_config = OmegaConf.load(args.base_path)
    camera_config = OmegaConf.load(args.camera_path)
    kinematic_config = OmegaConf.load(args.kinematic_path)
    cfg = OmegaConf.merge(
        {"scenario": scenario_config},
        {"base": base_config},
        {"camera": camera_config},
        {"kinematic": kinematic_config}
    )
    cfg.base.output_dir = cfg.base.output_dir + args.ad
    if args.realcar_path:
        cfg.base.realcar_path = args.realcar_path
    os.environ["REALCAR_PATH"] = cfg.base.realcar_path

    model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
    model_config = OmegaConf.load(os.path.join(model_path, 'cfg.yaml'))
    cfg.update(model_config)
    
    output = os.path.join(cfg.base.output_dir, cfg.scenario.scene_name+"_"+cfg.scenario.mode)
    os.makedirs(output, exist_ok=True)

    process = None
    if not args.render_only:
        if args.ad == 'uniad':
            ad_path = cfg.base.uniad_path
        elif args.ad == 'vad':
            ad_path = cfg.base.vad_path
        elif args.ad == 'ltf':
            ad_path = cfg.base.ltf_path
        else:
            raise NotImplementedError
        
        process = launch(ad_path, args.ad_cuda, output)
    else:
        print("[closed_loop] render_only=True, skip AD launch")

    control_data = read_json(json_file_path, realcar_folder=cfg.base.realcar_path)
    init_info = control_data[0]
    car_names = init_info['car_names']
    frames_dirs = []
    for test_car_name in car_names:
        if "test" not in test_car_name:
            continue
        print(f"主车视角：{test_car_name}")
        meta_control_data = reshape_control_data(control_data, test_car_name)
        try:
            frames_dir = create_gym_env(
                cfg, output, meta_control_data, test_car_name, basename,
                save_frames, max_frames=args.max_frames,
            )
            if frames_dir:
                frames_dirs.append(frames_dir)
        except Exception as e:
            import traceback
            traceback.print_exc()
            if process is not None:
                process.kill()
            raise
    if process is not None:
        try:
            process.kill()
        except Exception:
            pass
    print("注意：周车的偏航角 phi 乘以-1。路径: ./sim/utils/plan.py")
    if frames_dirs:
        print("[closed_loop] frames directories:")
        for d in frames_dirs:
            print(f"  {d}")
        # write a marker for the one-click script
        marker = os.path.join(output, "LAST_FRAMES_DIR.txt")
        with open(marker, "w") as f:
            f.write(frames_dirs[0] + "\n")
        print(f"[closed_loop] wrote {marker}")
# import sys
# import os
# sys.path.append(os.getcwd())  # 将当前工作目录添加到Python路径，确保能导入项目模块

# import gymnasium  # 导入强化学习环境框架
# import hugsim_env  # 导入HUGSIM仿真环境
# from argparse import ArgumentParser  # 导入命令行参数解析器
# from sim.utils.sim_utils import traj2control, traj_transform_to_global  # 导入轨迹处理工具函数
# import pickle  # 导入序列化模块，用于进程间通信
# import json  # 导入JSON模块，用于保存评估结果
# import pickle  # 重复导入，可能是笔误
# from sim.utils.launch_ad import launch, check_alive  # 导入自动驾驶系统启动和检查工具
# from omegaconf import OmegaConf  # 导入配置管理库
# import open3d as o3d  # 导入Open3D库，用于点云处理
# from sim.utils.score_calculator import hugsim_evaluate  # 导入仿真评估工具
# import numpy as np  # 导入NumPy库，用于数组操作
# from moviepy import ImageSequenceClip  # 导入视频处理库，用于生成视频

# def to_video(observations, output_path):
#     """
#     将多摄像头观测数据转换为拼接视频
    
#     详细流程：
#     1. 遍历每个观测数据，每个观测包含多个摄像头的图像
#     2. 将前摄像头（左前、前、右前）的图像水平拼接成一行
#     3. 将后摄像头（右后、后、左后）的图像水平拼接成一行
#     4. 将两行图像垂直拼接成一个完整帧
#     5. 使用moviepy库创建视频剪辑并保存
    
#     Args:
#         observations: 观测数据列表，每个元素是字典，包含多个摄像头的RGB图像
#                      键包括：'CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
#                             'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT'
#         output_path: 输出视频文件路径，通常为 'video.mp4'
#     """
#     frames = []  # 存储视频帧的列表，每个元素是拼接后的完整图像
#     for obs in observations:  # 遍历每个观测数据
#         # 水平拼接前摄像头图像（左前、前、右前），形成第一行
#         row1 = np.concatenate([obs['CAM_FRONT_LEFT'], obs['CAM_FRONT'], obs['CAM_FRONT_RIGHT']], axis=1)
#         # 水平拼接后摄像头图像（右后、后、左后），形成第二行
#         row2 = np.concatenate([obs['CAM_BACK_RIGHT'], obs['CAM_BACK'], obs['CAM_BACK_LEFT']], axis=1)
#         # 垂直拼接两行图像，形成一个2x3网格布局的完整帧
#         frame = np.concatenate([row1, row2], axis=0)
#         frames.append(frame)  # 将拼接后的帧添加到列表
    
#     # 创建视频剪辑，设置帧率为4fps（仿真环境的典型时间步长）
#     clip = ImageSequenceClip(frames, fps=4)
#     # 保存为视频文件，使用默认编码
#     clip.write_videofile(output_path)


# def create_gym_env(cfg, output):
#     """
#     创建Gym环境并执行闭环仿真
    
#     详细流程：
#     1. 创建HUGSIM仿真环境实例
#     2. 初始化数据存储结构
#     3. 创建与自动驾驶系统通信的命名管道
#     4. 进入主仿真循环：
#        a. 重置环境（首次运行或异常情况）
#        b. 保存当前观测数据（用于视频生成）
#        c. 与自动驾驶系统交换数据（发送观测，接收规划）
#        d. 执行控制动作并更新环境状态
#        e. 处理规划轨迹并保存仿真数据
#     5. 仿真结束后，保存数据并生成视频
#     6. 评估仿真结果并保存
    
#     Args:
#         cfg: 配置对象，包含场景、基础、相机和运动学配置
#         output: 输出目录路径，用于存储仿真数据和生成的视频
#     """
#     # 创建HUGSIM仿真环境实例，传入配置和输出目录
#     env = gymnasium.make('hugsim_env/HUGSim-v0', cfg=cfg, output=output)

#     # 初始化数据存储结构
#     observations_save = []  # 存储观测数据的列表，用于后续生成视频
#     infos_save = []  # 存储仿真信息的列表，用于后续分析
#     obs, info = env.reset()  # 重置环境，获取初始观测和信息
#     done = False  # 仿真是否结束的标志
#     cnt = 0  # 仿真步数计数器，用于控制最大仿真时长
#     save_data = {'type': 'closeloop', 'frames': []}  # 保存仿真数据的字典

#     # 创建与自动驾驶系统通信的命名管道路径
#     obs_pipe = os.path.join(output, 'obs_pipe')  # 观测数据管道，从仿真环境到自动驾驶系统
#     plan_pipe = os.path.join(output, 'plan_pipe')  # 规划轨迹管道，从自动驾驶系统到仿真环境
    
#     # 如果管道不存在，创建命名管道（FIFO）
#     if not os.path.exists(obs_pipe):
#         os.mkfifo(obs_pipe)  # 创建观测数据管道
#     if not os.path.exists(plan_pipe):
#         os.mkfifo(plan_pipe)  # 创建规划轨迹管道
    
#     print('Ready for simulation')  # 打印准备就绪信息，提示仿真环境已初始化完成

#     obs, info = None, None  # 重置观测和信息变量，准备进入主循环
#     while not done:  # 当仿真未结束时循环

#         if obs is None or info is None:  # 如果观测或信息为空（首次运行或异常情况）
#             obs, info = env.reset()  # 重置环境获取初始数据
        
#         # 保存当前RGB观测数据到列表，这是视频生成的数据源
#         # obs['rgb']包含了当前时间步所有摄像头的原始图像数据
#         observations_save.append(obs['rgb'])
#         infos_save.append(info)  # 保存当前仿真信息

#         print('ego pose', info['ego_pos'])  # 打印自车位置，用于实时监控仿真状态

#         # 通过命名管道与自动驾驶系统交换数据
#         # 1. 将观测和信息写入管道，发送给自动驾驶系统
#         with open(obs_pipe, "wb") as pipe:
#             pipe.write(pickle.dumps((obs, info)))
#         # 2. 从管道读取自动驾驶系统生成的规划轨迹
#         with open(plan_pipe, "rb") as pipe:
#             plan_traj = pickle.loads(pipe.read())

#         if plan_traj is not None:  # 如果获取到有效的规划轨迹
#             # 将规划轨迹转换为控制指令
#             # traj2control函数将轨迹点转换为加速度(acc)和方向盘转角率(steer_rate)
#             acc, steer_rate = traj2control(plan_traj, info)

#             # 构建动作字典，包含加速度和方向盘转角率
#             action = {'acc': acc, 'steer_rate': steer_rate}
#             print("ego_velo:", info['ego_velo'], "ego_steer:", info['ego_steer'])
#             print("action:", action)
#             # 执行动作，获取新的观测、奖励、终止状态、截断状态和信息
#             # 这是仿真环境的核心步骤，会更新车辆状态和环境
#             obs, reward, terminated, truncated, info = env.step(action)
#             cnt += 1  # 增加步数计数
#             # 检查仿真是否结束
#             # 结束条件：1) terminated=True（任务完成或碰撞）
#             #         2) truncated=True（时间步长超过限制）
#             #         3) cnt > 400（额外的安全限制，防止无限循环）
#             done = terminated or truncated or cnt > 400

#         else:  # AD Side Crushed - 自动驾驶系统崩溃或未返回有效轨迹
#             done = True  # 结束仿真

#         # 处理规划轨迹，转换为全局坐标系以便后续评估
#         imu_plan_traj = plan_traj[:, [1, 0]]  # 交换x和y坐标，适应不同坐标系约定
#         imu_plan_traj[:, 1] *= -1  # 反转y坐标符号
#         # 将轨迹从自车局部坐标系转换到全局坐标系
#         global_traj = traj_transform_to_global(imu_plan_traj, info['ego_box'])
        
#         # 将当前帧的详细数据添加到保存数据中
#         save_data['frames'].append({
#             'time_stamp': info['timestamp'],  # 时间戳，用于同步和回放
#             'is_key_frame': True,  # 是否为关键帧，当前实现中所有帧都是关键帧
#             'ego_box': info['ego_box'],  # 自车的边界框，包含位置和尺寸信息
#             'obj_boxes': info['obj_boxes'],  # 其他物体的边界框列表
#             'obj_names': ['car' for _ in info['obj_boxes']],  # 物体名称列表，假设都是车辆
#             'planned_traj': {  # 规划轨迹信息
#                 'traj': global_traj,  # 全局坐标系下的轨迹点
#                 'timestep': 0.5  # 轨迹点之间的时间步长（秒）
#             },
#             'collision': info['collision'],  # 碰撞信息，布尔值
#             'rc': info['rc']  # 其他信息，可能是道路连通性或规则合规性
#         })

#     # 仿真结束后，向管道写入"Done"信号，通知自动驾驶系统仿真已结束
#     with open(obs_pipe, "wb") as pipe:
#         pipe.write(pickle.dumps('Done'))

#     # 保存仿真数据到data.pkl文件，包含完整的轨迹和状态信息
#     with open(os.path.join(output, 'data.pkl'), 'wb') as wf:
#         pickle.dump([save_data], wf)
        
#     # 调用to_video函数生成多摄像头拼接视频
#     # 使用之前保存的observations_save列表作为数据源
#     # 输出路径为output目录下的'video.mp4'
#     to_video(observations_save, os.path.join(output, 'video.mp4'))
    
#     # 保存信息数据到infos.pkl文件，用于后续分析
#     with open(os.path.join(output, 'infos.pkl'), 'wb') as wf:
#         pickle.dump(infos_save, wf)
    
#     # 读取地面和场景点云数据，用于评估仿真结果
#     # ground.ply包含地面点云数据
#     ground_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'ground.ply')).points)
#     # scene.ply包含整个场景的点云数据
#     scene_xyz = np.asarray(o3d.io.read_point_cloud(os.path.join(output, 'scene.ply')).points)
    
#     # 评估仿真结果，包括轨迹跟踪精度、碰撞检测等
#     results = hugsim_evaluate([save_data], ground_xyz, scene_xyz)
    
#     # 保存评估结果到eval.json文件，方便后续分析和可视化
#     with open(os.path.join(output, 'eval.json'), 'w') as f:
#         json.dump(results, f)


# if __name__ == "__main__":
#     # Set up command line argument parser
#     parser = ArgumentParser(description="Testing script parameters")
#     # 场景配置文件路径
#     parser.add_argument("--scenario_path",default='./configs/benchmark/nuscenes/scene-0383-easy-00.yaml', type=str, required=True)
#     # 基础配置文件路径
#     parser.add_argument("--base_path",default='./configs/sim/nuscenes_base.yaml', type=str, required=True)
#     # 相机配置文件路径
#     parser.add_argument("--camera_path", default='./configs/sim/nuscenes_camera.yaml', type=str, required=True)
#     # 运动学配置文件路径
#     parser.add_argument("--kinematic_path",default='./configs/sim/kinematic.yaml', type=str, required=True)
#     # 自动驾驶系统类型，默认为uniad
#     parser.add_argument('--ad', default="ltf")
#     # 自动驾驶系统使用的GPU编号，默认为1
#     parser.add_argument('--ad_cuda', default="0")
#     args = parser.parse_args()  # 解析命令行参数

#     # 加载各种配置文件
#     scenario_config = OmegaConf.load(args.scenario_path)  # 场景配置
#     base_config = OmegaConf.load(args.base_path)  # 基础配置
#     camera_config = OmegaConf.load(args.camera_path)  # 相机配置
#     kinematic_config = OmegaConf.load(args.kinematic_path)  # 运动学配置
#     # 合并所有配置
#     cfg = OmegaConf.merge(
#         {"scenario": scenario_config},
#         {"base": base_config},
#         {"camera": camera_config},
#         {"kinematic": kinematic_config}
#     )
#     # 更新输出目录，添加自动驾驶系统类型
#     cfg.base.output_dir = cfg.base.output_dir + args.ad

#     # 构建模型路径
#     model_path = os.path.join(cfg.base.model_base, cfg.scenario.scene_name)
#     # 加载模型配置
#     model_config = OmegaConf.load(os.path.join(model_path, 'ckpts/cfg.yaml'))
#     # 更新配置
#     cfg.update(model_config)
    
#     # 构建输出目录路径
#     output = os.path.join(cfg.base.output_dir, cfg.scenario.scene_name+"_"+cfg.scenario.mode)
#     # 创建输出目录（如果不存在）
#     os.makedirs(output, exist_ok=True)

#     # 根据自动驾驶系统类型选择路径
#     if args.ad == 'uniad':
#         ad_path = cfg.base.uniad_path
#     elif args.ad == 'vad':
#         ad_path = cfg.base.vad_path
#     elif args.ad == 'ltf':
#         ad_path = cfg.base.ltf_path
#     else:
#         raise NotImplementedError  # 如果是不支持的自动驾驶系统类型，抛出异常
    
#     # 启动自动驾驶系统
#     process = launch(ad_path, args.ad_cuda, output)
#     try:
#         # 创建Gym环境并执行仿真
#         create_gym_env(cfg, output)
#         # 检查自动驾驶系统进程是否存活
#         check_alive(process)
#     except Exception as e:  # 捕获异常
#         import traceback
#         traceback.print_exc()  # 打印异常堆栈
#         process.kill()  # 杀死自动驾驶系统进程
    
#     # # For debug
#     # create_gym_env(cfg, output)
