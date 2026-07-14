import numpy as np
import torch
from scipy.spatial.transform import Rotation as SCR
import roma
from collections import namedtuple
from sim.utils.agent_controller import constant_headaway
from sim.utils import agent_controller
from collections import defaultdict
from trajdata import AgentType, UnifiedDataset
from trajdata.maps import MapAPI
from trajdata.simulation import SimulationScene
from sim.utils.sim_utils import rt2pose, pose2rt
from sim.utils.agent_controller import IDM, AttackPlanner, ConstantPlanner, UnicyclePlanner
import os
import json

Model = namedtuple('Models', ['model_path', 'controller', 'controller_args'])


class planner:
    def __init__(self, plan_list, realcar_path=None, scene_path=None, dt=0.2, unified_map=None, ground=None, other_vehicles_initial_info=None):
        self.unified_map = unified_map
        self.ground = ground
        self.PREDICT_STEPS = 20
        self.NUM_NEIGHBORS = 3
        
        self.rectify_angle = 0
        if self.unified_map is not None:
            self.rectify_angle = self.unified_map.rectify_angle
        
        # plan_list: a, b, height, yaw, v, model_path, controller, controller_args: dict
        self.stats, self.route, self.controller, self.ckpts, self.wlhs = {}, {}, {}, {}, {}
        self.dt = dt
        self.ATTACK_FREQ = 3
        
        # 如果提供了其他车辆初始信息，使用这些信息初始化
        if other_vehicles_initial_info:
            for agent_name ,veh_info in other_vehicles_initial_info.items():
                # veh_info格式: [x, y, z, phi_other, u_other, car_name, "QianXingController"]
                x, y, z, phi, u,car_name = veh_info['x'], veh_info['y'], veh_info['z'], veh_info['phi'], veh_info['u'], veh_info['load_car_name']
                
                # 构建模型路径
                model_path = os.path.join(realcar_path, car_name)
                
                # 初始化车辆状态
                self.stats[agent_name] = torch.tensor([x, y, z, phi, u])  # a(x), b(y), height(z), yaw(phi), v(u)
                self.stats[agent_name][3] += self.rectify_angle  # 调整偏航角
                
                # 初始化其他属性
                self.route[agent_name] = None
                self.ckpts[agent_name] = os.path.join(model_path, 'gs.pth')
                # 加载车辆尺寸信息
                with open(os.path.join(model_path, 'wlh.json')) as f:
                    self.wlhs[agent_name] = json.load(f)
                
                # 初始化控制器
                self.controller[agent_name] = getattr(agent_controller, 'ConstantPlanner')()
        else:
            test =False
            if test:
                # 使用原plan_list配置初始化
                for iid, args in enumerate(plan_list):
                    if args[6] == "UnicyclePlanner":
                        # self.ckpts[f"agent_{iid}"] = os.path.join(scene_path, "ckpts", f"dynamic_{args[7]}_chkpnt30000.pth")
                        # self.wlhs[agent_name] = [2.0, 4.0, 1.5]
                        self.ckpts[agent_name] = os.path.join(args[5], 'gs.pth')
                        with open(os.path.join(args[5], 'wlh.json')) as f:
                            self.wlhs[agent_name] = json.load(f)
                        uc_configs = args[7]
                        self.controller[agent_name] = UnicyclePlanner(os.path.join(scene_path, f"unicycle_{uc_configs['uc_id']}.pth"), speed=uc_configs['speed'])
                        a, b, v, pitchroll, yaw, h = self.controller[agent_name].uc_model.forward(0.0)
                        self.stats[agent_name] = torch.tensor([a, b, args[2], yaw, v])
                        self.route[agent_name] = None
                    else:
                        model = Model(*args[5:])
                        self.stats[agent_name] = torch.tensor(args[:5])  # a, b, height, yaw, v
                        self.stats[agent_name][3] += self.rectify_angle
                        self.route[agent_name] = None
                        self.ckpts[agent_name] = os.path.join(model.model_path, 'gs.pth')
                        with open(os.path.join(model.model_path, 'wlh.json')) as f:
                            self.wlhs[agent_name] = json.load(f)
                        self.controller[agent_name] = getattr(agent_controller, model.controller)(**model.controller_args)
                        if model.controller == "AttackPlanner":
                            self.ATTACK_FREQ = model.controller_args["ATTACK_FREQ"]


    def update_ground(self, ground):
        self.ground = ground

    def update_agent_route(self):
        assert self.unified_map is not None, "Map shouldn't be None to forecast agent path"
        for iid, stat in self.stats.items():
            path = self.unified_map.get_route(stat)
            if path is None:
                print("path not found at ", self.stats)
            if path is not None:
                self.route[iid] = torch.from_numpy(np.hstack([path[:, :2], path[:, -1:]]))

    def ground_height(self, u, v):
        cam_poses, cam_height, _ = self.ground
        cam_poses = torch.from_numpy(cam_poses)
        cam_dist = np.sqrt(
            (cam_poses[:-1, 0, 3] - u) ** 2 + (cam_poses[:-1, 2, 3] - v) ** 2
        )
        nearest_cam_idx = np.argmin(cam_dist, axis=0)
        nearest_c2w = cam_poses[nearest_cam_idx]
        
        nearest_w2c = np.linalg.inv(nearest_c2w)
        uv_local = nearest_w2c[:3, :3] @ np.array([u, 0, v]) + nearest_w2c[:3, 3]
        uv_local[1] = 0
        uv_world = nearest_c2w[:3, :3] @ uv_local + nearest_c2w[:3, 3]
        
        return uv_world[1] + cam_height

    def plan_traj(self, t, ego_stats , other_vehicles):
        """
        规划轨迹函数，计算所有车辆（自车和周车）的未来状态和变换矩阵
        
        Args:
            t: 当前时间戳
            ego_stats: 自车状态 [x, y, z, yaw, v]
            other_vehicles: 其他车辆的状态信息，格式为列表，每个元素为[x, y, z, phi_other, u_other, car_name, "QianXingController"]
        
        Returns:
            [b2ws, {}]: 包含车身到世界变换矩阵的字典和空字典
        """
        # 初始化状态列表，首先添加自车状态
        all_stats = [ego_stats]
        
        # 遍历所有周车状态，将每个周车的状态（位置、偏航角、速度）添加到列表中
        for iid, stat in self.stats.items():
            all_stats.append(stat[[0, 1, 3, 4]])  # 提取 a(x), b(y), yaw(偏航角), v(速度)
        
        # 将所有状态转换为torch张量
        all_stats = torch.stack(all_stats, dim=0)
        
        # 使用constant_headaway函数预测所有车辆的未来状态
        future_states = constant_headaway(all_stats, num_steps=self.PREDICT_STEPS, dt=self.dt)

        # 初始化字典，用于存储车身到世界的变换矩阵
        b2ws = {}
        
        # 遍历每个周车，计算其未来状态和变换矩阵
        delete_iid = []
        for iid, stat in self.stats.items():
            # 寻找最近的邻居车辆
            curr_xy_agents = all_stats[:, :2]  # 提取所有车辆的x,y坐标
            distance_agents = torch.norm(curr_xy_agents - stat[:2], dim=-1)  # 计算到当前周车的距离
            neighbor_idx = torch.argsort(distance_agents)[1:self.NUM_NEIGHBORS + 1]  # 排序并选择最近的邻居
            neighbors = future_states[neighbor_idx]  # 获取邻居的未来状态

            # 获取当前周车的控制器
            controller =  ConstantPlanner # self.controller[iid]
            
            # 如果提供了other_vehicles，使用其中的信息更新车辆状态
            next_xyrv = None
            delete = False
            if other_vehicles:
                # 尝试将当前周车与other_vehicles中的车辆对齐
                # 这里假设other_vehicles的顺序与self.stats的顺序一致
                veh_info = other_vehicles[iid] if iid in other_vehicles else None# next((v for v in other_vehicles if v[7] == iid), None)# v[7]是agent_name
                if veh_info is None:
                    delete_iid.append(iid)
                    print(f"Delete {iid} because it is not in other_vehicles")
                    delete = True
                else:
                    # veh_info格式: [x, y, z, phi_other, u_other, car_name, "QianXingController"]
                    x, y,  phi, u  = veh_info['x'], veh_info['y'], -1* veh_info['phi'], veh_info['u']
                    
                    # 使用other_vehicles中的信息作为下一时刻的状态
                    # next_xyrv = torch.tensor([stat[0] - u*np.sin(phi)*self.dt, stat[1] + u*np.cos(phi)*self.dt, phi, u])
                    next_xyrv = torch.tensor([x,y,phi,u])           
            # 如果没有提供other_vehicles或无法找到对应车辆，使用控制器更新
            # if next_xyrv is None and not delete:
            #     # 根据控制器类型更新周车状态
            #     if type(controller) is IDM:
            #         # 使用智能驾驶员模型(IDM)更新状态
            #         next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], path=self.route[iid], dt=self.dt,
            #                                       neighbors=neighbors)
            #     elif type(controller) is AttackPlanner:
            #         # 使用攻击规划器更新状态
            #         safe_neighbors = neighbors[1:, ...]  # 排除自车作为邻居
            #         next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], unified_map=self.unified_map, dt=0.1,
            #                                       neighbors=safe_neighbors, attacked_states=future_states[0],
            #                                       new_plan=((t // self.dt) % self.ATTACK_FREQ == 0))
            #     elif type(controller) is ConstantPlanner:
            #         # 使用恒定规划器更新状态
            #         next_xyrv = controller.update(state=stat[[0, 1, 3, 4]], dt=self.dt)
            #     elif type(controller) is UnicyclePlanner:
            #         # 使用单轮模型规划器更新状态
            #         next_xyrv = controller.update(dt=self.dt)
            #     else:
            #         # 不支持的控制器类型
            #         raise NotImplementedError
            
            # 创建新的状态张量，更新位置、偏航角和速度
            
            if not delete and next_xyrv is not None:  
                next_stat = torch.zeros_like(stat)
                next_stat[[0, 1, 3, 4]] = next_xyrv.double()  # 更新 x, y, yaw, v
                next_stat[2] = stat[2]  # 保持高度不变
                self.stats[iid] = next_stat  # 更新周车状态
                # print(iid,next_stat)
                # 计算车身到世界的变换矩阵
                b2w = np.eye(4)  # 初始化4x4单位矩阵
                # 计算地面高度
                h = self.ground_height(next_xyrv[0].numpy(), next_xyrv[1].numpy())
                
                # 根据控制器类型计算旋转矩阵
                if type(controller) is UnicyclePlanner:
                    # 单轮模型的旋转矩阵（仅绕y轴旋转）
                    b2w[:3, :3] = SCR.from_euler('y', [-stat[3]]).as_matrix()
                    # 设置平移向量（x, y, z）
                    b2w[:3, 3] = np.array([next_stat[0], h + stat[2], next_stat[1]])
                else:
                    # 其他控制器的旋转矩阵（考虑偏航角和修正角度）
                    b2w[:3, :3] = SCR.from_euler('y', [-stat[3] - np.pi / 2 - self.rectify_angle]).as_matrix()
                    # 设置平移向量（x, y, z）
                    b2w[:3, 3] = np.array([next_stat[0], h + stat[2], next_stat[1]])
                
                # 将变换矩阵转换为torch张量并移至GPU
                b2ws[iid] = torch.tensor(b2w).float().cuda()
        for id in delete_iid:
            self.stats.pop(id, None)
            
        # 返回变换矩阵字典和空字典
        return [b2ws, {}]


class UnifiedMap:
    def __init__(self, datapath, version, scene_name):
        self.datapath = datapath
        self.version = version

        self.dataset = UnifiedDataset(
            desired_data=[self.version],
            data_dirs={
                self.version: self.datapath,
            },
            cache_location="~/.unified_data_cache",
            only_types=[AgentType.VEHICLE],
            agent_interaction_distances=defaultdict(lambda: 50.0),
            desired_dt=0.1,
            num_workers=4,
            verbose=True,
        )

        self.map_api = MapAPI(self.dataset.cache_path)

        self.scene = None
        for scene in list(self.dataset.scenes()):
            if scene.name == scene_name:
                self.scene = scene
        assert self.scene is not None, f"Can't find scene {scene_name}"
        self.vector_map = self.map_api.get_map(
            f"{self.version}:{self.scene.location}"
        )
        self.ego_start_pos, self.ego_start_yaw = self.get_start_pose()
        self.rectify_angle = 0
        if self.ego_start_yaw < 0:
            self.ego_start_yaw += np.pi
            self.rectify_angle = np.pi
        self.PATH_LENGTH = 100

    def get_start_pose(self):
        sim_scene: SimulationScene = SimulationScene(
            env_name=self.version,
            scene_name=f"sim_scene",
            scene=self.scene,
            dataset=self.dataset,
            init_timestep=0,
            freeze_agents=True,
        )
        obs = sim_scene.reset()
        assert obs.agent_name[0] == 'ego', 'The first agent is not ego'
        # We consider position of the first ego frame as origin
        # This suppose is ok when the first frame front camera pose is set as origin
        ego_start_pos = obs.curr_agent_state.position[0]
        ego_start_yaw = obs.curr_agent_state.heading[0]
        return ego_start_pos.numpy(), ego_start_yaw.item()

    def xyzr_local2world(self, stat):
        alpha = np.arctan(stat[0] / stat[1])
        beta = self.ego_start_yaw - alpha
        dist = np.linalg.norm(stat[:2])
        delta_x = dist * np.cos(beta)
        delta_y = dist * np.sin(beta)

        world_stat = np.zeros(4)
        world_stat[0] = delta_x + self.ego_start_pos[0]
        world_stat[1] = delta_y + self.ego_start_pos[1]
        world_stat[3] = stat[3] + self.ego_start_yaw

        return world_stat

    def batch_xyzr_world2local(self, stat):
        beta = np.arctan((stat[:, 1] - self.ego_start_pos[1]) / (stat[:, 0] - self.ego_start_pos[0]))
        alpha = self.ego_start_yaw - beta
        dist = np.linalg.norm(stat[:, :2] - self.ego_start_pos, axis=1)
        delta_x = dist * np.sin(alpha)
        delta_y = dist * np.cos(alpha)

        local_stat = np.zeros_like(stat)
        local_stat[:, 0] = delta_x
        local_stat[:, 1] = delta_y
        local_stat[:, 3] = stat[:, 3] - self.ego_start_yaw

        return local_stat

    def get_route(self, stat):
        # stat: a, b, height, yaw, v
        curr_xyzr = self.xyzr_local2world(stat[:4].numpy())
        
        # lanes = self.vector_map.get_current_lane(curr_xyzr, max_dist=5, max_heading_error=np.pi/3)
        lanes = self.vector_map.get_current_lane(curr_xyzr)

        if len(lanes) > 0:
            curr_lane = lanes[0]
            path = self.batch_xyzr_world2local(curr_lane.center.xyzh)
            total_path_length = np.linalg.norm(curr_lane.center.xy[1:] - curr_lane.center.xy[:-1], axis=1).sum()
            # random select next lanes until reach PATH_LENGTH
            while total_path_length < self.PATH_LENGTH:
                next_lanes = list(curr_lane.next_lanes)
                if len(next_lanes) == 0:
                    break
                next_lane = self.vector_map.get_road_lane(next_lanes[np.random.randint(len(next_lanes))])
                path = np.vstack([path, self.batch_xyzr_world2local(next_lane.center.xyzh)])
                total_path_length += np.linalg.norm(next_lane.center.xy[1:] - next_lane.center.xy[:-1], axis=1).sum()
                curr_lane = next_lane
        else:
            path = None
        return path
