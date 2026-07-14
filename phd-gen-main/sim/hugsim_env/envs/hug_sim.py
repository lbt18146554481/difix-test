import torch
import numpy as np
from copy import deepcopy
import gymnasium
from gymnasium import spaces
from copy import deepcopy
from sim.utils.sim_utils import create_cam, rt2pose, pose2rt, load_camera_cfg, dense_cam_poses
from scipy.spatial.transform import Rotation as SCR
from sim.utils.score_calculator import create_rectangle, bg_collision_det
import os
import pickle
from sim.utils.plan import planner, UnifiedMap
from omegaconf import OmegaConf
import math
from gaussian_renderer import GaussianModel
from scene.obj_model import ObjModel
from gaussian_renderer import render
import open3d as o3d


def fg_collision_det(ego_box, objs):
    ego_x, ego_y, _, ego_w, ego_l, ego_h, ego_yaw = ego_box
    ego_poly = create_rectangle(ego_x, ego_y, ego_w, ego_l, ego_yaw)
    for obs in objs:
        obs_x, obs_y, _, obs_w, obs_l, _, obs_yaw = obs
        obs_poly = create_rectangle(
            obs_x, obs_y, obs_w, obs_l, obs_yaw)
        if ego_poly.intersects(obs_poly):
            return True
    return False

class HUGSimEnv(gymnasium.Env):
    def __init__(self, cfg, output, ego_initial_info=None, other_vehicles_initial_info=None):
        super().__init__()
        self.test_car_name = ego_initial_info['test_car_name']
        plan_list = cfg.scenario.plan_list
        for control_param in plan_list:
            control_param[5] = os.path.join(cfg.base.realcar_path, control_param[5])

        # read ground infos
        with open(os.path.join(cfg.model_path, 'ground_param.pkl'), 'rb') as f:
            #numpy.ndarray, float, list
            cam_poses, cam_heights, commands = pickle.load(f)
            # for i in range(len(commands)):
            #     print(cam_poses)
            # raise ValueError()
            cam_poses, commands = dense_cam_poses(cam_poses, commands)
            self.ground_model = (cam_poses, cam_heights, commands)

        if cfg.scenario.load_HD_map:
            unified_map = UnifiedMap(cfg.base.HD_map.path, cfg.base.HD_map.version, cfg.scenario.scene_name)
        else:
            unified_map = None
        
        self.kinematic = OmegaConf.to_container(cfg.kinematic)
        # 设置方向盘角度限制为-1000到+1000
        self.kinematic['min_steer'] = -1000.0
        self.kinematic['max_steer'] = 1000.0
        
        # 如果提供了自车初始信息，使用这些信息初始化
        if ego_initial_info:
            # 使用JSON中自车初始帧的xy信息
            self.kinematic['start_vab'] = np.array([ego_initial_info.get('x', -1), ego_initial_info.get('y', -1)])
            # 使用初始帧的速度u信息
            self.kinematic['start_velo'] = ego_initial_info.get('u', -1)
            # 使用初始帧偏航角信息
            self.kinematic['start_steer'] = ego_initial_info.get('phi', 0.0)
            # 设置start_vr（偏航角）
            self.kinematic['start_vr'] = np.array([0.0, ego_initial_info.get('phi', 0.0), 0.0])
        else:
            # 使用配置文件中的默认值
            self.kinematic['start_vr']= np.array(cfg.scenario.start_euler) / 180 * np.pi
            self.kinematic['start_vab'] = np.array(cfg.scenario.start_ab)
            self.kinematic['start_velo'] = cfg.scenario.start_velo
            self.kinematic['start_steer'] = cfg.scenario.start_steer

        self.gaussians = GaussianModel(cfg.model.sh_degree, affine=cfg.affine)

        """
        plan_list: a, b, height, yaw, v, model_path, controller, params
        Yaw is based on ego car's orientation. 0 means same direction as ego. 
        Right is positive and left is negative.
        """
        self.planner = planner(plan_list, scene_path=cfg.model_path, realcar_path=cfg.base.realcar_path, unified_map=unified_map, ground=self.ground_model, dt=cfg.kinematic.dt, other_vehicles_initial_info=other_vehicles_initial_info)
        
        (model_params, iteration) = torch.load(os.path.join(cfg.model_path, "scene.pth"), weights_only=False)
        self.gaussians.restore(model_params, None)
        
        Exits_car = []
        Exits_car.append(self.test_car_name)
        for car_name in self.planner.ckpts.keys():
            Exits_car.append(car_name)
        self.Exits_car=Exits_car
        dynamic_gaussians = {}
        for plan_id in self.planner.ckpts.keys():
            dynamic_gaussians[plan_id] = ObjModel(cfg.model.sh_degree, feat_mutable=False)
            (model_params, iteration) = torch.load(self.planner.ckpts[plan_id], weights_only=False)
            model_params = list(model_params)
            dynamic_gaussians[plan_id].restore(model_params, None)
            
        semantic_idx = torch.argmax(self.gaussians.get_full_3D_features, dim=-1, keepdim=True)
        ground_xyz = self.gaussians.get_full_xyz[(semantic_idx == 0)[:, 0]].detach().cpu().numpy()
        scene_xyz = self.gaussians.get_full_xyz[((semantic_idx > 1) & (semantic_idx != 10))[:, 0]].detach().cpu().numpy()
        ground_pcd = o3d.geometry.PointCloud()
        ground_pcd.points = o3d.utility.Vector3dVector(ground_xyz.astype(float))
        o3d.io.write_point_cloud(os.path.join(output, 'ground.ply'), ground_pcd)
        scene_pcd = o3d.geometry.PointCloud()
        scene_pcd.points = o3d.utility.Vector3dVector(scene_xyz.astype(float))
        o3d.io.write_point_cloud(os.path.join(output, 'scene.ply'), scene_pcd)

        if cfg.scenario.load_HD_map:
            self.planner.update_agent_route()
        
        self.cam_params, cam_align, self.cam_rect = load_camera_cfg(cfg.camera)
        
        self.ego_verts = np.array([[0.5, 0, 0.5], [0.5, 0, -0.5], [0.5, 1.0,  0.5], [0.5, 1.0, -0.5],
                    [-0.5, 0, -0.5], [-0.5, 0, 0.5], [-0.5, 1.0, -0.5], [-0.5, 1.0, 0.5]])
        self.whl = np.array([1.6, 1.5, 3.0])
        self.ego_verts *= self.whl
        self.data_type = cfg.data_type

        self.action_space = spaces.Dict(
            {
                "steer_rate": spaces.Box(self.kinematic['min_steer'], self.kinematic['max_steer'], dtype=float),
                "acc": spaces.Box(self.kinematic['min_acc'], self.kinematic['max_acc'], dtype=float)
            }
        )
        self.observation_space = spaces.Dict(
            {
                'rgb': spaces.Dict({
                    cam_name: spaces.Box(
                        low=0, high=255, 
                        shape=(params['intrinsic']['H'], params['intrinsic']['W'], 3), dtype=np.uint8
                    ) for cam_name, params in self.cam_params.items()
                }),
                'semantic': spaces.Dict({
                    cam_name: spaces.Box(
                        low=0, high=50, 
                        shape=(params['intrinsic']['H'], params['intrinsic']['W']), dtype=np.uint8
                    ) for cam_name, params in self.cam_params.items()
                }),
                'depth': spaces.Dict({
                    cam_name: spaces.Box(
                        low=0, high=1000, 
                        shape=(params['intrinsic']['H'], params['intrinsic']['W']), dtype=np.float32
                    ) for cam_name, params in self.cam_params.items()
                }),
            }
        )
        self.fric = self.kinematic['fric']

        self.start_vr = self.kinematic['start_vr']
        self.start_vab = self.kinematic['start_vab']
        self.start_velo = self.kinematic['start_velo']
        self.vr = deepcopy(self.kinematic['start_vr'])
        self.vab = deepcopy(self.kinematic['start_vab'])
        self.velo = deepcopy(self.kinematic['start_velo'])
        self.steer = deepcopy(self.kinematic['start_steer'])
        self.dt = self.kinematic['dt']

        bg_color = [1, 1, 1] if cfg.model.white_background else [0, 0, 0]
        self.render_fn = render
        self.render_kwargs = {
            "pc": self.gaussians,
            "bg_color": torch.tensor(bg_color, dtype=torch.float32, device="cuda"),
            "dynamic_gaussians": dynamic_gaussians,
            "unicycles": {} # dummy input, unicycle planner is used for unicycle models
        }
        gaussians = self.gaussians
        semantic_idx = torch.argmax(gaussians.get_3D_features, dim=-1, keepdim=True)
        opacities = gaussians.get_opacity[:, 0]
        mask = ((semantic_idx > 1) & (semantic_idx != 10))[:, 0] & (opacities > 0.8)
        self.points = gaussians.get_xyz[mask]

        self.last_accel = 0
        self.last_steer_rate = 0

        self.timestamp = 0
    
    def ground_height(self, u, v):
        cam_poses, cam_height, _ = self.ground_model
        cam_dist = np.sqrt(
            (cam_poses[:, 0, 3] - u)**2 + (cam_poses[:, 2, 3] - v)**2
        )
        nearest_cam_idx = np.argmin(cam_dist, axis=0)
        nearest_c2w = cam_poses[nearest_cam_idx]

        nearest_w2c = np.linalg.inv(nearest_c2w)
        uhv_local = nearest_w2c[:3, :3] @ np.array([u, 0, v]) + nearest_w2c[:3, 3]
        uhv_local[1] = 0
        uhv_world = nearest_c2w[:3, :3] @ uhv_local + nearest_c2w[:3, 3]
        
        return uhv_world[1]
    
    @property
    def route_completion(self):
        cam_poses, _, _ = self.ground_model
        cam_dist = np.sqrt(
            (cam_poses[:, 0, 3] - self.vab[0])**2 + (cam_poses[:, 2, 3] - self.vab[1])**2
        )
        nearest_cam_idx = np.argmin(cam_dist, axis=0)
        return (nearest_cam_idx + 1) / (cam_poses.shape[0] * 0.9), cam_dist[nearest_cam_idx]
        

    @property
    def vt(self):
        vt = np.zeros(3)
        vt[[0, 2]] = self.vab
        vt[1] = self.ground_height(self.vab[0], self.vab[1])
        return vt
    
    @property
    def ego(self):
        return rt2pose(self.vr, self.vt)
    
    @property
    def ego_state(self):
        return torch.tensor([self.vab[0], self.vab[1], self.vr[1], self.velo])
    
    @property
    def ego_box(self):
        return [self.vt[2], -self.vt[0], -self.vt[1], self.whl[0], self.whl[2], self.whl[1], -self.vr[1]]

    @property
    def objs_list(self):
        obj_boxes = []
        objs = self.render_kwargs['planning'][0]
        for obj_id, obj_b2w in objs.items():
            yaw = SCR.from_matrix(obj_b2w[:3, :3].detach().cpu().numpy()).as_euler('YXZ')[0]
            # X, Y, Z in IMU, w, l, h
            wlh = self.planner.wlhs[obj_id]
            obj_boxes.append([obj_b2w[2, 3].item(), -obj_b2w[0, 3].item(), -obj_b2w[1, 3].item(), wlh[0], wlh[1], wlh[2], -yaw-0.5*np.pi])
        return obj_boxes

    def _get_obs(self):
        rgbs, semantics, depths = {}, {}, {}
        v2front = self.cam_params['CAM_FRONT']["v2c"]
        for cam_name, params in self.cam_params.items():
            intrinsic, v2c = params['intrinsic'], params['v2c']#
            c2front = v2front @ np.linalg.inv(v2c) @ self.cam_rect
            c2w = self.ego @ c2front
            viewpoint = create_cam(intrinsic, c2w)
            with torch.no_grad():
                render_pkg = self.render_fn(viewpoint=viewpoint, prev_viewpoint=None, test_car_name=self.test_car_name,Exits_car=self.Exits_car, **self.render_kwargs)
            rgb = (torch.permute(render_pkg['render'].clamp(0, 1), (1,2,0)).detach().cpu().numpy() * 255).astype(np.uint8)
            smt = torch.argmax(render_pkg['feats'], dim=0).detach().cpu().numpy().astype(np.uint8)
            depth = render_pkg['depth'][0].detach().cpu().numpy()
            if (self.data_type == 'waymo' or self.data_type == 'kitti360') and 'BACK' in cam_name:
                rgbs[cam_name] = np.zeros_like(rgb)
                semantics[cam_name] = np.zeros_like(smt)
                depths[cam_name] = np.zeros_like(depth)
            else:
                rgbs[cam_name] = rgb
                semantics[cam_name] = smt
                depths[cam_name] = depth

        return {
                'rgb': rgbs, 
                'semantic': semantics,
                'depth': depths,
                }
    
    def _get_info(self):
        wego_r, wego_t = pose2rt(self.ego)
        cam_poses, _, commands = self.ground_model
        dist = np.sum((cam_poses[:, :3, 3] - self.vt) ** 2, axis=-1)
        nearest_cam_idx = np.argmin(dist)
        try:
            command = commands[nearest_cam_idx]
        except:
            command = None
        return {
            'ego_pos'  : wego_t.tolist(),
            'ego_rot'  : wego_r.tolist(),
            'ego_velo' : self.velo,
            'ego_steer': self.steer,
            'accelerate': self.last_accel,
            'steer_rate': self.last_steer_rate,
            'timestamp': self.timestamp,
            'command': command,
            'ego_box': self.ego_box,
            'obj_boxes': self.objs_list,
            'cam_params': self.cam_params,
            'other_vehicles': self.planner.stats,
            # 'ego_verts': verts,
        }
    
    def reset(self, seed=None, options=None):
    # 从 options 中获取 other_vehicles
        if options and 'other_vehicles' in options:
            other_vehicles = options['other_vehicles']
        self.vr = deepcopy(self.start_vr)
        self.vab = deepcopy(self.start_vab)
        self.velo = deepcopy(self.start_velo)
        self.timestamp = 0

        if self.planner is not None:
            self.render_kwargs['planning'] = self.planner.plan_traj(self.timestamp, self.ego_state, other_vehicles)

        observation = self._get_obs()
        info = self._get_info()

        return observation, info
    def rotate_coords_clockwise(self,x, y, phi, return_xy=True):
        """
        将点(x,y)在顺时针旋转phi角度的新坐标系中的坐标
        
        Args:
            x, y: 原坐标系中的点坐标
            phi: 坐标系顺时针旋转角度（弧度）
            return_xy: True返回(x,y), False返回齐次坐标
        
        Returns:
            新坐标系中的坐标 (x_new, y_new)
        """
        # 顺时针旋转坐标系 = 点逆时针旋转
        # 逆时针旋转矩阵：
        # [cos(phi), -sin(phi)]
        # [sin(phi),  cos(phi)]
        
        x_new = x * np.cos(phi) + y * np.sin(phi)
        y_new = -x * np.sin(phi) + y * np.cos(phi)
        if return_xy:
            return x_new, y_new
        else:
            return np.array([x_new, y_new])
    def step(self, action):
        other_vehicles = action['other_vehicles']
        self.timestamp += self.dt
        self.Exits_car = action['car_names']
        if self.planner is not None:
            # self.render_kwargs['planning'] = self.planner.plan_traj(self.timestamp, self.ego_state)
            self.render_kwargs['planning'] = self.planner.plan_traj(self.timestamp, self.ego_state,other_vehicles)
        b2ws_copy, _ = self.render_kwargs['planning']
        b2ws_copy_cpu = {k: v.detach().cpu().numpy().tolist() for k, v in b2ws_copy.items()}
        # steer_rate, acc = action['steer_rate'], action['acc']
        self.last_steer_rate, self.last_accel =0,0 # steer_rate, acc
        L = self.kinematic['Lr'] + self.kinematic['Lf']
        # self.velo += acc * self.dt
        self.velo  = 0 # action['u']
        # self.steer += steer_rate * self.dt
        self.steer = 0 #  action['phi']
        theta = self.vr[1]
        # print("phi(orgi): ",theta ,"phi: ",theta / np.pi * 180,"steer: ", self.steer / np.pi * 180)
        # self.vab[0] = self.vab[0] + self.velo * np.sin(theta) * self.dt
        # self.vab[1] = self.vab[1] + self.velo * np.cos(theta) * self.dt
        # self.vr[1] = theta + self.velo * np.tan(self.steer) / L * self.dt
        # self.vab[0], self.vab[1] = self.rotate_coords_clockwise(action['x']-0.2, action['y']-90, 0.019)
        self.vab[0]=  action['x']
        self.vab[1]= action['y']
        self.vr[1] = action['phi']
        terminated = False
        reward = 0
        verts = (self.ego[:3, :3] @ self.ego_verts.T).T + self.ego[:3, 3]
        verts = torch.from_numpy(verts.astype(np.float32)).cuda()
        
        bg_collision = bg_collision_det(self.points, verts)
        if bg_collision:
            terminated = True
            print('Collision with background')
            reward = -100

        fg_collision = fg_collision_det(self.ego_box, self.objs_list)
        if fg_collision:
            terminated = True
            print('Collision with foreground')
            reward = -100

        rc, dist = self.route_completion
        # if dist > 100:
        #     terminated=True
        #     print('Far from preset trajectory')
        #     reward = -50
            
        # if rc >= 1:
        #     terminated = True
        #     rc=0
        #     print('Complete')
        #     reward = 1000
        observation = self._get_obs()
        info = self._get_info()
        info['rc'] = rc
        info['collision'] = bg_collision or fg_collision
        info['b2ws_others_vehicles'] = b2ws_copy_cpu

        
        
        return observation, reward, terminated, False, info