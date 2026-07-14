from sim.ilqr.lqr_solver import ILQRSolverParameters, ILQRWarmStartParameters, ILQRSolver
import numpy as np

solver_params = ILQRSolverParameters(
    discretization_time=0.5,
    state_cost_diagonal_entries=[1.0, 1.0, 10.0, 0.0, 0.0],
    input_cost_diagonal_entries=[1.0, 10.0],
    state_trust_region_entries=[1.0] * 5,
    input_trust_region_entries=[1.0] * 2,
    max_ilqr_iterations=100,
    convergence_threshold=1e-6,
    max_solve_time=0.05,
    max_acceleration=3.0,
    max_steering_angle=np.pi / 3.0,
    max_steering_angle_rate=0.4,
    min_velocity_linearization=0.01,
    wheelbase=2.7
)

warm_start_params = ILQRWarmStartParameters(
    k_velocity_error_feedback=0.5,
    k_steering_angle_error_feedback=0.05,
    lookahead_distance_lateral_error=15.0,
    k_lateral_error=0.1,
    jerk_penalty_warm_start_fit=1e-4,
    curvature_rate_penalty_warm_start_fit=1e-2,
)

lqr = ILQRSolver(solver_params=solver_params, warm_start_params=warm_start_params)

def plan2control(plan_traj, init_state):
    """
    将规划轨迹转换为控制指令（加速度和方向盘转角率）
    
    Args:
        plan_traj: 规划轨迹点数组，形状为 (N, 5)，每行包含 [x, y, 航向角, 速度, 方向盘转角]
        init_state: 初始车辆状态，包含 [x, y, 航向角, 速度, 方向盘转角]
    
    Returns:
        accel_cmd: 加速度指令 (m/s²)
        steering_rate_cmd: 方向盘转角率指令 (rad/s)
    """
    # 设置当前状态为初始状态
    current_state = init_state
    # 调用LQR求解器，求解从当前状态到目标轨迹的最优控制序列
    # lqr.solve 返回一个解决方案列表，每个元素包含状态轨迹和输入轨迹
    solutions = lqr.solve(current_state, plan_traj)
    # 获取最后一个解决方案的最优输入轨迹
    # input_trajectory 是一个 (N, 2) 的数组，每行包含 [加速度, 方向盘转角率]
    optimal_inputs = solutions[-1].input_trajectory
    # 提取第一个时间步的加速度指令
    accel_cmd = optimal_inputs[0, 0]
    # 提取第一个时间步的方向盘转角率指令
    steering_rate_cmd = optimal_inputs[0, 1]
    # 返回加速度和方向盘转角率指令
    return accel_cmd, steering_rate_cmd

if __name__ == '__main__':
    # plan_traj = np.zeros((6,5))
    # plan_traj[:, 0] = 1
    # plan_traj[:, 1] = np.ones(6)
    # plan_traj = np.cumsum(plan_traj, axis=0)
    # print(plan_traj)
    plan_traj = np.array([[-0.18724936,  2.29100776,  0.,          0.,          0.,        ],
                        [-0.29260731,  2.2971828 ,  0.,          0.,          0.        ],
                        [-0.46831554,  2.55596018,  0.,          0.,          0.        ],
                        [-0.5859955 ,  2.73183298,  0.,          0.,          0.        ],
                        [-0.62684   ,  2.84659386,  0.,          0.,          0.        ],
                        [-0.67761713,  2.80647802,  0.,          0.,          0.        ]])
    plan_traj = plan_traj[:, [1,0,2,3,4]]
    init_state = np.array([0.00000000e+00, 3.46944695e-17, 0.00000000e+00, 0.00000000e+00, 0.00000000e+00])
    print(plan_traj.shape, init_state.shape)
    acc, steer = plan2control(plan_traj, init_state)
    print(acc, steer)
