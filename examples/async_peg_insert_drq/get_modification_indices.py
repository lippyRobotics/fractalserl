import numpy as np
from franka_env.envs.franka_env import FrankaEnv
from franka_env.envs.franka_env import DefaultEnvConfig

def define_space_indices(env):
    state_space = env.observation_space.spaces["state"]
    action_space = env.action_space

    state = {}
    action = np.arange(action_space.shape[0])

    start_idx = 0

    for key, space in state_space.spaces.items():
        size = space.shape[0]
        state[key] = np.arange(start_idx, start_idx + size)
        start_idx += size

    # WILL DELETE IN LATER COMMIT
    # Define state indices
    # gripper_pos = np.array([0])
    # force = np.array([1, 2, 3])
    # TCP_pos = np.array([4, 5, 6])
    # TCP_orientation = np.array([7, 8, 9])
    # torque = np.array([10, 11, 12])
    # TCP_linear_vel = np.array([13, 14, 15])
    # TCP_angular_vel = np.array([16, 17, 18])

    # Define x, y, and z axis indices
    x = 0
    y = 1
    z = 2
    rx = 3
    ry = 4
    rz = 5 

    z_rotation_indices = np.concatenate([
        state['tcp_force'],
        state['tcp_pose'],
        state['tcp_torque'],
        state['tcp_vel'],
    ])

    x_reflection_state_indices = np.concatenate([
        state['tcp_force'][[y]],
        state['tcp_pose'][[y, rx, rz]],
        state['tcp_torque'][[x, z]],
        state['tcp_vel'][[y, rx, rz]],
    ])

    x_reflection_action_indices = np.concatenate([
        action[[y, rx, rz]]
    ])

    return {
        "z_rotation_indices": z_rotation_indices,
        "x_reflection_state_indices": x_reflection_state_indices,
        "x_reflection_action_indices": x_reflection_action_indices,
    }
