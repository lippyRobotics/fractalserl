import gym
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
import os
import symm_insertion
import rotation_insertion

import franka_env

from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.wrappers import (
    GripperCloseEnv,
    SpacemouseIntervention,
    Quat2EulerWrapper,
)

from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper

from serl_launcher.wrappers.chunking import ChunkingWrapper
import get_modification_indices


if __name__ == "__main__":
    env = gym.make("FrankaPegInsert-Vision-v0")
    env = GripperCloseEnv(env)
    env = SpacemouseIntervention(env)
    env = RelativeFrame(env)
    env = Quat2EulerWrapper(env)
    modification_indices = get_modification_indices.define_space_indices(env)
    env = SERLObsWrapper(env)
    env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)

    obs, _ = env.reset()

    # Variables for flipping transitions
    image_keys = [k for k in env.observation_space.keys() if k != "state"]
    invert_state_indices_x = np.array([2, 5, 7, 9, 10, 12, 14, 16, 18], dtype=np.int32)
    invert_state_indices_y = np.array([1, 4, 8, 9, 11, 12, 13, 17, 18], dtype=np.int32)
    invert_action_indices_x = np.array([1, 3, 5], dtype=np.int32)
    invert_action_indices_y = np.array([0, 4, 5], dtype=np.int32)
    x_reflection_state_indices = modification_indices['x_reflection_state_indices']
    x_reflection_action_indices = modification_indices['x_reflection_action_indices']

    batch = []
    transitions = []
    success_count = 0
    success_needed = 20
    total_count = 0
    pbar = tqdm(total=success_needed)

    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = f"peg_insert_{success_needed}_demos_{uuid}.pkl"
    file_dir = os.path.dirname(os.path.realpath(__file__))  # same dir as this script
    file_path = os.path.join(file_dir, file_name)

    if not os.path.exists(file_dir):
        os.mkdir(file_dir)
    if os.path.exists(file_path):
        raise FileExistsError(f"{file_name} already exists in {file_dir}")
    if not os.access(file_dir, os.W_OK):
        raise PermissionError(f"No permission to write to {file_dir}")
    
    # Re-tighten gripper every <close_step_frequency>
    step_count = 0
    close_step_frequency = 15

    while success_count < success_needed:
        # Re-tighten gripper
        if step_count >= close_step_frequency:
            env._send_gripper_command(0)
            step_count = 0
        actions = np.zeros((6,))
        next_obs, rew, done, truncated, info = env.step(action=actions)
        if "intervene_action" in info:
            actions = info["intervene_action"]

        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
            )
        )
        batch.append(transition)
        obs = next_obs

        if done:
            if rew:
                transitions += batch
                # MIRROR OR ROTATE TRANSITIONS
                # =================================
                transitions.extend(
                    symm_insertion.reflect_transitions(batch, image_keys, x_reflection_state_indices, x_reflection_action_indices)
                )
                # transitions.extend(
                #     rotation_insertion.rotate_transitions(batch, (np.pi), 0)
                # )

                success_count += 1
            total_count += 1

            batch.clear()
            print(
                f"{rew}\tGot {success_count} successes of {total_count} trials. {success_needed} successes needed."
            )
            pbar.update(rew)
            obs, _ = env.reset()


    with open(file_path, "wb") as f:
        pkl.dump(transitions, f)
        print(f"saved {success_needed} demos to {file_path}")

    env.close()
    pbar.close()
