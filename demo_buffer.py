import argparse
import os
from collections import deque

import cv2  # for grayscale & resize
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import custom_gym_package

# ----- Direct configuration (set these variables) -----
MODEL_PATH   = "demo_models/ckpt_123000.pth"  # path to your .pth file
EPISODES      = 20                              # number of episodes to run
RENDER_MODE   = "rgb_array"                        # "human" or "rgb_array"
# ----------------------------------------------------

# Re-define the DQN_CNN architecture (must match training)
class DQN_CNN(nn.Module):
    def __init__(self, num_actions: int):
        super().__init__()
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc1   = nn.Linear(64 * 7 * 7, 512)
        self.head  = nn.Linear(512, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.head(x)

# Frame preprocessing

def preprocess(frame: np.ndarray) -> np.ndarray:
    gray    = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def main():
    parser = argparse.ArgumentParser(description="Run a trained DDQN model")
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to the .pth checkpoint file')
    parser.add_argument('--episodes', type=int, default=None,
                        help='Number of episodes to run')
    parser.add_argument('--render-mode', type=str, choices=['human', 'rgb_array'],
                        default=None, help='Render mode for the environment')
    args = parser.parse_args()

    # Use direct variables if CLI args are not provided
    model_path = args.model_path if args.model_path is not None else MODEL_PATH
    num_episodes = args.episodes if args.episodes is not None else EPISODES
    render_mode = args.render_mode if args.render_mode is not None else RENDER_MODE

    # Create environment
    env = gym.make("ChannelCrossing", render_mode=render_mode)
    num_actions = env.action_space.n

    # Initialize network and load weights
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_net = DQN_CNN(num_actions).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    policy_net.load_state_dict(checkpoint['model_state'])
    policy_net.eval()


    env = gym.wrappers.RecordVideo(
    env,
    video_folder="new_video",
    episode_trigger=lambda ep: True,  # Record every episode
    name_prefix="episode"
    )


    for ep in range(1, num_episodes + 1):
        obs, _ = env.reset()
        # Initialize deque of 4 frames
        frame = env.render()
        motion_frames = deque(maxlen=4)
        gray = preprocess(frame)
        for _ in range(4):
            motion_frames.append(gray)
        state = np.stack(motion_frames, axis=0)

        done = False
        total_reward = 0.0
        while not done:
            # Select greedy action
            state_tensor = torch.from_numpy(state).unsqueeze(0).to(device)
            with torch.no_grad():
                qvals = policy_net(state_tensor)
                action = int(qvals.argmax(dim=1).item())

            # Step environment
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total_reward += reward

            # Render next frame and preprocess
            frame = env.render()
            gray = preprocess(frame)
            motion_frames.append(gray)
            state = np.stack(motion_frames, axis=0)

        print(f"Episode {ep} finished with reward {total_reward:.2f}")

    env.close()

if __name__ == '__main__':
    main()
