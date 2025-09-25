import torch
from pathlib import Path
import os
import cv2
import numpy as np
from xai.pytorchgradcammaster.pytorch_grad_cam.utils.image import preprocess_image
from xai.PyTorchRelevancePropagationmaster.src.lrp import LRPModel
from xai.PyTorchRelevancePropagationmaster.projects.per_image_lrp.visualize import plot_relevance_scores
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import gymnasium as gym
from demo import DQN_CNN
from collections import deque



model_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\demo_models\\version2.pth"

render_mode = 'rgb_array'
env = gym.make("ChannelCrossing", render_mode=render_mode)
num_actions = env.action_space.n


#destination path
des_path = 'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\xai\\lrp_explanation\\'

# init model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy_net = DQN_CNN(num_actions).to(device)
checkpoint = torch.load(model_path, map_location=device)
policy_net.load_state_dict(checkpoint)
policy_net.eval()

def LRP_exp(input_tensor, fr, des_path, model, rgb_image):
    input_tensor = input_tensor.to(torch.float32)
    lrp_model = LRPModel(model)
    r = lrp_model.forward(input_tensor)
    plot_relevance_scores(x=rgb_image, r=r, name=f'explanation_{fr}', outdir=des_path)



frame_path = 'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\xai\\v2_frames\\'
frames = os.listdir(frame_path)

# #Added
# for fr in range(0, len(frames)-4, 4):
#     input_images = []
#     for i in range(4):
#         input_img = f'{frame_path}\\_frame{fr + i}.jpg'
#         rgb_img = cv2.imread(input_img)
#         rgb_img = cv2.resize(rgb_img, (84, 84))
#         grayscale_image = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)/255
#         input_images.append(grayscale_image)

#     if len(input_images) != 4:
#         break

#     input_img = np.stack(input_images, axis=0)
#     input_tensor = torch.tensor(input_img, requires_grad=True)
#     input_tensor = input_tensor.unsqueeze(0)
#     input_tensor = input_tensor.to(device)

#     LRP_exp(input_tensor, fr, des_path, policy_net, torch.tensor(rgb_img))





for i, fr in enumerate(frames):
    name = f'_frame{i}.jpg'
    frame = cv2.imread(os.path.join(frame_path, name))
    motion_frames = deque(maxlen=4)
    # rgb_img = cv2.imread(motion_frames)
    rgb_img = cv2.resize(frame, (84, 84))
    grayscale_image = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)/255
    for _ in range(4):
        motion_frames.append(grayscale_image)
    state = np.stack(motion_frames, axis=0)
    # inp_state = np.transpose(inp_state, (1,2,0))
    state_tensor = torch.from_numpy(state).float()       # convert to float32 tensor
    state_tensor = state_tensor.unsqueeze(0).to(device) 

    LRP_exp(state_tensor, i, des_path, policy_net, torch.tensor(rgb_img))