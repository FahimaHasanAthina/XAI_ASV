import sys

import torch
from pathlib import Path
from gzip import GzipFile
from xai.pytorchgradcammaster.pytorch_grad_cam import GradCAM
from xai.pytorchgradcammaster.pytorch_grad_cam import GuidedBackpropReLUModel
from xai.pytorchgradcammaster.pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image, deprocess_image
from xai.pytorchgradcammaster.pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from xai.pytorchgradcammaster.pytorch_grad_cam import (
    GradCAM, HiResCAM, ScoreCAM, GradCAMPlusPlus,
    AblationCAM, XGradCAM, EigenCAM, EigenGradCAM,
    LayerCAM, FullGrad, GradCAMElementWise, KPCA_CAM
)
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os
import gymnasium as gym
import custom_gym_package
from demo import DQN_CNN
from collections import deque



def _load_checkpoint(fpath, device="cuda"):
    fpath = Path(fpath)
    with fpath.open("rb") as file:
        with GzipFile(fileobj=file) as inflated:
            return torch.load(inflated, map_location=device)


model_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\demo_models\\version2.pth"

render_mode = 'rgb_array'
env = gym.make("ChannelCrossing", render_mode=render_mode)
num_actions = env.action_space.n


#destination path
des_path = 'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\xai\\gradcam_explanation\\'

# init model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy_net = DQN_CNN(num_actions).to(device)
checkpoint = torch.load(model_path, map_location=device)
policy_net.load_state_dict(checkpoint)
policy_net.eval()
target_layer = [policy_net.conv3]
targets = [ClassifierOutputTarget(5)]
# sanity check
print(env)
frame_path = 'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\xai\\v2_frames\\'
frames = os.listdir(frame_path)
sorted(frames)

def preprocess(frame: np.ndarray) -> np.ndarray:
    gray    = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0

for i, fr in enumerate(frames):
    name = f'_frame{i}.jpg'
    frame = cv2.imread(os.path.join(frame_path, name))
    motion_frames = deque(maxlen=4)
    gray = preprocess(frame)
    for _ in range(4):
        motion_frames.append(gray)
    state = np.stack(motion_frames, axis=0)
    inp_state = np.float32(frame)/255
    inp_state = cv2.resize(inp_state, (84, 84), interpolation=cv2.INTER_AREA)
    # inp_state = np.transpose(inp_state, (1,2,0))
    state_tensor = torch.from_numpy(state).float()       # convert to float32 tensor
    state_tensor = state_tensor.unsqueeze(0).to(device) 

    methods = {
        "gradcam": GradCAM,
        "gradcam++": GradCAMPlusPlus,
    }
    cam_algorithm = methods['gradcam++']
    

    # # #print(model)
    with cam_algorithm(model=policy_net, target_layers=target_layer) as cam:
        grayscale_cam = cam(input_tensor=state_tensor, targets=targets)
        grayscale_cam = grayscale_cam[0, :]
        cam_image = show_cam_on_image(inp_state, grayscale_cam, use_rgb=True)
        cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)
        # model_outputs = cam.outputs
    
    gb_model = GuidedBackpropReLUModel(model=policy_net, device=device)
    gb = gb_model(state_tensor, target_category=None)

    cam_mask = cv2.merge([grayscale_cam, grayscale_cam, grayscale_cam])
    cam_gb = deprocess_image(cam_mask * gb[:,:,:3])
    gb = deprocess_image(gb)

    os.makedirs(des_path, exist_ok=True)

    cam_output_path = os.path.join(des_path, f'explanation_{i}_cam.jpg')
    # gb_output_path = os.path.join(des_path, f'explanation_{i}_gb.jpg')
    # cam_gb_output_path = os.path.join(des_path, f'explanation_{i}_cam_gb.jpg')



    # images = np.hstack((np.uint8(225*img_rgba), cam, visualization))

    cv2.imwrite(cam_output_path, cam_image)
    # cv2.imwrite(gb_output_path, gb)
    # cv2.imwrite(cam_gb_output_path, cam_gb)
        
    # print()
    # cam = np.uint8(255*grayscale_cam)
    # cam = cv2.merge([cam, cam, cam])
    # cam = cv2.cvtColor(cam, cv2.COLOR_RGB2RGBA)

    # images = np.hstack((np.uint8(225*state), cam, visualization))
    # ##img = Image.fromarray(images)
    # img_name = os.path.join(des_path, f'explanation_{i}.png')
    # img = Image.fromarray(visualization)
    # img.save(img_name)