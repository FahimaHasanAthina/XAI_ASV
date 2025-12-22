
import torch
from pathlib import Path
from gzip import GzipFile
from pytorchgradcammaster.pytorch_grad_cam import GradCAM
from pytorchgradcammaster.pytorch_grad_cam import GuidedBackpropReLUModel
from pytorchgradcammaster.pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image, deprocess_image
from pytorchgradcammaster.pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorchgradcammaster.pytorch_grad_cam import (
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
from channel_crossing_env import ChannelCrossingEnv
import pandas as pd
from torchvision.utils import draw_bounding_boxes
import torchvision
from torchvision.utils import save_image
import csv

def _load_checkpoint(fpath, device="cuda"):
    fpath = Path(fpath)
    with fpath.open("rb") as file:
        with GzipFile(fileobj=file) as inflated:
            return torch.load(inflated, map_location=device)


model_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\model\\ckpt_1000000_2.pth"
episode_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs\\episode_0002\\"

# base_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs"

render_mode = 'rgb_array'
env = ChannelCrossingEnv(render_mode=render_mode)
num_actions = env.action_space.n
# episodes = [
#     d for d in os.listdir(base_path)
#     if os.path.isdir(os.path.join(base_path, d))
# ]

# csv_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs\\avg_coverage_70.csv"
# csv_f = open(csv_path, "w", newline="")
# writer = csv.writer(csv_f)
# writer.writerow(["episode", "avg_cov"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy_net = DQN_CNN(num_actions).to(device)
checkpoint = torch.load(model_path, map_location=device)
policy_net.load_state_dict(checkpoint['model_state'])
policy_net.eval()
target_layer = [policy_net.conv3]
targets = [ClassifierOutputTarget(5)]

frames = os.listdir(os.path.join(episode_path, "frames\\"))

def preprocess(frame: np.ndarray) -> np.ndarray:
    gray    = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0

des_path = os.path.join(episode_path, "exp_with_cam++")
os.makedirs(des_path, exist_ok=True)
for i, fr in enumerate(frames):
        name = f'step_{str(i+1).zfill(5)}.png'
        print(name)
        frame = cv2.imread(os.path.join(episode_path, "frames\\", name))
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

    # avg_cov = total_cov/len(frames)
    # print(avg_cov)
    # writer.writerow([episode, float(avg_cov)])
    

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



# for episode in episodes:
#     print(episode)
#     des_path = os.path.join("C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs", episode, "exp_with_box_cam++")
#     os.makedirs(des_path, exist_ok=True)
#     frame_path = os.path.join("C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs", episode, "frames")
#     df = pd.read_csv(os.path.join("C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs", episode, "positions.csv"))

#     frames = os.listdir(frame_path)
#     sorted(frames)
#     grouped = df.groupby("step").agg({
#         "x_min": list,
#         "y_min": list,
#         "x_max": list,
#         "y_max": list
#     })
    
    
#     total_cov = 0

#     for i, fr in enumerate(frames):
#         name = f'step_{str(i+1).zfill(5)}.png'
#         frame = cv2.imread(os.path.join(frame_path, name))
#         motion_frames = deque(maxlen=4)
#         gray = preprocess(frame)
#         for _ in range(4):
#             motion_frames.append(gray)
#         state = np.stack(motion_frames, axis=0)
#         inp_state = np.float32(frame)/255
#         inp_state = cv2.resize(inp_state, (84, 84), interpolation=cv2.INTER_AREA)
#         # inp_state = np.transpose(inp_state, (1,2,0))
#         state_tensor = torch.from_numpy(state).float()       # convert to float32 tensor
#         state_tensor = state_tensor.unsqueeze(0).to(device) 

#         methods = {
#             "gradcam": GradCAM,
#             "gradcam++": GradCAMPlusPlus,
#         }
#         cam_algorithm = methods['gradcam++']
        
#         scale = 84 / 600
    
#         step_number = i + 1
#         row = grouped.loc[step_number]

#         # # #print(model)
#         with cam_algorithm(model=policy_net, target_layers=target_layer) as cam:
#             grayscale_cam = cam(input_tensor=state_tensor, targets=targets)
#             grayscale_cam = grayscale_cam[0, :]
#             threshold = np.percentile(grayscale_cam, 70)
#             thresholded_cam = np.where(grayscale_cam >= threshold, grayscale_cam, 0)
#             boxes = list(zip(row["x_min"], row["y_min"], row["x_max"], row["y_max"]))
#             scaled_boxes = []
#             regions = np.zeros((84, 84))
#             for (xmin, ymin, xmax, ymax) in boxes:
#                 xmin = int(xmin * scale)
#                 ymin = int(ymin * scale)
#                 xmax = int(xmax * scale)
#                 ymax = int(ymax * scale)
#                 scaled_boxes.append([xmin, ymin, xmax, ymax])

#                 regions[ymin:ymax, xmin:xmax] = thresholded_cam[ymin:ymax, xmin:xmax]
        
#             boxes_tensor = torch.tensor(scaled_boxes)
#             cam_tensor = torch.from_numpy(thresholded_cam)

            
#             cam_tensor = cam_tensor.unsqueeze(0).repeat(3, 1, 1)  

            
#             H, W = thresholded_cam.shape
#             roi_mask = np.zeros((H, W), dtype=bool)

#             for (xmin, ymin, xmax, ymax) in scaled_boxes:
#                 xmin = np.clip(xmin, 0, W-1); xmax = np.clip(xmax, 0, W)
#                 ymin = np.clip(ymin, 0, H-1); ymax = np.clip(ymax, 0, H)
#                 roi_mask[ymin:ymax, xmin:xmax] = True

#             total_mass  = thresholded_cam.sum()
#             inside_mass = thresholded_cam[roi_mask].sum()
#             outside_mass = total_mass - inside_mass
#             # print(inside_mass, outside_mass)
#             coverage = inside_mass / (total_mass + 1e-8)
#             # print(coverage)
#             total_cov += coverage
            
#             # total_area = (thresholded_cam > 0).sum()
#             # inside_area = ((thresholded_cam > 0) & roi_mask).sum()
#             # area_cov = inside_area / (total_area + 1e-8)
#             # print(area_cov)


#             img = draw_bounding_boxes(cam_tensor, boxes_tensor, width=1,
#                                             colors="red", 
#                                             fill=False)

#             # transform this image to PIL image
#             img = torchvision.transforms.ToPILImage()(img)

#             # display output
#             #img.show()
#             regions_tensor = torch.tensor(regions)
#             # plt.imshow(regions_tensor)
#             # plt.show()
#             outputpath = os.path.join(des_path, f"frame_{i}.png")
#             cam_outPath = os.path.join(des_path, f"frame_{i}_cam.png")
#             save_image(regions_tensor, outputpath)
#             save_image(cam_tensor, cam_outPath)
            

#             # plt.imshow(thresholded_cam)
#             # plt.show()


#             cam_image = show_cam_on_image(inp_state, grayscale_cam, use_rgb=True)
#             cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)
            
#             # model_outputs = cam.outputs
        
#         gb_model = GuidedBackpropReLUModel(model=policy_net, device=device)
#         gb = gb_model(state_tensor, target_category=None)

#         cam_mask = cv2.merge([grayscale_cam, grayscale_cam, grayscale_cam])
#         cam_gb = deprocess_image(cam_mask * gb[:,:,:3])
#         gb = deprocess_image(gb)

#         # os.makedirs(des_path, exist_ok=True)

#         # cam_output_path = os.path.join(des_path, f'explanation_{i}_cam.jpg')
#         # # gb_output_path = os.path.join(des_path, f'explanation_{i}_gb.jpg')
#         # # cam_gb_output_path = os.path.join(des_path, f'explanation_{i}_cam_gb.jpg')

#     avg_cov = total_cov/len(frames)
#     print(avg_cov)
#     writer.writerow([episode, float(avg_cov)])
    

#         # # images = np.hstack((np.uint8(225*img_rgba), cam, visualization))

#         # cv2.imwrite(cam_output_path, cam_image)
#         # cv2.imwrite(gb_output_path, gb)
#         # cv2.imwrite(cam_gb_output_path, cam_gb)
            
#         # print()
#         # cam = np.uint8(255*grayscale_cam)
#         # cam = cv2.merge([cam, cam, cam])
#         # cam = cv2.cvtColor(cam, cv2.COLOR_RGB2RGBA)

#         # images = np.hstack((np.uint8(225*state), cam, visualization))
#         # ##img = Image.fromarray(images)
#         # img_name = os.path.join(des_path, f'explanation_{i}.png')
#         # img = Image.fromarray(visualization)
#         # img.save(img_name)