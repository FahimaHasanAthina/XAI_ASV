import torch
import os
import cv2
import numpy as np
from PyTorchRelevancePropagationmaster.src.lrp import LRPModel
from PyTorchRelevancePropagationmaster.projects.per_image_lrp.visualize import plot_relevance_scores
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import gymnasium as gym
from demo import DQN_CNN
from torchvision.utils import draw_bounding_boxes
import torchvision
from channel_crossing_env import ChannelCrossingEnv
import pandas as pd
from collections import deque
from torchvision.utils import save_image
import csv




model_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\model\\ckpt_1000000_2.pth"
episode_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs\\episode_0002\\"

render_mode = 'rgb_array'
env = ChannelCrossingEnv(render_mode=render_mode)
num_actions = env.action_space.n

# csv_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs\\lrp_avg_coverage_95.csv"
# csv_f = open(csv_path, "w", newline="")
# writer = csv.writer(csv_f)
# writer.writerow(["episode", "avg_cov"])


frames = os.listdir(os.path.join(episode_path, "frames\\"))
# init model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
policy_net = DQN_CNN(num_actions).to(device)
checkpoint = torch.load(model_path, map_location=device)
policy_net.load_state_dict(checkpoint['model_state'])
policy_net.eval()

def LRP_exp(input_tensor, model, rgb_image, fr, des_path):
    input_tensor = input_tensor.to(torch.float32)
    lrp_model = LRPModel(model)
    r = lrp_model.forward(input_tensor)
    plot_relevance_scores(x=rgb_image, r=r, name=f'explanation_{fr}.png', outdir=des_path)
    return r


# base_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs"
# episodes = [
#     d for d in os.listdir(base_path)
#     if os.path.isdir(os.path.join(base_path, d))
# ]
des_path = os.path.join(episode_path, "exp_with_lrp")
os.makedirs(des_path, exist_ok=True)


for i, fr in enumerate(frames):
        name = f'step_{str(i+1).zfill(5)}.png'
        rgb_img = cv2.imread(os.path.join(episode_path,"frames\\", name))
        motion_frames = deque(maxlen=4)
        rgb_img = cv2.resize(rgb_img, (84, 84))
        gray = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)/255
        for _ in range(4):
            motion_frames.append(gray)
        state = np.stack(motion_frames, axis=0)

        state_tensor = torch.from_numpy(state).float()       # convert to float32 tensor
        state_tensor = state_tensor.unsqueeze(0).to(device) 
        lrp_exp = LRP_exp(state_tensor, policy_net, torch.tensor(rgb_img), i, des_path)

        # for i in range(4):
        #     # input_img = f'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\frames\\with_immitation\\epi_12\\_frame{fr + i}.jpg'
        #     input_img = os.path.join(frame_path, f'step_{str(i+1).zfill(5)}.png')
        #     rgb_img = cv2.imread(input_img)
        #     rgb_img = cv2.resize(rgb_img, (84, 84))
        #     grayscale_image = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)/255
        #     input_images.append(grayscale_image)

            
        # plt.imshow(lrp_exp)
        # plt.show()


        # if len(input_images) != 4:
        #     break

        # input_img = np.stack(input_images, axis=0)
        # input_tensor = torch.tensor(input_img, requires_grad=True)
        # input_tensor = input_tensor.unsqueeze(0)
        # input_tensor = input_tensor.to(device)

   

# for episode in episodes:
#     des_path = os.path.join("C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs", episode, "exp_with_box_lrp")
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

#     scale = 84 / 600
#     total_cov = 0

#     for i, fr in enumerate(frames):
#         name = f'step_{str(i+1).zfill(5)}.png'
#         rgb_img = cv2.imread(os.path.join(frame_path, name))
#         motion_frames = deque(maxlen=4)
#         rgb_img = cv2.resize(rgb_img, (84, 84))
#         gray = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)/255
#         for _ in range(4):
#             motion_frames.append(gray)
#         state = np.stack(motion_frames, axis=0)

#         state_tensor = torch.from_numpy(state).float()       # convert to float32 tensor
#         state_tensor = state_tensor.unsqueeze(0).to(device) 
#         lrp_exp = LRP_exp(state_tensor, policy_net, torch.tensor(rgb_img))

#         # for i in range(4):
#         #     # input_img = f'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\frames\\with_immitation\\epi_12\\_frame{fr + i}.jpg'
#         #     input_img = os.path.join(frame_path, f'step_{str(i+1).zfill(5)}.png')
#         #     rgb_img = cv2.imread(input_img)
#         #     rgb_img = cv2.resize(rgb_img, (84, 84))
#         #     grayscale_image = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2GRAY)/255
#         #     input_images.append(grayscale_image)

#         step_number = i + 1
#         row = grouped.loc[step_number]

#         threshold = np.percentile(lrp_exp, 95)
#         lrp_exp = np.where(lrp_exp >= threshold, lrp_exp, 0)
#         boxes = list(zip(row["x_min"], row["y_min"], row["x_max"], row["y_max"]))
#         scaled_boxes = []
#         regions = np.zeros((84, 84))
#         for (xmin, ymin, xmax, ymax) in boxes:
#             xmin = int(xmin * scale)
#             ymin = int(ymin * scale)
#             xmax = int(xmax * scale)
#             ymax = int(ymax * scale)
#             scaled_boxes.append([xmin, ymin, xmax, ymax])

#             regions[ymin:ymax, xmin:xmax] = lrp_exp[ymin:ymax, xmin:xmax]
            
#         boxes_tensor = torch.tensor(scaled_boxes)
#         lrp_norm = lrp_exp - lrp_exp.min()
#         if lrp_norm.max()>0:
#             lrp_norm = lrp_norm/lrp_norm.max()
#         lrp_norm = (lrp_norm*255).astype("uint8")
#         lrp_tensor = torch.from_numpy(lrp_norm)

#         H, W = lrp_exp.shape
#         roi_mask = np.zeros((H, W), dtype=bool)

#         for (xmin, ymin, xmax, ymax) in scaled_boxes:
#             xmin = np.clip(xmin, 0, W-1); xmax = np.clip(xmax, 0, W)
#             ymin = np.clip(ymin, 0, H-1); ymax = np.clip(ymax, 0, H)
#             roi_mask[ymin:ymax, xmin:xmax] = True

#         total_mass  = lrp_exp.sum()
#         inside_mass = lrp_exp[roi_mask].sum()
#         outside_mass = total_mass - inside_mass
#         # print(inside_mass, outside_mass)
#         coverage = inside_mass / (total_mass + 1e-8)
#         # print(coverage)
#         total_cov += coverage

            
#         lrp_tensor = lrp_tensor.unsqueeze(0).repeat(3, 1, 1)
#         img = draw_bounding_boxes(lrp_tensor, boxes_tensor, width=1,
#                                             colors="red", 
#                                             fill=False)
    
#         img = torchvision.transforms.ToPILImage()(img)
    
#         # img.show()
        
#         regions_norm = regions - regions.min()
#         if regions_norm.max()>0:
#             regions_norm = regions_norm/regions_norm.max()
#         regions_norm = (regions_norm)
#         regions_tensor = torch.tensor(regions_norm)
#         # plt.imshow(regions_tensor)
#         # plt.show()
#         outputpath = os.path.join(des_path, f"frame_{i}.png")
#         save_image(regions_tensor, outputpath)
            
#         # plt.imshow(lrp_exp)
#         # plt.show()


#         # if len(input_images) != 4:
#         #     break

#         # input_img = np.stack(input_images, axis=0)
#         # input_tensor = torch.tensor(input_img, requires_grad=True)
#         # input_tensor = input_tensor.unsqueeze(0)
#         # input_tensor = input_tensor.to(device)

#     avg_cov = total_cov/len(frames)
#     print(avg_cov)
#     writer.writerow([episode, float(avg_cov)])