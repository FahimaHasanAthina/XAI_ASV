import pandas as pd
import cv2
import os
import torch
import torchvision
from torchvision.io import read_image
from torchvision.utils import draw_bounding_boxes

base_path = "C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs"

episodes = [
    d for d in os.listdir(base_path)
    if os.path.isdir(os.path.join(base_path, d))
]

agent_width = 6
agent_height = 4
goal_radius = 3
count = 1
scale = 6
boxes = []

for episode in episodes:

    episode_pos_path = os.path.join("C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs", episode)

    df = pd.read_csv(os.path.join("C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-1.1\\demo_runs", episode, "positions.csv"))
    

    # frame_path = "demo_runs/episode_0001/frames/step_00255.png"
    # frame = read_image(frame_path)

   

    for i in range(0, len(df)):
        x = df.loc[i, 'x']
        y = df.loc[i, 'y']
        x_min = (x-6)*scale
        x_max = (x+6)*scale
        y_min = (100-y-4)*scale
        y_max = (100-y+4)*scale
        box = [x_min, y_min, x_max, y_max]
        boxes.append(box)
        df.loc[i, 'x_min'] = x_min
        df.loc[i, 'y_min'] = y_min
        df.loc[i, 'x_max'] = x_max
        df.loc[i, 'y_max'] = y_max
        
    df.to_csv(os.path.join(episode_pos_path, "positions.csv"), index=False)

    # boxes_tensor = torch.tensor(boxes)

    # # draw bounding box and fill color
    # img = draw_bounding_boxes(frame, boxes_tensor, width=1,
    #                             colors="red", 
    #                             fill=False)

    # # transform this image to PIL image
    # img = torchvision.transforms.ToPILImage()(img)

    # # display output
    # img.show()
    # break

