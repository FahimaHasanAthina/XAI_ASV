import os
import cv2

frames_path = 'C:\\Users\\fa578s\\Desktop\XAI\\RL_ASV-version2\\xai\\lrp_explanation'
frames = os.listdir(frames_path)
video_name = 'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\lrp_explanation_video\\episode_18.mp4'
frame = cv2.imread(os.path.join(frames_path, frames[0]))
frame = cv2.resize(frame, (256, 256))
height, width, layers = frame.shape

fc = cv2.VideoWriter_fourcc(*"mp4v")

video = cv2.VideoWriter(video_name, fc, 30, (height, width))

for i in range(len(frames)):
    img_path = os.path.join(frames_path, f'explanation_{i}.png')  
    img = cv2.imread(img_path)
    img = cv2.resize(img, (256, 256))
    video.write(img)


cv2.destroyAllWindows()
video.release()
