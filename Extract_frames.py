import cv2
import os


def FrameCapture(path): 
  
    vidObj = cv2.VideoCapture(path)
    fps = vidObj.get(cv2.CAP_PROP_FPS)
    total_frames = int(vidObj.get(cv2.CAP_PROP_FRAME_COUNT))
    print(total_frames)
    frames = 30
    frame_int = int(fps/frames)
    print(fps)
    n = 0 
    path = 'C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\xai\\v2_frames\\'
    #Used as counter variable 
    count = 0
    # checks whether frames were extracted 
    success = 1

    while success: 

        success, image = vidObj.read() 
        if success==False:
            break
        if fps < frames:
            cv2.imwrite("{}_frame{}.jpg".format(path, count), image)
            count += 1
        else:
            if n%frame_int==0:
                # Saves t100 frames per second
                cv2.imwrite("{}_frame{}.jpg".format(path, count), image) 
                count += 1
        n = n+1


FrameCapture('C:\\Users\\fa578s\\Desktop\\XAI\\RL_ASV-version2\\version2_video\\episode-episode-2.mp4')