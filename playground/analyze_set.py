import sys
import cv2
import numpy as np

collection_dir = '/home/epon04yc/ontouch/data/recordings/pick_and_place'
file_name = 'recording_1749567224.npz'
collection_path = f"{collection_dir}/{file_name}"
collection_set = np.load(collection_path, allow_pickle=True)

grips = collection_set["gripper_widths"]
gripper_states = collection_set["gripper_state"]
images = collection_set["orbbec_color_images"]
print(images.shape)
print(grips.shape)
# digit2_frames = collection_set["digit2_frames"]

# create an rgb directory
import os
if not os.path.exists(f"{collection_dir}/rgb_frames_closed"):
    os.makedirs("/home/epon04yc/ontouch/recordings/pick_and_place/recording_1749567224/rgb_frames_closed")
# #create a directory for digit1 frames
# if not os.path.exists("/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit1_frames"):
#     os.makedirs("/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit1_frames")
# #create a directory for digit2 frames
# if not os.path.exists("/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit2_frames"):
#     os.makedirs("/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit2_frames") 
# round to int
import matplotlib.pyplot as plt
i=0
# for frame,frame2, grip,image in zip(digit1_frames,digit2_frames,grips,images):
for grip, image in zip(grips, images):
    if grip<=0.9:
        # if i>0:
        #     cv2.destroyAllWindows()
        # cv2.imshow(f"full visual information", image)
        # print(f"Gripper Width: {grip}")
        # cv2.imshow(f"Digit 1 Frame", frame)
        # cv2.imshow(f"Digit 2 Frame", frame2)
        # if cv2.waitKey(0) & 0xFF == ord('q'):
        #     break
        # save the image
        cv2.imwrite(f"/home/epon04yc/ontouch/recordings/pick_and_place/recording_1749567224/rgb_frames_closed/frame_{i}.png", image)
        # #save the digit1 frame
        # cv2.imwrite(f"/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit1_frames/frame_{i}.png", frame)
        # #save the digit2 frame
        # cv2.imwrite(f"/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit2_frames/frame_{i}.png", frame2)
        i+=1
cv2.destroyAllWindows()

