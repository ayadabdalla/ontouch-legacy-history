import cv2
import numpy as np

collection_set = np.load("/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975.npz", allow_pickle=True)

# for key in collection_set.files:
#     print(f"Key: {key}, Type: {type(collection_set[key])}, Shape: {getattr(collection_set[key], 'shape', 'N/A')}")
#     if isinstance(collection_set[key], np.ndarray):
#         print(f"Array shape: {collection_set[key].shape}")
#     elif isinstance(collection_set[key], list):
#         print(f"List length: {len(collection_set[key])}")
#     else:
#         print("Unknown type or not an array/list.")
# import matplotlib.pyplot as plt

# for key in collection_set.keys():
#     if key == "digit1_frames":
#         digit1_frames = collection_set[key]
#         print(f"Digit 1 frames shape: {digit1_frames.shape}")
        
#         if digit1_frames.ndim == 4:
#             N, H, W, C = digit1_frames.shape
#             print(f"Number of frames: {N}, Height: {H}, Width: {W}, Channels: {C}")
            
#             if digit1_frames.size > 0:
#                 digit1_frames_float = digit1_frames.astype(np.float32)
#                 mean_frame = np.mean(digit1_frames_float, axis=0)
                
#                 diff = digit1_frames_float - mean_frame
#                 squared_diff = np.square(diff)
#                 differences = np.sqrt(np.sum(squared_diff, axis=(1, 2, 3)))
                
#                 most_different_index = np.argmax(differences)
#                 most_different_frame = digit1_frames[most_different_index]  # original dtype
                
#                 print(f"Most different frame index: {most_different_index}")
#                 print(f"Most different frame shape: {most_different_frame.shape}")
                
#                 # Display the frame
#                 plt.imshow(most_different_frame)
#                 plt.title(f"Most Different Frame (Index {most_different_index})")
#                 plt.axis('off')
#                 plt.show()
#             else:
#                 print("No frames found in digit1_frames.")
#         else:
#             print("Unexpected shape for digit1_frames.")

# display all digit1_frames
# digit1_frames = collection_set["digit1_frames"]
grips = collection_set["gripper_widths"]
gripper_states = collection_set["gripper_state"]
images = collection_set["color_images"]
# digit2_frames = collection_set["digit2_frames"]

# create an rgb directory
import os
if not os.path.exists("/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/rgb_frames_closed"):
    os.makedirs("/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/rgb_frames_closed")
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
    if grip>=0.89:
        # if i>0:
        #     cv2.destroyAllWindows()
        # cv2.imshow(f"full visual information", image)
        # print(f"Gripper Width: {grip}")
        # cv2.imshow(f"Digit 1 Frame", frame)
        # cv2.imshow(f"Digit 2 Frame", frame2)
        # if cv2.waitKey(0) & 0xFF == ord('q'):
        #     break
        # save the image
        cv2.imwrite(f"/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/rgb_frames_closed/frame_{i}.png", image)
        # #save the digit1 frame
        # cv2.imwrite(f"/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit1_frames/frame_{i}.png", frame)
        # #save the digit2 frame
        # cv2.imwrite(f"/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/digit2_frames/frame_{i}.png", frame2)
        i+=1
cv2.destroyAllWindows()

