import os
import numpy as np
import cv2

collection_dir = '/home/epon04yc/ontouch/data/recordings/pick_and_place'
file_name = 'recording_1751038294.npz'
collection_path = f"{collection_dir}/{file_name}"
collection_set = np.load(collection_path, allow_pickle=True)

# Output base directory
output_base = os.path.join(collection_dir, f"extracted_{file_name.split('.')[0]}")
os.makedirs(output_base, exist_ok=True)

rs1_images = collection_set['rs1_color_images']
rs2_images = collection_set['rs2_color_images']
orbbec_images = collection_set['orbbec_color_images']
grips = collection_set['gripper_widths']


# print(f"rs1_images shape: {rs1_images.shape}")
# print(f"rs2_images shape: {rs2_images.shape}")
print(f"orbbec_images shape: {orbbec_images.shape}")

for i, img_rs1, img_rs2, img_orbbec, grip in zip(range(len(rs1_images)), rs1_images, rs2_images, orbbec_images,grips):
    if grip <= 0.9:
        if img_rs1 != None:
            img_rs1 = cv2.cvtColor(img_rs1, cv2.COLOR_BGR2RGB)
            cv2.imshow(f"rs1_image", img_rs1)
        if img_rs2 != None:
            img_rs2 = cv2.cvtColor(img_rs2, cv2.COLOR_BGR2RGB)
            cv2.imshow(f"rs2_image", img_rs2)
        cv2.imshow(f"orbbec_image", img_orbbec)
        print(i)
        cv2.waitKey(0)
cv2.destroyAllWindows()
