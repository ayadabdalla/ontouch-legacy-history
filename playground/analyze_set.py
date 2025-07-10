import os
import numpy as np
import cv2

# collection_dir = '/home/epon04yc/ontouch/data/recordings/pick_and_place'
collection_dir = '/home/epon04yc/ontouch/data/recordings/pick_and_place'
file_name = 'recording_1749632905.npz'
# file_name = 'recording_1749567224.npz'
collection_path = f"{collection_dir}/{file_name}"
collection_set = np.load(collection_path, allow_pickle=True)

# Output base directory
output_base = os.path.join(collection_dir, f"extracted_{file_name.split('.')[0]}")
os.makedirs(output_base, exist_ok=True)

print(collection_set.keys())
rs1_images = collection_set['rs1_color_images']
rs2_images = collection_set['rs2_color_images']
orbbec_images = collection_set['orbbec_color_images']
grips = collection_set['gripper_widths']



print(f"rs1_images shape: {rs1_images.shape}")
print(f"rs2_images shape: {rs2_images.shape}")
print(f"orbbec_images shape: {orbbec_images.shape}")

def display_images_with_grip_check(rs1_images, rs2_images, orbbec_images, grips):
    for i, img_rs1, img_rs2, img_orbbec, grip in zip(range(len(rs1_images)), rs1_images, rs2_images, orbbec_images,grips):
        if grip <= 0.9:
            if img_rs1 is not None:
                img_rs1 = cv2.cvtColor(img_rs1, cv2.COLOR_BGR2RGB)
                cv2.imshow(f"rs1_image", img_rs1)
            if img_rs2 is not None:
                img_rs2 = cv2.cvtColor(img_rs2, cv2.COLOR_BGR2RGB)
                cv2.imshow(f"rs2_image", img_rs2)
            cv2.imshow(f"orbbec_image", img_orbbec)
            print(i)
            cv2.waitKey(0)

# display_images_with_grip_check(rs1_images, rs2_images, orbbec_images, grips)
# cv2.destroyAllWindows()
# for key in collection_set:
#     print(f"Key: {key}, Type: {type(collection_set[key])}, Shape: {getattr(collection_set[key], 'shape', 'N/A')}")
# # save dataset to disk
# for key in collection_set:
#     print(f"\nProcessing key: {key}")
#     data = collection_set[key]
#     key_dir = os.path.join(output_base, key)
#     os.makedirs(key_dir, exist_ok=True)

#     if isinstance(data, np.ndarray):
#         # Save each item in the ndarray if it's multi-dimensional
#         if data.ndim == 4 or (data.ndim == 3 and data.shape[-1] in [1, 3, 4]):
#             for i, img in enumerate(data):
#                 img_path = os.path.join(key_dir, f"{i:05d}.png")
#                 cv2.imwrite(img_path, img)
#         else:
#             np.save(os.path.join(key_dir, f"{key}.npy"), data)

#     elif isinstance(data, list):
#         for i, item in enumerate(data):
#             if isinstance(item, np.ndarray):
#                 if item.ndim >= 2 and item.shape[-1] in [1, 3, 4]:
#                     img_path = os.path.join(key_dir, f"{i:05d}.png")
#                     cv2.imwrite(img_path, item)
#                 else:
#                     np.save(os.path.join(key_dir, f"{i:05d}.npy"), item)
#             else:
#                 with open(os.path.join(key_dir, f"{i:05d}.txt"), 'w') as f:
#                     f.write(str(item))

#     elif isinstance(data, dict):
#         for subkey, value in data.items():
#             sub_path = os.path.join(key_dir, f"{subkey}.npy")
#             np.save(sub_path, value)

#     else:
#         with open(os.path.join(key_dir, f"{key}.txt"), 'w') as f:
#             f.write(str(data))