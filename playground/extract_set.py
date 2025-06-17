import os
import numpy as np
import cv2

collection_dir = '/home/epon04yc/ontouch/data/recordings/pick_and_place'
file_name = 'recording_1749567224.npz'
collection_path = f"{collection_dir}/{file_name}"
collection_set = np.load(collection_path, allow_pickle=True)

# Output base directory
output_base = os.path.join(collection_dir, f"extracted_{file_name.split('.')[0]}")
os.makedirs(output_base, exist_ok=True)

for key in collection_set:
    print(f"\nProcessing key: {key}")
    data = collection_set[key]
    # print data shape
    print(f"Data shape: {data.shape}")

    key_dir = os.path.join(output_base, key)
    os.makedirs(key_dir, exist_ok=True)

    if isinstance(data, np.ndarray):
        # Save each item in the ndarray if it's multi-dimensional
        if data.ndim == 4 or (data.ndim == 3 and data.shape[-1] not in [3,4]):
            for i, img in enumerate(data):
                img_path = os.path.join(key_dir, f"{i:05d}.png")
                cv2.imwrite(img_path, img)
        else:
            np.save(os.path.join(key_dir, f"{key}.npy"), data)

    elif isinstance(data, list):
        for i, item in enumerate(data):
            if isinstance(item, np.ndarray):
                if item.ndim >= 2 and item.shape[-1] in [1, 3, 4]:
                    img_path = os.path.join(key_dir, f"{i:05d}.png")
                    cv2.imwrite(img_path, item)
                else:
                    np.save(os.path.join(key_dir, f"{i:05d}.npy"), item)
            else:
                with open(os.path.join(key_dir, f"{i:05d}.txt"), 'w') as f:
                    f.write(str(item))

    elif isinstance(data, dict):
        for subkey, value in data.items():
            sub_path = os.path.join(key_dir, f"{subkey}.npy")
            np.save(sub_path, value)

    else:
        with open(os.path.join(key_dir, f"{key}.txt"), 'w') as f:
            f.write(str(data))
