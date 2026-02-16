# visualize images from a folder
import cv2
import os
import numpy as np
from omegaconf import OmegaConf
def load_images_from_folder(folder):
    images = []
    images_paths = []
    for filename in sorted(os.listdir(folder)):
        img_path = os.path.join(folder, filename)        
        if os.path.isfile(img_path):
            img = cv2.imread(img_path)
            if img is not None and img.size > 0 and len(img.shape) == 2:  # single channel
                # handle depth datatype first
                if img.dtype == np.uint16:
                    # convert to float32 and scale to meters (assuming depth in millimeters)
                    img = img.astype(np.float32) / 1000.0
                elif img.dtype == np.uint8:
                    # convert to float32 and scale to [0, 1]
                    img = img.astype(np.float32) / 255.0
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif "rsD" in img_path:
                # convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img is not None:
                images.append(img)
                images_paths.append(img_path)
    return images, images_paths

if __name__ == "__main__":
    cfg = OmegaConf.load("conf/data_visualizer.yaml")
    folder_path = cfg.base
    if not os.path.basename(folder_path).startswith("extracted_"):
        for item in os.listdir(folder_path):
            if item.startswith("extracted_") and os.path.isdir(os.path.join(folder_path, item)):
                folder_path = os.path.join(folder_path, item)
                break
    images, images_paths = load_images_from_folder(f"{folder_path}/{cfg.images_folder}")

    if len(images) == 0:
        print("No images found or unable to load images.")
        exit(1)
    else:
        print(f"Loaded {len(images)} images from {folder_path}")
    part_size = len(images) // 6
    for i, img in enumerate(zip(images, images_paths)):
        # only process images in the 3rd part (indices 2*part_size to 3*part_size-1)
        # and the 6th part (indices 5*part_size to end)
        if not (2 * part_size <= i < 3 * part_size or 5 * part_size <= i):
            continue

        cv2.destroyAllWindows()
        print(img[0].shape)
        print(f"Displaying image {i+1}/{len(images)}")
        # reduce size to half
        image = cv2.resize(img[0], (img[0].shape[1] // 2, img[0].shape[0] // 2))
        # convert to RGB
        cv2.imshow(f'{os.path.basename(img[1])}', image)
        cv2.waitKey(0)
        if i == 0:
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()