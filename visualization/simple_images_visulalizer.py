# visualize images from a folder
import cv2
import os
import numpy as np
from omegaconf import OmegaConf
def load_images_from_folder(folder):
    images = []
    for filename in sorted(os.listdir(folder)):
        img_path = os.path.join(folder, filename)
        if os.path.isfile(img_path):
            img = cv2.imread(img_path)
            if "rs" in img_path:
                # convert BGR to RGB
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img is not None:
                images.append(img)
    return images

if __name__ == "__main__":
    cfg = OmegaConf.load("conf/data_visualizer.yaml")
    folder_path = cfg.base
    if not os.path.basename(folder_path).startswith("extracted_"):
        for item in os.listdir(folder_path):
            if item.startswith("extracted_") and os.path.isdir(os.path.join(folder_path, item)):
                folder_path = os.path.join(folder_path, item)
                break
    images = load_images_from_folder(f"{folder_path}/{cfg.images_folder}")

    if len(images) == 0:
        print("No images found or unable to load images.")
        exit(1)
    else:
        print(f"Loaded {len(images)} images from {folder_path}")
    for i, img in enumerate(images):
        print(img.shape)
        print(f"Displaying image {i+1}/{len(images)}")
        # reduce size to half
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
        # convert to RGB
        cv2.imshow(f'Image', img)
        cv2.waitKey(100)
        if i == 0:
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()