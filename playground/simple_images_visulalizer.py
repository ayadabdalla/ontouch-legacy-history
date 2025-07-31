# visualize images from a folder
import cv2
import os
import numpy as np
def load_images_from_folder(folder):
    images = []
    for filename in sorted(os.listdir(folder)):
        img_path = os.path.join(folder, filename)
        if os.path.isfile(img_path):
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
    return images

if __name__ == "__main__":
    folder_path = '/mnt/dataset_drive/ayad/data/recordings/pick_and_place/extracted_recording_1751038410/orbbec_color_images'
    images = load_images_from_folder(folder_path)
    
    if len(images) == 0:
        print("No images found or unable to load images.")
        exit(1)
    for i, img in enumerate(images[130:165]):
        print(img.shape)
        # reduce size to half
        img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
        # convert to RGB
        cv2.imshow(f'Image', img)
        cv2.waitKey(1)
        if i == 0:
            if cv2.waitKey(0) & 0xFF == ord('q'):
                break
    
    cv2.destroyAllWindows()