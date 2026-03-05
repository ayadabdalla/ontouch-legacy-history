import os
import cv2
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

def highlight_differences(ref_img, img):
    # Convert to grayscale (better for difference detection)
    gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY)
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    diff = cv2.absdiff(gray_ref, gray_img)
    
    # Enhance differences (scale up to make subtle changes visible)
    diff_enhanced = cv2.convertScaleAbs(diff, alpha=40.0, beta=0)
    thresh = diff_enhanced.copy()
    
    # Create a red mask where differences are detected
    red_mask = np.zeros_like(img)
    red_mask[thresh > 5] = (0, 0, 255)  # Set differing pixels to red
    
    # Blend the red mask with the original image
    result = cv2.addWeighted(img, 0.7, red_mask, 0.3, 0)
    
    return result, thresh

def add_label(img, text, position=(10, 30)):
    """Add text label to image"""
    labeled_img = img.copy()
    cv2.putText(labeled_img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    # Add black outline for better visibility
    cv2.putText(labeled_img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(labeled_img, text, position, cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return labeled_img

def resize_to_target(img, target_width, target_height):
    """Resize image to target dimensions while maintaining aspect ratio"""
    h, w = img.shape[:2]
    
    # Calculate scaling factor to fit within target dimensions
    scale = min(target_width / w, target_height / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    
    # Resize image
    resized = cv2.resize(img, (new_w, new_h))
    
    # Create canvas with target size and center the image
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    y_offset = (target_height - new_h) // 2
    x_offset = (target_width - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    
    return canvas

def combine_images_grid(images, labels, grid_cols=3):
    """Combine images in a grid layout with labels"""
    if len(images) != len(labels):
        raise ValueError("Number of images must match number of labels")
    
    # Calculate grid dimensions
    grid_rows = (len(images) + grid_cols - 1) // grid_cols
    
    # Target size for each cell
    cell_width = 400
    cell_height = 300
    
    # Resize all images and add labels
    processed_images = []
    for img, label in zip(images, labels):
        # Handle grayscale images
        if img is None:
            img = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        # Resize to fit cell
        resized = resize_to_target(img, cell_width, cell_height)
        
        # Add label
        labeled = add_label(resized, label)
        processed_images.append(labeled)
    
    # Fill remaining cells with black images if needed
    while len(processed_images) < grid_rows * grid_cols:
        blank = np.zeros((cell_height, cell_width, 3), dtype=np.uint8)
        processed_images.append(blank)
    
    # Combine into grid
    grid_rows_list = []
    for r in range(grid_rows):
        row_images = processed_images[r * grid_cols:(r + 1) * grid_cols]
        row = np.hstack(row_images)
        grid_rows_list.append(row)
    
    combined = np.vstack(grid_rows_list)
    return combined

if __name__ == "__main__":
    experiment_path = '/home/opid30up/ontouch/data/plums/plums_2/extracted_recording_1772030918'
    folder_path = f'{experiment_path}/digit2_frames'
    second_digit_path = f'{experiment_path}/digit1_frames'
    rgb_images_path = f'{experiment_path}/rsD405_color_images'
    # target_object_path = '/mnt/dataset_drive/ayad/data/download.jpeg'
    
    images = load_images_from_folder(folder_path)
    rgb_images = load_images_from_folder(rgb_images_path)
    second_digit_images = load_images_from_folder(second_digit_path)
    # target_object_image = cv2.imread(target_object_path)
    
    if not images:
        print("No images found or unable to load images.")
        exit()
    
    print(f"Loaded {len(images)} images from {folder_path}")
    
    # Use first image as reference
    ref_image = images[3]
    ref_rgb_image = rgb_images[3]
    ref_rgb_image = cv2.cvtColor(ref_rgb_image, cv2.COLOR_BGR2RGB)
    
    # Create reference images display
    ref_images = [
        ref_rgb_image,
        ref_image,
        second_digit_images[3]
    ]
    ref_labels = [
        "Reference RGB Image",
        "Digit Left Reference", 
        "Digit Right Reference"
    ]
    
    # # Show reference images
    # ref_combined = combine_images_grid(ref_images, ref_labels, grid_cols=3)
    # cv2.imshow('Reference Images', ref_combined)
    
    for i, img in enumerate(images[4:], start=4):
        # diff_highlighted, binary_diff = highlight_differences(ref_image, img)
        print(f"Processing image {i} for differences...")
        
        if i > 0:
            rgb_image = rgb_images[i]

            
            # Prepare all 6 images for display
            display_images = [
                # ref_rgb_image,      
                # ref_image,            
                # second_digit_images[3],
                None,      # Reference for comparison
                rgb_image,                    # RGB image
                img,                         # Current Digit 1 image
                second_digit_images[i], 
                # Current Digit 2 image

            ]
            display_labels = [
                # "Reference Free RGB Frame",
                # "Reference Left Digit Frame",
                # "Reference Right Digit Frame",
                "Target Object",
                f"RGB Video Frame {i - 100}",
                f"Left Digit Video Frame {i - 100}",
                f"Right Digit Video Frame {i - 100}",
            ]
            
            # Combine all images into one display
            combined_display = combine_images_grid(display_images, display_labels, grid_cols=2)

            diff = np.subtract(img.astype(np.float32), ref_image.astype(np.float32))
            # normalize diff for visualization
            diff = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
            cv2.imshow('Optical Based Touch Sensing: Digit', diff.astype(np.uint8))  # Show the highlighted differences in a separate window
            # Show combined display
            # cv2.imshow('Optical Based Touch Sensing: Digit', combined_display)
            
            if i > 100:
                cv2.waitKey(0)  # Wait indefinitely for a key press
            else:
                cv2.waitKey(1)
    
    cv2.destroyAllWindows()