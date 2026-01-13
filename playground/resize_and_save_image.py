# resize and save an image to a specific size
import cv2
import os
def resize_and_save_image(input_path, output_path, size=(1920, 1080)):
    """
    Resize an image to a specific size and save it.
    
    :param input_path: Path to the input image.
    :param output_path: Path to save the resized image.
    :param size: Tuple of (width, height) for the resized image.
    """
    # Read the image
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError(f"Image at {input_path} could not be loaded.")
    
    # Resize the image
    resized_img = cv2.resize(img, size)
    
    # Save the resized image
    cv2.imwrite(output_path, resized_img)
    print(f"Resized image saved to {output_path}")
if __name__ == "__main__":
    # Example usage
    input_image_path = "/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/rgb_frames/frame_0.png" #TODO:: use cfg file
    output_image_path = "/home/epon04yc/ontouch/robot_shortcuts/recordings/utn_cup_pick_and_place/recording_1749027975/rgb_frames/resized_image.png" #TODO:: use cfg file
    
    # Resize and save the image
    resize_and_save_image(input_image_path, output_image_path, size=(1920, 1080))