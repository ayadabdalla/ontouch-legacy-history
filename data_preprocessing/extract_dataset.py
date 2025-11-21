import os
import numpy as np
import cv2
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import glob
from omegaconf import OmegaConf


class DataExporter(ABC):
    """Abstract base class for different data export strategies."""
    
    @abstractmethod
    def export(self, data: Any, output_path: Path, key: str) -> None:
        pass


class ImageExporter(DataExporter):
    """Strategy for exporting image data."""
    
    def export(self, data: Any, output_path: Path, key: str) -> None:
        if isinstance(data, np.ndarray):
            if data.ndim == 4 or (data.ndim == 3 and data.shape[-1] in [1, 3, 4]):
                for i, img in enumerate(data):
                    img_path = output_path / f"{i:05d}.png"
                    cv2.imwrite(str(img_path), img)
            else:
                np.save(output_path / f"{key}.npy", data)

        elif isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, np.ndarray) and item.ndim >= 2 and item.shape[-1] in [1,3,4]:
                    img_path = output_path / f"{i:05d}.png"
                    cv2.imwrite(str(img_path), item)


class NumericDataExporter(DataExporter):
    def export(self, data: Any, output_path: Path, key: str) -> None:
        np.save(output_path / f"{key}.npy", data)


class TextDataExporter(DataExporter):
    def export(self, data: Any, output_path: Path, key: str) -> None:
        with open(output_path / f"{key}.txt", 'w') as f:
            f.write(str(data))


class ImageDisplayer:
    def __init__(self, grip_threshold: float = 0.9):
        self.grip_threshold = grip_threshold
    
    def display_filtered_images(self, rs1_images=None, rs2_images=None,
                                orbbec_images=None, digit_1_frames=None, 
                                digit_2_frames=None, grips=None):
        
        available_images = [img for img in 
                            [rs1_images, rs2_images, orbbec_images, digit_1_frames, digit_2_frames]
                            if img is not None and len(img) > 0]

        if not available_images:
            print("No valid image data available for display.")
            return
        
        num_frames = len(available_images[0])

        if grips is None:
            grips = np.zeros(num_frames)
        
        for i in range(num_frames):
            if grips is None or i >= len(grips) or grips[i] <= self.grip_threshold:
                self._display_image_set(
                    rs1_images[i] if rs1_images is not None else None,
                    rs2_images[i] if rs2_images is not None else None,
                    orbbec_images[i] if orbbec_images is not None else None,
                    digit_1_frames[i] if digit_1_frames is not None else None,
                    digit_2_frames[i] if digit_2_frames is not None else None,
                    i
                )
    
    def _display_image_set(self, img_rs1, img_rs2, img_orbbec, img_digit_1, img_digit_2, index):
        if img_rs1 is not None:
            cv2.imshow("rs1_image", cv2.cvtColor(img_rs1, cv2.COLOR_BGR2RGB))
            cv2.waitKey(0)

        if img_rs2 is not None:
            cv2.imshow("rs2_image", cv2.cvtColor(img_rs2, cv2.COLOR_BGR2RGB))
            cv2.waitKey(0)

        if img_orbbec is not None:
            cv2.imshow("orbbec_image", img_orbbec)
            cv2.waitKey(0)

        if img_digit_1 is not None:
            cv2.imshow("digit_1_image", cv2.cvtColor(img_digit_1, cv2.COLOR_BGR2RGB))
            cv2.waitKey(0)

        if img_digit_2 is not None:
            cv2.imshow("digit_2_image", cv2.cvtColor(img_digit_2, cv2.COLOR_BGR2RGB))
            cv2.waitKey(0)

        print(f"Image index: {index}")
        cv2.waitKey(0)


class DataCollectionProcessor:
    def __init__(self, collection_dir: str, file_name: str, display: bool = False):
        self.collection_dir = Path(collection_dir)
        self.file_name = file_name

        # SAFELY BUILD OUTPUT PATH
        p = Path(file_name)
        parent_name = p.parent.name
        rec_name = p.stem
        self.output_base = self.collection_dir / parent_name / f"extracted_{rec_name}"

        self.collection_path = self.collection_dir / file_name
        self.collection_set = None
        self.display = display

        self.exporters = {
            'image': ImageExporter(),
            'numeric': NumericDataExporter(),
            'text': TextDataExporter()
        }

        self.displayer = ImageDisplayer()

    def process(self):
        self._validate_file()
        self._load_data()
        self._create_output_directory()
        self._print_data_info()
        self._display_images()
        self._cleanup()

    def _validate_file(self):
        print(f"Collection path: {self.collection_path}")
        if not self.collection_path.is_file():
            raise FileNotFoundError(f"File not found: {self.collection_path}")

    def _load_data(self):
        self.collection_set = np.load(str(self.collection_path), allow_pickle=True)
        print(f"Available keys: {list(self.collection_set.keys())}")

    def _create_output_directory(self):
        self.output_base.mkdir(exist_ok=True, parents=True)

    def _print_data_info(self):
        if not self.collection_set:
            return

        for scale_key in ['rsD405_depth_scale', 'rsD435_depth_scale']:
            if scale_key in self.collection_set:
                print(f"{scale_key}: {self.collection_set[scale_key]}")

        for key in ['rsD405_color_images', 'rsD435_color_images', 'orbbec_color_images']:
            if key in self.collection_set:
                print(f"{key} shape: {self.collection_set[key].shape}")

    def _display_images(self):
        if not self.collection_set or not self.display:
            return
        
        self.displayer.display_filtered_images(
            self.collection_set.get('rsD405_color_images'),
            self.collection_set.get('rsD435_color_images'),
            self.collection_set.get('orbbec_color_images'),
            self.collection_set.get('digit1_frames'),
            self.collection_set.get('digit2_frames'),
            self.collection_set.get('gripper_widths')
        )

    def _cleanup(self):
        cv2.destroyAllWindows()

    def export_data(self):
        if not self.collection_set:
            print("No data loaded. Run process() first.")
            return
        
        for key, data in self.collection_set.items():
            print(f"Processing key: {key}")
            key_dir = self.output_base / key
            key_dir.mkdir(exist_ok=True)

            exporter = self._get_exporter_for_data(data, key)
            exporter.export(data, key_dir, key)

    def _get_exporter_for_data(self, data, key=""):
        image_keywords = ['image', 'depth', 'color', 'rgb', 'camera', 'frame']
        numeric_keywords = ['pose', 'position', 'joint', 'angle', 'gripper', 'width', 'scale', 'timestamp']

        key_lower = key.lower()

        if any(k in key_lower for k in image_keywords):
            return self.exporters['image']

        if any(k in key_lower for k in numeric_keywords):
            return self.exporters['numeric']

        return self.exporters['text']


def main():
    cfg = OmegaConf.load("data_preprocessing/conf/data_extraction.yaml")
    collection_dir = cfg.collection_dir

    file_names = []

    for root, dirs, files in os.walk(collection_dir):
        for f in files:
            if f.endswith('.npz') and not f.startswith("manifest"):

                extracted_folder = os.path.join(root, f"extracted_{f.split('.')[0]}")
                if os.path.isdir(extracted_folder):
                    continue  # skip already extracted files

                folder_name = os.path.basename(root)  # FIXED
                file_names.append(os.path.join(folder_name, f))

    file_names.sort()

    for file_name in file_names:
        if not file_name.endswith(".npz"):
            continue
        
        processor = DataCollectionProcessor(collection_dir, file_name, display=False)
        
        try:
            processor.process()
            processor.export_data()
        except Exception as e:
            print(f"Error processing {file_name}: {e}")


if __name__ == "__main__":
    main()
