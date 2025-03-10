#!/usr/bin/env python

import cv2
import numpy as np
import argparse
import yaml
import os

class KalibrDetector:
    """
    A custom detector for Kalibr calibration targets.
    This detector can be adapted for AprilTag, checkerboard, or CircleGrid targets.
    """
    
    def __init__(self, target_type="checkerboard", target_params=None):
        """
        Initialize the detector
        
        Args:
            target_type: Type of calibration target ("checkerboard", "aprilgrid", "circlegrid")
            target_params: Parameters for the specified target type
        """
        self.target_type = target_type
        
        # Set default parameters if none provided
        if target_params is None:
            if target_type == "checkerboard":
                self.target_params = {
                    "cols": 6,
                    "rows": 7,
                    "size": 0.06  # Tag size in meters
                }
            elif target_type == "aprilgrid":
                self.target_params = {
                    "tagCols": 6,
                    "tagRows": 6,
                    "tagSize": 0.06,  # Tag size in meters
                    "tagSpacing": 0.3  # Relative tag spacing
                }
            elif target_type == "circlegrid":
                self.target_params = {
                    "cols": 6,
                    "rows": 7,
                    "size": 0.06  # Circle size in meters
                }
            else:
                raise ValueError(f"Unsupported target type: {target_type}")
        else:
            self.target_params = target_params
            
        # Initialize detector specific components
        if target_type == "aprilgrid":
            try:
                import apriltag
                self.apriltag_detector = apriltag.Detector(families="tag36h11")
            except ImportError:
                print("Warning: apriltag module not found. AprilTag detection will not work.")
                self.apriltag_detector = None
    
    def detect(self, image):
        """
        Detect the calibration target in the provided image
        
        Args:
            image: Input image (grayscale or color)
            
        Returns:
            detected: Boolean indicating if target was detected
            corners: List of detected corner points
            ids: IDs for each detected corner (for AprilTags)
        """
        # Ensure image is grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
            
        detected = False
        corners = []
        ids = None
        
        if self.target_type == "checkerboard":
            # Define checkerboard dimensions
            cols = self.target_params["cols"]
            rows = self.target_params["rows"]
            
            # Find the checkerboard
            found, corners = cv2.findChessboardCorners(
                gray, (cols, rows), 
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
            )
            
            # Refine corner detection
            if found:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                detected = True
            
        elif self.target_type == "circlegrid":
            # Define circlegrid dimensions
            cols = self.target_params["cols"]
            rows = self.target_params["rows"]
            
            # Parameters for blob detector
            params = cv2.SimpleBlobDetector_Params()
            params.filterByArea = True
            params.minArea = 100
            params.maxArea = 10000
            params.filterByCircularity = True
            params.minCircularity = 0.8
            params.maxCircularity = 1.0
            
            # Create blob detector
            detector = cv2.SimpleBlobDetector_create(params)
            
            # Detect the grid
            found, corners = cv2.findCirclesGrid(
                gray, (cols, rows), 
                flags=cv2.CALIB_CB_SYMMETRIC_GRID + cv2.CALIB_CB_CLUSTERING,
                blobDetector=detector
            )
            
            detected = found
            
        elif self.target_type == "aprilgrid" and self.apriltag_detector is not None:
            # Detect AprilTags
            detections = self.apriltag_detector.detect(gray)
            
            if len(detections) > 0:
                detected = True
                ids = []
                
                # Extract corners and IDs
                for det in detections:
                    # Get tag ID
                    tag_id = det.tag_id
                    ids.append(tag_id)
                    
                    # Get corner coordinates (clockwise from top-left)
                    tag_corners = det.corners.astype(np.float32)
                    corners.append(tag_corners)
                
                # Convert to numpy array
                corners = np.array(corners, dtype=np.float32)
                ids = np.array(ids, dtype=np.int32)
                
        return detected, corners, ids
    
    def draw_detections(self, image, corners, ids=None):
        """
        Draw the detected calibration target on the image
        
        Args:
            image: Input image
            corners: Detected corner points
            ids: IDs for each detected corner (for AprilTags)
            
        Returns:
            image: Image with drawn detections
        """
        # Create a copy of the image to draw on
        output = image.copy()
        
        if self.target_type == "checkerboard" or self.target_type == "circlegrid":
            # Draw corners for checkerboard or circlegrid
            cv2.drawChessboardCorners(
                output, 
                (self.target_params["cols"], self.target_params["rows"]), 
                corners, 
                True
            )
        
        elif self.target_type == "aprilgrid" and corners is not None:
            # Draw AprilTag detections
            if len(corners.shape) == 3:  # Multiple detections
                for i in range(corners.shape[0]):
                    # Draw the perimeter of the tag
                    points = corners[i].astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(output, [points], True, (0, 255, 0), 2)
                    
                    # Draw the tag ID
                    if ids is not None:
                        tag_id = ids[i]
                        center = np.mean(corners[i], axis=0).astype(int)
                        cv2.putText(output, str(tag_id), tuple(center), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:  # Single detection
                points = corners.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(output, [points], True, (0, 255, 0), 2)
                
        return output
    
    def export_to_kalibr_yaml(self, output_path):
        """
        Export the detector configuration to a Kalibr-compatible YAML file
        
        Args:
            output_path: Path to save the YAML file
        """
        target_config = {}
        
        if self.target_type == "checkerboard":
            target_config = {
                "target_type": "checkerboard",
                "targetCols": self.target_params["cols"],
                "targetRows": self.target_params["rows"],
                "squareSize": self.target_params["size"],
                "board_type": "simple"
            }
        
        elif self.target_type == "circlegrid":
            target_config = {
                "target_type": "circlegrid",
                "targetCols": self.target_params["cols"],
                "targetRows": self.target_params["rows"],
                "spacingMeters": self.target_params["size"],
                "asymmetric": 0
            }
        
        elif self.target_type == "aprilgrid":
            target_config = {
                "target_type": "aprilgrid",
                "tagCols": self.target_params["tagCols"],
                "tagRows": self.target_params["tagRows"],
                "tagSize": self.target_params["tagSize"],
                "tagSpacing": self.target_params["tagSpacing"]
            }
        
        # Write to YAML file
        with open(output_path, 'w') as f:
            yaml.dump(target_config, f, default_flow_style=False)
        
        print(f"Configuration saved to {output_path}")


def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Kalibr compatible calibration target detector')
    parser.add_argument('--input', '-i', required=True, help='Input image or video path')
    parser.add_argument('--target-type', '-t', default='checkerboard', 
                        choices=['checkerboard', 'aprilgrid', 'circlegrid'],
                        help='Type of calibration target')
    parser.add_argument('--output-yaml', '-o', default='target_config.yaml',
                        help='Output YAML configuration file path')
    parser.add_argument('--show', '-s', action='store_true',
                        help='Show detection results')
    
    # Target specific parameters
    parser.add_argument('--cols', type=int, help='Number of columns')
    parser.add_argument('--rows', type=int, help='Number of rows')
    parser.add_argument('--size', type=float, help='Size in meters (square size or circle spacing)')
    parser.add_argument('--tag-spacing', type=float, help='Tag spacing (for AprilGrid)')
    
    args = parser.parse_args()
    
    # Initialize target parameters from args
    target_params = {}
    if args.target_type == "checkerboard" or args.target_type == "circlegrid":
        if args.cols:
            target_params["cols"] = args.cols
        if args.rows:
            target_params["rows"] = args.rows
        if args.size:
            target_params["size"] = args.size
    elif args.target_type == "aprilgrid":
        if args.cols:
            target_params["tagCols"] = args.cols
        if args.rows:
            target_params["tagRows"] = args.rows
        if args.size:
            target_params["tagSize"] = args.size
        if args.tag_spacing:
            target_params["tagSpacing"] = args.tag_spacing
    
    # Create detector
    detector = KalibrDetector(args.target_type, target_params if target_params else None)
    
    # Export configuration to YAML
    detector.export_to_kalibr_yaml(args.output_yaml)
    
    # Process input (image or video)
    if os.path.isfile(args.input):
        # Check if input is an image or video
        if args.input.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
            # Process image
            image = cv2.imread(args.input)
            if image is None:
                print(f"Error: Failed to load image {args.input}")
                return
            
            # Detect targets
            detected, corners, ids = detector.detect(image)
            
            if detected:
                print(f"Target detected with {len(corners)} corners")
                
                # Draw and show results
                result = detector.draw_detections(image, corners, ids)
                
                if args.show:
                    cv2.imshow('Detection Result', result)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                
                # Save result
                output_path = os.path.splitext(args.input)[0] + '_detected.png'
                cv2.imwrite(output_path, result)
                print(f"Detection result saved to {output_path}")
            else:
                print("No target detected in the image")
        
        else:  # Process video
            cap = cv2.VideoCapture(args.input)
            if not cap.isOpened():
                print(f"Error: Failed to open video {args.input}")
                return
            
            frame_count = 0
            detection_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect targets
                detected, corners, ids = detector.detect(frame)
                
                if detected:
                    detection_count += 1
                    result = detector.draw_detections(frame, corners, ids)
                else:
                    result = frame
                
                # Show results
                if args.show:
                    cv2.imshow('Detection Result', result)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            
            cap.release()
            cv2.destroyAllWindows()
            
            print(f"Processed {frame_count} frames, detected target in {detection_count} frames")
    else:
        print(f"Error: Input file {args.input} does not exist")


if __name__ == "__main__":
    main()