class CameraInterface:
    """Base class for camera interfaces"""
    
    def __init__(self):
        self.pipeline = None
    
    def initialize_stream(self):
        """Initialize the camera stream"""
        raise NotImplementedError("Subclasses must implement initialize_stream")
    
    def get_image_from_stream(self, frame_index=0):
        """Get an image from the camera stream"""
        raise NotImplementedError("Subclasses must implement get_image_from_stream")
    
    def stop_stream(self):
        """Stop the camera stream"""
        if self.pipeline:
            self.pipeline.stop()