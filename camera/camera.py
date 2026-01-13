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

    # def get_intrinsics():
    #     raise NotImplementedError("") #TODO::add intrinsics getter to the camera interface

class CameraIntrinsics:
    """Unified intrinsics class for all camera types"""
    def __init__(self, fx: float, fy: float, cx: float, cy: float, 
                 k1: float = 0.0, k2: float = 0.0, p1: float = 0.0, 
                 p2: float = 0.0, k3: float = 0.0):
        self.fx = fx
        self.fy = fy
        self.ppx = cx
        self.ppy = cy
        self.k1 = k1
        self.k2 = k2
        self.p1 = p1
        self.p2 = p2
        self.k3 = k3

    def __getitem__(self, key):
        return getattr(self, key)
