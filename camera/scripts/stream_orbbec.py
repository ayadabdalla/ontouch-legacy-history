# ******************************************************************************
#  Copyright (c) 2023 Orbbec 3D Technology, Inc
#  
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.  
#  You may obtain a copy of the License at
#  
#      http:# www.apache.org/licenses/LICENSE-2.0
#  
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
# ******************************************************************************
import sys
import cv2
from pyorbbecsdk import Config
from pyorbbecsdk import OBError
from pyorbbecsdk import OBSensorType, OBFormat
from pyorbbecsdk import Pipeline, FrameSet
from pyorbbecsdk import VideoStreamProfile

# from pyorbbecsdk.utils import frame_to_bgr_image

ESC_KEY = 27
def get_image_from_stream(pipeline):
    frames: FrameSet = pipeline.wait_for_frames(100)
    if frames is None:
        return None
    color_frame = frames.get_color_frame()
    if color_frame is None:
        return None
    color_image = color_frame.get_data()
    color_image = color_image.reshape((1080, 1920, 3))
    color_image = cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR)
    return color_image

def main():
    import sys
    import tty
    import termios

    def wait_for_keypress():
        print("Press v: stream view, s: save an image, q: quit...")
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)  # Put terminal into raw mode
            ch = sys.stdin.read(1)  # Read one character (blocking)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        return ch



    config = Config()
    pipeline = Pipeline()
    try:
        profile_list = pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
        try:
            color_profile: VideoStreamProfile = profile_list.get_video_stream_profile(1920, 0, OBFormat.RGB, 15)
        except OBError as e:
            print(e)
            color_profile = profile_list.get_default_video_stream_profile()
            print("color profile: ", color_profile)
        config.enable_stream(color_profile)
    except Exception as e:
        print(e)
        return
    pipeline.start(config)
    print("stream started")
    while True:
        try:
            color_image = get_image_from_stream(pipeline)
            if color_image is None:
                print("No image retrieved from stream")
                continue
            key = wait_for_keypress()
            print(f"You pressed: {repr(key)}")
            # check on the key pressed, quit for q and save for s
            if key == 'q':
                break
            elif key == 's':
                cv2.imwrite("color_image.png", color_image)
                print("saved image")
            elif key == 'v':
                while True:
                    color_image = get_image_from_stream(pipeline)
                    if color_image is None:
                        print("No image retrieved from stream")
                        continue
                    cv2.imshow("orbbec stream",color_image)
                    # print("next")
                    cv2.waitKey(1)
        except KeyboardInterrupt:
            break
    pipeline.stop()


if __name__ == "__main__":
    main()