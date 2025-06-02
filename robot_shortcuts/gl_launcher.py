# glfw_launcher.py
import glfw
import sys

def create_window(width=1920, height=1080):
    if not glfw.init():
        sys.exit(1)

    window = glfw.create_window(width, height, "Dummy test", None, None)
    if not window:
        glfw.terminate()
        sys.exit(2)
    
    glfw.destroy_window(window)
    glfw.terminate()
    sys.exit(0)

if __name__ == "__main__":
    create_window()
