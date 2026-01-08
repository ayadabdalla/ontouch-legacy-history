# import numpy as np
# import matplotlib.pyplot as plt

# data = np.load('/home/opid30up/grpc_video_stream/received_frames/pointcloud/pointcloud_1766073829413.npy')

# x = data[:, 0]
# y = data[:, 1]
# z = data[:, 2]

# fig = plt.figure(figsize=(8, 8))
# ax = fig.add_subplot(111, projection='3d')

# ax.scatter(x, y, z, s=1)
# ax.set_xlabel("X")
# ax.set_ylabel("Y")
# ax.set_zlabel("Z")

# plt.savefig("point_cloud.png", dpi=300)
# plt.close()


from open3d import io, visualization  

def main():
    cloud = io.read_point_cloud("/home/opid30up/grpc_video_stream/output/pointcloud/pc_1766079927598.ply") # Read point cloud
    visualization.draw_geometries([cloud])    # Visualize point cloud      

if __name__ == "__main__":
    main()