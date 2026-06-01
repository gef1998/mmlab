import numpy as np
import open3d as o3d
import os

# =========================
# 路径配置
# =========================
root = "/data/privatedata/2022-02-18+nusc-mini/training"
idx = "1642667660182099131"   # 改成你要看的帧号

pc_path = os.path.join(root, "velodyne", f"{idx}.bin")
label_path = os.path.join(root, "label_2", f"{idx}.txt")

# =========================
# 读取点云
# =========================
points = np.fromfile(pc_path, dtype=np.float32).reshape(-1, 4)
points = points[:, :3]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)

# =========================
# 读取 3D box
# =========================
def read_kitti_boxes(label_path):
    boxes = []
    with open(label_path) as f:
        for line in f:
            data = line.strip().split()
            cls = data[0]
            if cls == "DontCare":
                continue

            h, w, l = map(float, data[8:11])
            x, y, z = map(float, data[11:14])
            yaw = float(data[14])

            boxes.append((x, y, z, l, w, h, yaw))
    return boxes

boxes = read_kitti_boxes(label_path)

# =========================
# 构造 Open3D box
# =========================
def create_box(box, color=(1, 0, 0)):
    x, y, z, l, w, h, yaw = box
    # Open3D 用中心点
    center = [x, y, z]

    R = o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, yaw])

    box3d = o3d.geometry.OrientedBoundingBox(center, R, [l, w, h])
    box3d.color = color
    return box3d

geometries = [pcd]
for box in boxes:
    geometries.append(create_box(box))

# =========================
# 显示
# =========================
o3d.visualization.draw_geometries(
    geometries,
    window_name="KITTI LiDAR + 3D Boxes",
    width=1600,
    height=900
)
