import numpy as np
import open3d as o3d
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import Box
from pyquaternion import Quaternion

# ========= 配置 =========
DATAROOT = "data/nuscenes"   # 修改为你的路径
VERSION = "v1.0-mini"         # 或 v1.0-trainval
SAMPLE_IDX = 0                # 第几个 sample
LIDAR_NAME = "LIDAR_TOP"
# =======================

nusc = NuScenes(version=VERSION, dataroot=DATAROOT, verbose=True)

# 取 sample
sample = nusc.sample[SAMPLE_IDX]

# ======================
# 1. 读取 LiDAR 点云
# ======================
lidar_token = sample["data"][LIDAR_NAME]
lidar_sd = nusc.get("sample_data", lidar_token)

pc = np.fromfile(
    nusc.get_sample_data_path(lidar_token),
    dtype=np.float32
).reshape(-1, 5)[:, :3]  # (N,3)

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pc)
pcd.paint_uniform_color([0.5, 0.5, 0.5])

# ======================
# 2. 获取 ego / lidar 位姿
# ======================
ego_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
cs = nusc.get("calibrated_sensor", lidar_sd["calibrated_sensor_token"])

ego_translation = np.array(ego_pose["translation"])
ego_rotation = Quaternion(ego_pose["rotation"])

lidar_translation = np.array(cs["translation"])
lidar_rotation = Quaternion(cs["rotation"])

# ======================
# 3. 读取并变换 3D box
# ======================
boxes = nusc.get_boxes(lidar_token)
o3d_boxes = []

for box in boxes:
    # global → ego
    box.translate(-ego_translation)
    box.rotate(ego_rotation.inverse)

    # ego → lidar
    box.translate(-lidar_translation)
    box.rotate(lidar_rotation.inverse)

    # Open3D OrientedBoundingBox
    center = box.center
    R = box.orientation.rotation_matrix
    extent = np.array([box.wlh[1], box.wlh[0], box.wlh[2]])  # l,w,h → x,y,z

    obb = o3d.geometry.OrientedBoundingBox(center, R, extent)
    obb.color = [1, 0, 0]
    o3d_boxes.append(obb)

# ======================
# 4. 可视化
# ======================
o3d.visualization.draw_geometries(
    [pcd, *o3d_boxes],
    window_name="nuScenes LiDAR + 3D Boxes",
    width=1280,
    height=800
)
