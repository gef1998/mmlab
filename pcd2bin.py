import numpy as np
import open3d as o3d

# 读取PCD文件并提取XYZ和强度信息
pcd = o3d.io.read_point_cloud('.//mmdetection3d/demo/data/map.pcd')
points = np.asarray(pcd.points).astype(np.float32)  # 获取XYZ坐标
# 保存为二进制文件
with open('.//mmdetection3d/demo/data/map.bin', 'wb') as f:
    f.write(points.tobytes())
