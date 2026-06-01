from nuscenes.nuscenes import NuScenes
from pathlib import Path
from pyquaternion import Quaternion
import numpy as np
import os
import cv2

CAMERAS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_FRONT_LEFT']

def get_matrix(rotation, translation):
    """
    将旋转矩阵和平移向量组合成4x4的变换矩阵
    :param rotation: 旋转矩阵
    :param translation: 平移向量
    :return: 4x4的变换矩阵
    """
    output = np.eye(4)
    output[:3, :3] = Quaternion(rotation).rotation_matrix
    output[:3, 3] = translation
    return output

# 构建NuScenes类
version = 'v1.0-mini'  # 或者使用 'v1.0-trainval'
dataroot = Path('/data/publicdata/nuscenes_mini/')
nuscenes = NuScenes(version=version, dataroot=dataroot, verbose=False)
for sample_i in nuscenes.sample:
    lidar_token = sample_i['data']['LIDAR_TOP']  # 样本i在时间t时的LIDAR token
    lidar_data = nuscenes.get('sample_data', lidar_token)  # 根据LIDAR token 获取LIDAR数据
    lidar_file = Path(lidar_data['filename']) # LIDAR数据获取存放点云数据的文件名
    lidar_points = np.fromfile(dataroot / lidar_file, dtype=np.float32).reshape(-1, 5)  # 读取点云数据 (x, y, z, intensity, ring)
    hom_lidar_points = np.ones((lidar_points.shape[0], 4))  # 创建一个全1的矩阵
    hom_lidar_points[:, :3] = lidar_points[:, :3]  # 将点云数据的x, y, z坐标赋值给全1矩阵的前3列

    lidar_calib = nuscenes.get('calibrated_sensor', lidar_data['calibrated_sensor_token'])  # 获取样本i在时间t时的标定信息（相对于ego而言）
    lidar_rotation = lidar_calib['rotation']  # 获取旋转矩阵
    lidar_translation = lidar_calib['translation']  # 获取平移向量
    lidar2ego0 = get_matrix(lidar_rotation, lidar_translation)  # 将旋转矩阵和平移向量组合成4x4的变换矩阵

    ego_pose0 = nuscenes.get('ego_pose', lidar_data['ego_pose_token'])  # 获取样本i在时间t时的ego位姿
    ego_rotation0 = ego_pose0['rotation']  # 获取ego的旋转矩阵
    ego_translation0 = ego_pose0['translation']  # 获取ego的平移向量
    ego0_2global = get_matrix(ego_rotation0, ego_translation0)  # 将旋转矩阵和平移向量组合成4x4的变换矩阵

    # 将点云数据从LIDAR坐标系转换到全局坐标系
    lidar2global = ego0_2global @ lidar2ego0  # 先将LIDAR坐标系转换到ego坐标系，再将ego坐标系转换到全局坐标系
    global_points = hom_lidar_points @ lidar2global.T  # 将点云数据从LIDAR坐标系转换到全局坐标系

    for cam in CAMERAS:
        cam_token = sample_i['data'][cam]
        cam_data = nuscenes.get('sample_data', cam_token)
        cam_file = Path(cam_data['filename'])
        image = cv2.imread(dataroot / cam_file)  # 读取图像数据

        cam_ego_pose1 = nuscenes.get('ego_pose', cam_data['ego_pose_token'])  # 获取样本i在时间t时的ego位姿
        cam_ego_rotation1 = cam_ego_pose1['rotation']  # 获取ego的旋转矩阵
        cam_ego_translation1 = cam_ego_pose1['translation']
        ego1_2global = get_matrix(cam_ego_rotation1, cam_ego_translation1)  # 将旋转矩阵和平移向量组合成4x4的变换矩阵
        global2ego1 = np.linalg.inv(ego1_2global)  # 计算全局坐标系到ego坐标系的变换矩阵

        cam_calib = nuscenes.get('calibrated_sensor', cam_data['calibrated_sensor_token']) # 获取样本i在时间t时的标定信息（相对于ego而言）
        cam_rotation = cam_calib['rotation'] # 获取旋转矩阵
        cam_translation = cam_calib['translation'] # 获取平移向量  
        cam2ego1 = get_matrix(cam_rotation, cam_translation)  # 将旋转矩阵和平移向量组合成4x4的变换矩阵
        ego1_2cam = np.linalg.inv(cam2ego1)

        global2cam =  ego1_2cam @ global2ego1  # 先将全局坐标系转换到ego坐标系，再将ego坐标系转换到相机坐标系

        cam_intrinsic = np.eye(4)
        cam_intrinsic[:3, :3] = cam_calib['camera_intrinsic']

        global2img = cam_intrinsic @ global2cam  # 将全局坐标系转换到图像坐标系

        img_points = global_points @ global2img.T  # 将点云数据从全局坐标系转换到图像坐标系
        img_points /=  img_points[:, [2]]
        for x, y in img_points[img_points[:, 2] > 0, :2].astype(np.int32):
            cv2.circle(image, (x, y), 3, (0, 255, 0), -1, 16)
        cv2.imwrite(os.path.join('output', f'{cam}_{sample_i["token"]}.png'), image)