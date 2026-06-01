import json
import random

# 加载原始JSON文件
with open('/data/privatedata/emma_indoor_seg/instances_merge_person.json', 'r') as f:
    data = json.load(f)

# 提取关键字段
images = data['images']
annotations = data['annotations']
categories = data['categories']

# 随机打乱图像列表（固定随机种子保证可复现）
random.seed(42)
random.shuffle(images)

# 计算划分点
split_ratio = 0.95
split_idx = int(len(images) * split_ratio)
train_images = images[:split_idx]
val_images = images[split_idx:]

# 构建图像ID到新ID的映射（避免ID冲突）
train_id_map = {img['id']: idx + 1 for idx, img in enumerate(train_images)}
val_id_map = {img['id']: idx + 1 for idx, img in enumerate(val_images)}

# 更新训练集/验证集的图像ID
for img in train_images:
    img['id'] = train_id_map[img['id']]
for img in val_images:
    img['id'] = val_id_map[img['id']]

# 分配标注到对应集合
train_anns = [ann for ann in annotations if ann['image_id'] in train_id_map]
val_anns = [ann for ann in annotations if ann['image_id'] in val_id_map]

# 更新标注中的image_id
for ann in train_anns:
    ann['image_id'] = train_id_map[ann['image_id']]
for ann in val_anns:
    ann['image_id'] = val_id_map[ann['image_id']]

# 构建训练集数据结构
train_data = {
    "info": data.get("info", {}),
    "licenses": data.get("licenses", []),
    "images": train_images,
    "annotations": train_anns,
    "categories": categories
}

# 构建验证集数据结构
val_data = {
    "info": data.get("info", {}),
    "licenses": data.get("licenses", []),
    "images": val_images,
    "annotations": val_anns,
    "categories": categories
}

# 保存文件
with open('/data/privatedata/emma_indoor_seg/instances_merge_person_train.json', 'w') as f:
    json.dump(train_data, f, indent=4)
with open('/data/privatedata/emma_indoor_seg/instances_merge_person_val.json', 'w') as f:
    json.dump(val_data, f, indent=4)
