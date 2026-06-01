import json
from pathlib import Path
from typing import Dict, List, Any


def convert_split(
    img_dir: Path,
    ann_dir: Path,
    out_json: Path,
    category_whitelist=None,
) -> None:
    """将某一个划分（train/val/test）的 BDD100K 标注转换为 COCO 格式。

    假设：
      - 图像目录：img_dir 下是若干 .jpg（或 .png）
      - 标注目录：ann_dir 下是与图像同名的 .json（例如 0001.jpg 对应 0001.json）
      - 标注 json 结构类似：
            {
                "name": "...",
                "frames": [
                    {
                        "timestamp": ...,
                        "objects": [
                            {
                                "category": "...",
                                "box2d": {"x1": ..., "y1": ..., "x2": ..., "y2": ...},
                                ...
                            },
                            ...
                        ]
                    }
                ],
                ...
            }
    """
    if category_whitelist is not None:
        category_whitelist = set(category_whitelist)

    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    categories: Dict[str, int] = {}

    img_id = 1
    ann_id = 1

    img_files = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    if not img_files:
        print(f"[警告] 图像目录为空: {img_dir}")

    for img_path in img_files:
        # 对应标注 json 路径：同名不同后缀
        ann_path = ann_dir / (img_path.stem + ".json")
        if not ann_path.is_file():
            # 没有标注就跳过或根据需要保留为空图像，这里选择跳过
            print(f"[提示] 未找到标注: {ann_path}, 跳过该图像。")
            continue

        with open(ann_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        frames = data.get("frames", [])
        if not frames:
            print(f"[提示] 标注中 frames 为空: {ann_path}")
            continue

        # BDD100K 每张图一般只有一个 frame
        frame = frames[0]
        objects = frame.get("objects", [])

        # 这里直接使用 BDD 默认分辨率，如果你确定所有图都为 1280x720
        # 如需精确，可以改成用 PIL/OpenCV 读取尺寸
        width, height = 1280, 720

        image_info = {
            "id": img_id,
            "file_name": img_path.name,
            "width": width,
            "height": height,
        }
        images.append(image_info)

        for obj in objects:
            category = obj.get("category")
            if category_whitelist and category not in category_whitelist:
                continue

            box2d = obj.get("box2d")
            if not box2d:
                continue

            x1 = float(box2d["x1"])
            y1 = float(box2d["y1"])
            x2 = float(box2d["x2"])
            y2 = float(box2d["y2"])
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)

            if w <= 0 or h <= 0:
                continue

            # 注册类别 id
            if category not in categories:
                categories[category] = len(categories) + 1

            cat_id = categories[category]

            ann = {
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": [x1, y1, w, h],
                "area": w * h,
                "iscrowd": 0,
                "segmentation": [],
            }
            annotations.append(ann)
            ann_id += 1

        img_id += 1

    # 生成 categories 列表
    categories_list = [
        {"id": cid, "name": name} for name, cid in sorted(categories.items(), key=lambda x: x[1])
    ]

    coco_dict = {
        "info": {
            "description": "BDD100K converted to COCO format",
            "version": "1.0",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories_list,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f, ensure_ascii=False)

    print(
        f"[完成] {img_dir.name}: images={len(images)}, "
        f"annotations={len(annotations)}, categories={len(categories_list)} -> {out_json}"
    )


def main():
    """
    使用示例：

        # 假设目录结构为：
        #   /home/gef/gef/data/BDD100K/100k/
        #       train/  (图像)
        #       val/
        #       test/
        #       train_json/  (逐图 json 标注，可与 train 同级)
        #       val_json/
        #       test_json/
        #
        # 或者你把 json 就放在 train/val/test 下面，与图片放一起。

        python bdd2coco.py

    你可以在下面根据自己的实际路径稍作修改：
    """
    # ===== 根据自己数据的实际结构修改这里 =====
    root = Path("/home/gef/gef/data/BDD100K/100k")

    # 如果 json 与图片在同一目录（如 /100k/train 里既有 .jpg 也有 .json），
    # 则 img_dir 和 ann_dir 可以相同。
    split_cfg = {
        "train": {
            "img_dir": root / "train",
            "ann_dir": root / "train",
            "out_json": root / "annotations" / "instances_train.json",
        },
        "val": {
            "img_dir": root / "val",
            "ann_dir": root / "val",
            "out_json": root / "annotations" / "instances_val.json",
        },
        "test": {
            "img_dir": root / "test",
            "ann_dir": root / "test",
            "out_json": root / "annotations" / "instances_test.json",
        },
    }

    # 只训练 car 和 person 时，可以打开白名单
    category_whitelist = {"car", "person"}

    for split, cfg in split_cfg.items():
        img_dir = cfg["img_dir"]
        ann_dir = cfg["ann_dir"]
        out_json = cfg["out_json"]

        if not img_dir.exists():
            print(f"[跳过] 找不到图像目录: {img_dir}")
            continue
        if not ann_dir.exists():
            print(f"[跳过] 找不到标注目录: {ann_dir}")
            continue

        print(f"==> 处理划分: {split}")
        convert_split(
            img_dir=img_dir,
            ann_dir=ann_dir,
            out_json=out_json,
            category_whitelist=category_whitelist,
        )


if __name__ == "__main__":
    main()


