import json
from pathlib import Path
from typing import Dict, Any, List, Set


def filter_keep_images_with_person(
    in_json: Path,
    out_json: Path,
    person_category_name: str = "person",
) -> None:
    """过滤 COCO 标注：删除 person 的 gt=0 的图片（以及这些图片对应的所有 annotations）。

    说明：
    - 先在 categories 里找到 name==person_category_name 的 category_id
    - 统计每个 image_id 上 person 标注数量
    - 仅保留 person_count>0 的 images
    - annotations 也仅保留这些 images 对应的条目
    """
    with open(in_json, "r", encoding="utf-8") as f:
        coco: Dict[str, Any] = json.load(f)

    images: List[Dict[str, Any]] = coco.get("images", [])
    annotations: List[Dict[str, Any]] = coco.get("annotations", [])
    categories: List[Dict[str, Any]] = coco.get("categories", [])

    person_cat_ids = {c["id"] for c in categories if c.get("name") == person_category_name}
    if not person_cat_ids:
        raise ValueError(
            f"在 categories 中找不到 name=='{person_category_name}' 的类别；"
            f"请检查 categories 或传入正确的 person_category_name。"
        )

    person_count_by_image: Dict[int, int] = {}
    for ann in annotations:
        if ann.get("category_id") in person_cat_ids:
            img_id = int(ann["image_id"])
            person_count_by_image[img_id] = person_count_by_image.get(img_id, 0) + 1

    keep_image_ids: Set[int] = set()
    for img in images:
        img_id = int(img["id"])
        if person_count_by_image.get(img_id, 0) > 0:
            keep_image_ids.add(img_id)

    new_images = [img for img in images if int(img["id"]) in keep_image_ids]
    new_annotations = [ann for ann in annotations if int(ann["image_id"]) in keep_image_ids]

    # 可选：把 id 重新连续化；通常 mmdet 不要求连续，这里保持原样，避免破坏可追溯性
    new_coco = dict(coco)
    new_coco["images"] = new_images
    new_coco["annotations"] = new_annotations

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(new_coco, f, ensure_ascii=False)

    removed_images = len(images) - len(new_images)
    removed_anns = len(annotations) - len(new_annotations)
    print(
        f"[完成] 输入 images={len(images)}, anns={len(annotations)}; "
        f"输出 images={len(new_images)}, anns={len(new_annotations)}; "
        f"删除 images={removed_images}, 删除 anns={removed_anns} -> {out_json}"
    )


def main() -> None:
    in_json = Path("/home/gef/gef/data/BDD100K/100k/annotations/instances_train.json")
    out_json = Path(
        "/home/gef/gef/data/BDD100K/100k/annotations/instances_train_person_car.json"
    )
    filter_keep_images_with_person(in_json=in_json, out_json=out_json, person_category_name="person")


if __name__ == "__main__":
    main()


