import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _load_coco(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _cat_name_to_id(coco: Dict[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in coco.get("categories", []):
        name = c.get("name")
        cid = c.get("id")
        if name is None or cid is None:
            continue
        out[str(name)] = int(cid)
    return out


def merge_coco_by_filename(
    base_json: Path,
    add_json: Path,
    out_json: Path,
    prefer: str = "base",
) -> None:
    """合并两个 COCO instances json（bbox），按 image.file_name 去重并重映射 ID。

    - base_json: 作为基准保留（prefer=base 时同名 file_name 以 base 为准）
    - add_json: 追加进来（同名 file_name 会跳过或覆盖，取决于 prefer）
    - out_json: 输出合并后的 COCO
    """
    base = _load_coco(base_json)
    add = _load_coco(add_json)

    base_cats = _cat_name_to_id(base)
    add_cats = _cat_name_to_id(add)
    if set(base_cats.keys()) != set(add_cats.keys()):
        raise ValueError(
            f"两个文件 categories 不一致: base={sorted(base_cats.keys())}, add={sorted(add_cats.keys())}"
        )

    # 统一 categories：用 base 的 categories 顺序/ID
    out: Dict[str, Any] = {}
    out["info"] = base.get("info", {})
    out["licenses"] = base.get("licenses", [])
    out["categories"] = base.get("categories", [])

    base_images: List[Dict[str, Any]] = list(base.get("images", []))
    base_anns: List[Dict[str, Any]] = list(base.get("annotations", []))
    add_images: List[Dict[str, Any]] = list(add.get("images", []))
    add_anns: List[Dict[str, Any]] = list(add.get("annotations", []))

    # base：file_name -> image
    base_by_name: Dict[str, Dict[str, Any]] = {im["file_name"]: im for im in base_images}
    add_by_id: Dict[int, Dict[str, Any]] = {int(im["id"]): im for im in add_images}

    # 计算新 id 起点
    max_img_id = max([int(im["id"]) for im in base_images], default=0)
    max_ann_id = max([int(an["id"]) for an in base_anns], default=0)

    # add image_id -> new image_id（仅对真正新增的图片）
    img_id_map: Dict[int, int] = {}

    kept_add_images = 0
    skipped_add_images = 0

    # 决定同名策略
    def should_take_add(file_name: str) -> bool:
        if file_name not in base_by_name:
            return True
        return prefer == "add"

    # 如果 prefer=add，需要先从 base 删除同名图片及其 anns
    if prefer == "add":
        replace_names = {im["file_name"] for im in add_images if im.get("file_name") in base_by_name}
        if replace_names:
            keep_base_image_ids = {int(im["id"]) for im in base_images if im.get("file_name") not in replace_names}
            base_images = [im for im in base_images if int(im["id"]) in keep_base_image_ids]
            base_anns = [an for an in base_anns if int(an["image_id"]) in keep_base_image_ids]
            base_by_name = {im["file_name"]: im for im in base_images}
            max_img_id = max([int(im["id"]) for im in base_images], default=0)
            max_ann_id = max([int(an["id"]) for an in base_anns], default=0)

    # 追加 add 的 images（按 file_name 去重）
    for im in add_images:
        file_name = im.get("file_name")
        if not file_name:
            continue
        old_id = int(im["id"])
        if not should_take_add(file_name):
            skipped_add_images += 1
            continue

        if file_name in base_by_name:
            # prefer=add 的情况下这里理论上不会发生（已删掉），但做下保护
            new_id = int(base_by_name[file_name]["id"])
        else:
            max_img_id += 1
            new_id = max_img_id
            new_im = dict(im)
            new_im["id"] = new_id
            base_images.append(new_im)
            base_by_name[file_name] = new_im
        img_id_map[old_id] = new_id
        kept_add_images += 1

    # 追加 add 的 annotations：仅保留其 image 被接纳的，并重映射 image_id / category_id / id
    name_to_base_cid = base_cats
    add_cid_to_name = {cid: name for name, cid in add_cats.items()}

    kept_add_anns = 0
    skipped_add_anns = 0
    for an in add_anns:
        old_img_id = int(an["image_id"])
        if old_img_id not in img_id_map:
            skipped_add_anns += 1
            continue
        max_ann_id += 1
        new_an = dict(an)
        new_an["id"] = max_ann_id
        new_an["image_id"] = img_id_map[old_img_id]
        # category_id 对齐到 base
        add_cid = int(new_an["category_id"])
        cname = add_cid_to_name.get(add_cid)
        if cname is None or cname not in name_to_base_cid:
            raise ValueError(f"无法对齐 category_id: add_cid={add_cid}, cname={cname}")
        new_an["category_id"] = name_to_base_cid[cname]
        base_anns.append(new_an)
        kept_add_anns += 1

    out["images"] = base_images
    out["annotations"] = base_anns

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)

    print("=== 合并完成 ===")
    print(f"base: {base_json}")
    print(f"add : {add_json}")
    print(f"out : {out_json}")
    print(
        f"新增 images: {kept_add_images}，跳过同名 images: {skipped_add_images}；"
        f"新增 anns: {kept_add_anns}，跳过 anns(图片未接纳): {skipped_add_anns}"
    )
    print(f"输出统计: images={len(out['images'])}, anns={len(out['annotations'])}, cats={len(out['categories'])}")


def main() -> None:
    # 你这次的需求：把 tmp 合并到 train_person_car 里
    base_json = Path("/home/gef/gef/data/BDD100K/100k/annotations/instances_train_person_car.json")
    add_json = Path("/home/gef/gef/data/BDD100K/100k/annotations/instances_tmp.json")
    out_json = Path("/home/gef/gef/data/BDD100K/100k/annotations/instances_train_person_car_merged_tmp.json")

    # 同名图片默认保留 base 的（即保留 train_person_car，跳过 tmp 的同名）
    merge_coco_by_filename(base_json=base_json, add_json=add_json, out_json=out_json, prefer="base")


if __name__ == "__main__":
    main()


