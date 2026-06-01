"""Auto-label images in a folder with an MMYOLO model and save results in COCO format."""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from mmcv import imread
from mmengine.config import Config, DictAction
from mmdet.apis import init_detector, inference_detector
from mmdet.structures import DetDataSample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='MMYOLO auto-label images and save predictions in COCO format')
    parser.add_argument('config', help='config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('img_dir', help='directory containing images to be labeled')
    parser.add_argument(
        '--coco-out',
        type=str,
        required=True,
        help='path to save COCO-format prediction json')
    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.25,
        help='score threshold for predicted boxes')
    parser.add_argument(
        '--device',
        type=str,
        default='cuda:0',
        help='device for inference, e.g. "cuda:0" or "cpu"')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    return parser.parse_args()


def _detdatasample_to_list_by_class(
    result: DetDataSample,
    num_classes: int,
) -> List[np.ndarray]:
    """将 DetDataSample 转成按类别分组的 [n,5] 数组列表."""
    pred = result.pred_instances
    if pred is None or len(pred) == 0:
        return [np.zeros((0, 5), dtype=np.float32) for _ in range(num_classes)]

    bboxes = pred.bboxes.cpu().numpy()  # (N, 4)
    scores = pred.scores.cpu().numpy()  # (N,)
    labels = pred.labels.cpu().numpy()  # (N,)

    outs: List[np.ndarray] = []
    for cls_idx in range(num_classes):
        mask = labels == cls_idx
        if not np.any(mask):
            outs.append(np.zeros((0, 5), dtype=np.float32))
            continue
        cls_bboxes = bboxes[mask]
        cls_scores = scores[mask][:, None]
        outs.append(np.concatenate([cls_bboxes, cls_scores], axis=1))
    return outs


def build_coco_from_detections(
    img_files: List[Path],
    det_results: List[Any],
    classes: List[str],
    score_thr: float,
) -> Dict[str, Any]:
    images: List[Dict[str, Any]] = []
    annotations: List[Dict[str, Any]] = []
    categories: List[Dict[str, Any]] = []

    # category ids: 1..num_classes in order of classes
    for cid, name in enumerate(classes, start=1):
        categories.append({'id': cid, 'name': name})

    ann_id = 1

    for img_id, (img_path, result) in enumerate(zip(img_files, det_results), start=1):
        img = imread(str(img_path))
        height, width = img.shape[:2]

        images.append({
            'id': img_id,
            'file_name': img_path.name,
            'width': width,
            'height': height
        })

        # mmdet new style: DetDataSample 或旧 style: list of ndarray
        if isinstance(result, DetDataSample):
            num_classes = len(classes)
            det_list = _detdatasample_to_list_by_class(result, num_classes)
        else:
            # 兼容旧接口: list[ndarray] 或 (list[ndarray], segm)
            if isinstance(result, tuple):
                det_list = result[0]
            else:
                det_list = result

        for cls_idx, bboxes in enumerate(det_list):
            cat_id = cls_idx + 1  # align with categories list
            if bboxes is None:
                continue
            for bbox in bboxes:
                x1, y1, x2, y2, score = bbox.tolist()
                if score < score_thr:
                    continue
                w = max(0.0, x2 - x1)
                h = max(0.0, y2 - y1)
                if w <= 0 or h <= 0:
                    continue
                annotations.append({
                    'id': ann_id,
                    'image_id': img_id,
                    'category_id': cat_id,
                    'bbox': [x1, y1, w, h],
                    'area': w * h,
                    'iscrowd': 0,
                    'score': float(score),
                    'segmentation': []
                })
                ann_id += 1

    coco_dict: Dict[str, Any] = {
        'info': {
            'description': 'Auto-labeled results by MMYOLO',
            'version': '1.0'
        },
        'licenses': [],
        'images': images,
        'annotations': annotations,
        'categories': categories
    }
    return coco_dict


def main() -> None:
    args = parse_args()

    cfg = Config.fromfile(args.config)
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    img_dir = Path(args.img_dir)
    assert img_dir.is_dir(), f'img_dir is not a directory: {img_dir}'

    img_files = sorted([
        p for p in img_dir.iterdir()
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'}
    ])
    assert img_files, f'No images found in {img_dir}'

    print(f'加载模型: config={args.config}, checkpoint={args.checkpoint}')
    model = init_detector(cfg, args.checkpoint, device=args.device)

    # 获取类别名称
    classes = list(model.dataset_meta.get('classes', []))  # type: ignore[arg-type]
    if not classes:
        num_classes = getattr(model.bbox_head, 'num_classes', None)
        if num_classes is None:
            raise RuntimeError(
                '无法从模型中获取类别信息，请检查配置中的 metainfo 或 dataset_meta')
        classes = [f'class_{i}' for i in range(num_classes)]

    print(f'检测类别: {classes}')
    print(f'开始对 {len(img_files)} 张图像进行自动标注...')

    det_results: List[Any] = []
    for idx, img_path in enumerate(img_files, start=1):
        if idx % 50 == 0 or idx == len(img_files):
            print(f'  推理进度: {idx}/{len(img_files)} ({img_path.name})')
        result = inference_detector(model, str(img_path))
        det_results.append(result)

    coco_dict = build_coco_from_detections(
        img_files=img_files,
        det_results=det_results,
        classes=classes,
        score_thr=args.score_thr,
    )

    out_path = Path(args.coco_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(coco_dict, f, ensure_ascii=False)

    print(
        f'自动标注完成，COCO 格式结果已保存到: {out_path} '
        f'(images={len(coco_dict["images"])}, anns={len(coco_dict["annotations"])}, '
        f'categories={len(coco_dict["categories"])})'
    )


if __name__ == '__main__':
    main()

