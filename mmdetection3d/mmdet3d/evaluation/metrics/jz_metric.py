# Copyright (c) OpenMMLab. All rights reserved.
from os import path as osp
from typing import Dict, List, Optional, Sequence, Union

import mmengine
import numpy as np
import torch
from mmengine import load
from mmengine.evaluator import BaseMetric
from mmengine.logging import MMLogger, print_log

from mmdet3d.registry import METRICS
from mmdet3d.structures import LiDARInstance3DBoxes


@METRICS.register_module()
class JZMetric(BaseMetric):
    """JZ evaluation metric using nuScenes protocol.

    Args:
        ann_file (str): Annotation file path.
        metric (str or List[str]): Metrics to be evaluated. Defaults to 'bbox'.
        pcd_limit_range (List[float]): The range of point cloud used to filter
            invalid predicted boxes. Defaults to [-50, -50, -3, 50, 50, 5].
        prefix (str, optional): The prefix that will be added in the metric
            names to disambiguate homonymous metrics of different evaluators.
            If prefix is not provided in the argument, self.default_prefix will
            be used instead. Defaults to None.
        format_only (bool): Format the output results without perform
            evaluation. It is useful when you want to format the result to a
            specific format and submit it to the test server.
            Defaults to False.
        collect_device (str): Device name used for collecting results from
            different ranks during distributed training. Must be 'cpu' or
            'gpu'. Defaults to 'cpu'.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
    """

    def __init__(self,
                 ann_file: str,
                 metric: Union[str, List[str]] = 'bbox',
                 pcd_limit_range: List[float] = [-50, -50, -3, 50, 50, 5],
                 prefix: Optional[str] = None,
                 format_only: bool = False,
                 collect_device: str = 'cpu',
                 backend_args: Optional[dict] = None) -> None:
        self.default_prefix = 'JZ metric'
        super(JZMetric, self).__init__(
            collect_device=collect_device, prefix=prefix)
        self.pcd_limit_range = pcd_limit_range
        self.ann_file = ann_file
        self.format_only = format_only
        self.backend_args = backend_args

        allowed_metrics = ['bbox']
        self.metrics = metric if isinstance(metric, list) else [metric]
        for metric in self.metrics:
            if metric not in allowed_metrics:
                raise KeyError(f"metric should be one of {allowed_metrics}, "
                               f'but got {metric}.')

    def process(self, data_batch: dict, data_samples: Sequence[dict]) -> None:
        """Process one batch of data samples and predictions.

        The processed results should be stored in ``self.results``, which will
        be used to compute the metrics when all batches have been processed.

        Args:
            data_batch (dict): A batch of data from the dataloader.
            data_samples (Sequence[dict]): A batch of outputs from the model.
        """
        for data_sample in data_samples:
            result = dict()
            pred_3d = data_sample['pred_instances_3d']
            for attr_name in pred_3d:
                pred_3d[attr_name] = pred_3d[attr_name].to('cpu')
            result['pred_instances_3d'] = pred_3d
            sample_idx = data_sample['sample_idx']
            result['sample_idx'] = sample_idx
            self.results.append(result)

    def compute_metrics(self, results: List[dict]) -> Dict[str, float]:
        """Compute the metrics from processed results.

        Args:
            results (List[dict]): The processed results of the whole dataset.

        Returns:
            Dict[str, float]: The computed metrics. The keys are the names of
            the metrics, and the values are corresponding results.
        """
        logger: MMLogger = MMLogger.get_current_instance()
        self.classes = self.dataset_meta['classes']

        # load annotations
        pkl_infos = load(self.ann_file, backend_args=self.backend_args)
        self.data_infos = self.convert_annos_to_jz_annos(pkl_infos)
        metric_dict = {}

        if self.format_only:
            logger.info('format_only mode is not supported for nuScenes metrics')
            return metric_dict

        gt_annos = [
            self.data_infos[result['sample_idx']]['jz_annos']
            for result in results
        ]

        for metric in self.metrics:
            ap_dict = self.jz_evaluate(
                results,
                gt_annos,
                metric=metric,
                logger=logger,
                classes=self.classes)
            for result in ap_dict:
                metric_dict[result] = ap_dict[result]

        return metric_dict

    def convert_annos_to_jz_annos(self, data_infos: dict) -> List[dict]:
        """Convert loading annotations to jz annotations.

        Args:
            data_infos (dict): Data infos including metainfo and annotations
                loaded from ann_file.

        Returns:
            List[dict]: List of jz annotations.
        """
        data_annos = data_infos['data_list']
        if not self.format_only:
            cat2label = data_infos['metainfo']['categories']
            label2cat = dict((v, k) for (k, v) in cat2label.items())
            assert 'instances' in data_annos[0]
            for i, annos in enumerate(data_annos):
                if len(annos['instances']) == 0:
                    jz_annos = {
                        'name': np.array([]),
                        'location': np.zeros([0, 3]),
                        'dimensions': np.zeros([0, 3]),
                        'rotation_y': np.array([]),
                        'score': np.array([]),
                    }
                else:
                    jz_annos = {
                        'name': [],
                        'location': [],
                        'dimensions': [],
                        'rotation_y': [],
                        'score': []
                    }
                    for instance in annos['instances']:
                        label = instance['bbox_label']
                        jz_annos['name'].append(label2cat[label])
                        jz_annos['location'].append(instance['bbox_3d'][:3])
                        jz_annos['dimensions'].append(instance['bbox_3d'][3:6])
                        jz_annos['rotation_y'].append(instance['bbox_3d'][6])
                        jz_annos['score'].append(instance.get('score', 1.0))
                    for name in jz_annos:
                        jz_annos[name] = np.array(jz_annos[name])
                data_annos[i]['jz_annos'] = jz_annos
        return data_annos

    def jz_evaluate(self,
                    results: List[dict],
                    gt_annos: List[dict],
                    metric: Optional[str] = None,
                    classes: Optional[List[str]] = None,
                    logger: Optional[MMLogger] = None) -> Dict[str, float]:
        """Evaluation in JZ protocol using nuScenes metrics.

        Args:
            results (List[dict]): Formatted results of the dataset.
            gt_annos (List[dict]): Contain gt information of each sample.
            metric (str, optional): Metrics to be evaluated. Defaults to None.
            classes (List[str], optional): A list of class name.
                Defaults to None.
            logger (MMLogger, optional): Logger used for printing related
                information during evaluation. Defaults to None.

        Returns:
            Dict[str, float]: Results of each evaluation metric in nuScenes format.
        """
        from nuscenes.eval.detection.config import config_factory
        from nuscenes.eval.detection.data_classes import DetectionMetrics
        from nuscenes.eval.detection.algo import accumulate, calc_ap, calc_tp
        from nuscenes.eval.common.utils import center_distance
        import pyquaternion

        # 使用 nuScenes 的默认配置
        eval_config = config_factory('detection_cvpr_2019')
        
        # 错误名称映射（与 NuScenesMetric 保持一致）
        ErrNameMapping = {
            'trans_err': 'mATE',
            'scale_err': 'mASE',
            'orient_err': 'mAOE',
            'vel_err': 'mAVE',
            'attr_err': 'mAAE'
        }

        metric_dict = dict()

        # 将预测结果转换为 JZ 格式
        pred_annos = self._convert_results_to_jz_annos(results, classes)

        # 将 JZ 格式转换为 nuScenes 格式
        gt_boxes = self._convert_to_nuscenes_boxes(gt_annos, classes, is_gt=True)
        pred_boxes = self._convert_to_nuscenes_boxes(pred_annos, classes, is_gt=False)

        print_log('Evaluating using nuScenes metrics', logger=logger)

        # 计算指标
        metrics = DetectionMetrics(eval_config)
        metric_data_list = {}
        classes = ['car', 'pedestrian'] # TODO test remove

        # 为每个类别和距离阈值累积指标数据
        for class_name in classes:
            for dist_th in eval_config.dist_ths:
                md = accumulate(
                    gt_boxes, pred_boxes, class_name,
                    center_distance, dist_th, verbose=False)
                metric_data_list[(class_name, dist_th)] = md

        # 计算 AP 和 TP 指标
        for class_name in classes:
            # 计算 AP
            for dist_th in eval_config.dist_ths:
                metric_data = metric_data_list[(class_name, dist_th)]
                ap = calc_ap(metric_data, eval_config.min_recall, eval_config.min_precision)
                metrics.add_label_ap(class_name, dist_th, ap)

            # 计算 TP 指标
            for metric_name in ['trans_err', 'scale_err', 'orient_err', 'vel_err', 'attr_err']:
                metric_data = metric_data_list[(class_name, eval_config.dist_th_tp)]
                if class_name in ['traffic_cone'] and metric_name in ['attr_err', 'vel_err', 'orient_err']:
                    tp = np.nan
                elif class_name in ['barrier'] and metric_name in ['attr_err', 'vel_err']:
                    tp = np.nan
                else:
                    tp = calc_tp(metric_data, eval_config.min_recall, metric_name)
                metrics.add_label_tp(class_name, metric_name, tp)

        # 转换为输出格式（类似 NuScenesMetric）
        metric_prefix = 'pred_instances_3d_NuScenes'
        
        # 每个类别的 AP
        for class_name in classes:
            for dist_th in eval_config.dist_ths:
                ap_val = metrics.get_label_ap(class_name, dist_th)
                metric_dict[f'{metric_prefix}/{class_name}_AP_dist_{dist_th}'] = float(f'{ap_val:.4f}')
            
            # 每个类别的 TP 错误
            for metric_name in ['trans_err', 'scale_err', 'orient_err', 'vel_err', 'attr_err']:
                tp_val = metrics.get_label_tp(class_name, metric_name)
                if not np.isnan(tp_val):
                    metric_dict[f'{metric_prefix}/{class_name}_{metric_name}'] = float(f'{tp_val:.4f}')

        # 总体 TP 错误
        for metric_name, err_name in ErrNameMapping.items():
            tp_val = metrics.tp_errors[metric_name]
            if not np.isnan(tp_val):
                metric_dict[f'{metric_prefix}/{err_name}'] = float(f'{tp_val:.4f}')

        # NDS 和 mAP
        metric_dict[f'{metric_prefix}/NDS'] = float(f'{metrics.nd_score:.4f}')
        metric_dict[f'{metric_prefix}/mAP'] = float(f'{metrics.mean_ap:.4f}')

        # 打印结果
        result_str = '\nResults (nuScenes metrics):\n'
        result_str += f'mAP: {metrics.mean_ap:.4f}\n'
        result_str += f'NDS: {metrics.nd_score:.4f}\n'
        for err_name in ErrNameMapping.values():
            key = f'{metric_prefix}/{err_name}'
            if key in metric_dict:
                val = metric_dict[key]
                result_str += f'{err_name}: {val:.4f}\n'
        print_log(result_str, logger=logger)

        return metric_dict

    def _convert_results_to_jz_annos(self,
                                     results: List[dict],
                                     classes: List[str]) -> List[dict]:
        """Convert model prediction results to JZ format annotations.

        Args:
            results (List[dict]): Model prediction results.
            classes (List[str]): List of class names.

        Returns:
            List[dict]: JZ format annotations.
        """
        jz_annos = []
        
        for result in results:
            pred_3d = result['pred_instances_3d']
            bboxes_3d = pred_3d['bboxes_3d']
            scores_3d = pred_3d['scores_3d'].numpy()
            labels_3d = pred_3d['labels_3d'].numpy()
            
            if len(bboxes_3d) == 0:
                jz_anno = {
                    'name': np.array([]),
                    'location': np.zeros([0, 3]),
                    'dimensions': np.zeros([0, 3]),
                    'rotation_y': np.array([]),
                    'score': np.array([]),
                }
            else:
                # 过滤有效框
                if isinstance(bboxes_3d, LiDARInstance3DBoxes):
                    limit_range = torch.tensor(self.pcd_limit_range, device=bboxes_3d.tensor.device)
                    valid_pcd_inds = ((bboxes_3d.center > limit_range[:3]) &
                                      (bboxes_3d.center < limit_range[3:]))
                    valid_inds = valid_pcd_inds.all(-1)
                    if valid_inds.any():
                        bboxes_3d = bboxes_3d[valid_inds]
                        scores_3d = scores_3d[valid_inds.cpu().numpy()]
                        labels_3d = labels_3d[valid_inds.cpu().numpy()]
                    else:
                        bboxes_3d = bboxes_3d[:0]  # 创建空框
                        scores_3d = np.array([])
                        labels_3d = np.array([])
                
                if len(bboxes_3d) == 0:
                    jz_anno = {
                        'name': np.array([]),
                        'location': np.zeros([0, 3]),
                        'dimensions': np.zeros([0, 3]),
                        'rotation_y': np.array([]),
                        'score': np.array([]),
                    }
                else:
                    # 转换为 numpy
                    bboxes_3d_np = bboxes_3d.tensor.numpy()
                    jz_anno = {
                        'name': [classes[int(label)].lower() for label in labels_3d],
                        'location': bboxes_3d_np[:, :3].tolist(),
                        'dimensions': bboxes_3d_np[:, 3:6].tolist(),
                        'rotation_y': bboxes_3d_np[:, 6].tolist(),
                        'score': scores_3d.tolist()
                    }
                    # 转换为 numpy 数组
                    jz_anno['name'] = np.array(jz_anno['name'])
                    jz_anno['location'] = np.array(jz_anno['location'])
                    jz_anno['dimensions'] = np.array(jz_anno['dimensions'])
                    jz_anno['rotation_y'] = np.array(jz_anno['rotation_y'])
                    jz_anno['score'] = np.array(jz_anno['score'])
            
            jz_annos.append(jz_anno)
        
        return jz_annos

    def _convert_to_nuscenes_boxes(self,
                                    annos: List[dict],
                                    classes: List[str],
                                    is_gt: bool = True):
        """Convert JZ format annotations to nuScenes EvalBoxes format.

        Args:
            annos (List[dict]): JZ format annotations.
            classes (List[str]): List of class names.
            is_gt (bool): Whether these are ground truth boxes. Defaults to True.

        Returns:
            EvalBoxes: nuScenes format EvalBoxes.
        """
        from nuscenes.eval.detection.data_classes import DetectionBox
        from nuscenes.eval.common.data_classes import EvalBoxes
        import pyquaternion

        eval_boxes = EvalBoxes()

        for sample_idx, anno in enumerate(annos):
            sample_token = f'sample_{sample_idx:06d}'
            
            if len(anno['name']) == 0:
                eval_boxes.add_boxes(sample_token, [])
                continue

            boxes = []
            num_boxes = len(anno['name'])
            
            for i in range(num_boxes):
                # 获取类别名称
                class_name = anno['name'][i] if isinstance(anno['name'][i], str) else classes[int(anno['name'][i])]
                
                # 位置和尺寸
                location = anno['location'][i]
                dimensions = anno['dimensions'][i]
                
                # nuScenes 使用 w, l, h 格式
                wlh = np.array([dimensions[1], dimensions[0], dimensions[2]])
                
                # 旋转角度
                rotation_y = anno['rotation_y'][i]
                quat = pyquaternion.Quaternion(axis=[0, 0, 1], radians=rotation_y)
                
                # 速度（JZ 格式可能没有速度，设为 0）
                velocity = np.array([0.0, 0.0])
                
                # 属性（JZ 格式可能没有属性，设为默认值）
                attribute_name = 'vehicle.parked'  # 默认属性
                
                # 分数（GT 为 1.0，预测为实际分数）
                score = 1.0 if is_gt else float(anno['score'][i])
                
                # 类别名称映射（转换为小写，Cyclist -> bicycle）
                detection_name = class_name.lower()
                
                # 创建 DetectionBox
                box = DetectionBox(
                    sample_token=sample_token,
                    translation=location.tolist() if isinstance(location, np.ndarray) else location,
                    size=wlh.tolist(),
                    rotation=quat.elements.tolist(),
                    velocity=velocity.tolist(),
                    detection_name=detection_name.lower(),
                    detection_score=score,
                    attribute_name=attribute_name
                )
                boxes.append(box)
            
            eval_boxes.add_boxes(sample_token, boxes)

        return eval_boxes
