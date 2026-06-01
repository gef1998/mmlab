# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp

from mmengine.config import Config, ConfigDict, DictAction
from mmengine.registry import RUNNERS
from mmengine.runner import Runner

from mmdet3d.utils import replace_ceph_backend


# TODO: support fuse_conv_bn and format_only
def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet3D test (and eval) a model')
    parser.add_argument('config', help='test config file path')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument(
        '--work-dir',
        help='the directory to save the file containing evaluation metrics')
    parser.add_argument(
        '--ceph', action='store_true', help='Use ceph as data storage backend')
    parser.add_argument(
        '--show', action='store_true', help='show prediction results')
    parser.add_argument(
        '--show-dir',
        help='directory where painted images will be saved. '
        'If specified, it will be automatically saved '
        'to the work_dir/timestamp/show_dir')
    parser.add_argument(
        '--score-thr', type=float, default=0.1, help='bbox score threshold')
    parser.add_argument(
        '--task',
        type=str,
        choices=[
            'mono_det', 'multi-view_det', 'lidar_det', 'lidar_seg',
            'multi-modality_det'
        ],
        help='Determine the visualization method depending on the task.')
    parser.add_argument(
        '--wait-time', type=float, default=2, help='the interval of show (s)')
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
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument(
        '--tta', action='store_true', help='Test time augmentation')
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/test.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)
    return args


def trigger_visualization_hook(cfg, args):
    default_hooks = cfg.default_hooks
    if 'visualization' in default_hooks:
        visualization_hook = default_hooks['visualization']
        # Turn on visualization
        visualization_hook['draw'] = True
        if args.show:
            visualization_hook['show'] = True
            visualization_hook['wait_time'] = args.wait_time
        if args.show_dir:
            visualization_hook['test_out_dir'] = args.show_dir
        all_task_choices = [
            'mono_det', 'multi-view_det', 'lidar_det', 'lidar_seg',
            'multi-modality_det'
        ]
        assert args.task in all_task_choices, 'You must set '\
            f"'--task' in {all_task_choices} in the command " \
            'if you want to use visualization hook'
        visualization_hook['vis_task'] = args.task
        visualization_hook['score_thr'] = args.score_thr
    else:
        raise RuntimeError(
            'VisualizationHook must be included in default_hooks.'
            'refer to usage '
            '"visualization=dict(type=\'VisualizationHook\')"')

    return cfg


def main():
    args = parse_args()

    # load config
    cfg = Config.fromfile(args.config)

    # TODO: We will unify the ceph support approach with other OpenMMLab repos
    if args.ceph:
        cfg = replace_ceph_backend(cfg)

    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    cfg.load_from = args.checkpoint

    if args.show or args.show_dir:
        cfg = trigger_visualization_hook(cfg, args)

    if args.tta:
        # Currently, we only support tta for 3D segmentation
        # TODO: Support tta for 3D detection
        assert 'tta_model' in cfg, 'Cannot find ``tta_model`` in config.'
        assert 'tta_pipeline' in cfg, 'Cannot find ``tta_pipeline`` in config.'
        cfg.test_dataloader.dataset.pipeline = cfg.tta_pipeline
        cfg.model = ConfigDict(**cfg.tta_model, module=cfg.model)

    # build the runner from config
    if 'runner_type' not in cfg:
        # build the default runner
        runner = Runner.from_cfg(cfg)
    else:
        # build customized runner from the registry
        # if 'runner_type' is set in the cfg
        runner = RUNNERS.build(cfg)

    # start testing
    import torch
    import onnx
    from onnxsim import simplify
    import onnxruntime as ort
    import numpy as np

    # 导出vfe
    from mmengine.model import revert_sync_batchnorm

    runner._init_model_weights()
    runner.load_or_resume()

    model = runner.model
    model = revert_sync_batchnorm(model)


    # max_num_points = model.data_preprocessor.voxel_layer.max_num_points
    input_channels = model.pts_voxel_encoder.in_channels
    inputs = torch.ones(300000, input_channels).cpu()
    voxel_count_list = torch.ones(40000, dtype=torch.int32, device='cpu')
    pid_to_dvid_map = torch.ones(300000, dtype=torch.int32, device='cpu')
    voxel_coors = torch.ones((40000, 2), dtype=torch.int32, device='cpu')
    onnx_path = "vfe_dv.onnx"
    model.eval()
    # a = model.forward(inputs, coors)
    # b = model.export(inputs, coors)
    # assert torch.equal(a, b), "export输出与forward输出不一致"
    # del a
    # del b
    model = model.cpu()
    model.forward = model.export_pfe
    torch.onnx.export(
        model,
        (inputs, voxel_count_list, pid_to_dvid_map, voxel_coors),  # (N,4)
        onnx_path,
        opset_version=11,
        input_names=["points", "voxel_count_list", "pid_to_dvid_map", "voxel_coors"],
        output_names=["output"],
        dynamic_axes={
            "points": {0: "num_points"},
            "voxel_count_list": {0: "num_voxels"},
            "pid_to_dvid_map": {0: "num_points"},
            "voxel_coors": {0: "num_voxels"},
        }
    )

    onnx_model = onnx.load(onnx_path)

    model_simp, check = simplify(onnx_model)
    assert check, "wrong!"
    onnx.save(model_simp, onnx_path)

    print("vfe导出成功！")

    del onnx_model
    del model_simp
    
    onnx_path = "backbone.onnx"
    model.forward = model.export_backbone
    model.eval()
    inputs = torch.rand(1, model.pts_backbone.blocks[0][0].in_channels, model.pts_middle_encoder.ny, model.pts_middle_encoder.nx).cuda()
    model = model.cuda()

    torch.onnx.export(
        model,
        (inputs), # shape为(n_cam, 3, h, w)
        onnx_path,
        export_params=True, 
        do_constant_folding=True,
        output_names=['cls_score', 'bbox_pred', 'dir_cls_pred'],
        opset_version=11
        )
    onnx_model = onnx.load(onnx_path)

    model_simp, check = simplify(onnx_model)
    assert check, "wrong!"
    onnx.save(model_simp, onnx_path)

    print("backbone导出成功！")


if __name__ == '__main__':
    main()
