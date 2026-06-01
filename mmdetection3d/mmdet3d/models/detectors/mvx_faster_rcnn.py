# Copyright (c) OpenMMLab. All rights reserved.
from typing import Dict, List, Optional, Sequence

from torch import Tensor
import torch
from mmdet3d.registry import MODELS
from .mvx_two_stage import MVXTwoStageDetector


@MODELS.register_module()
class MVXFasterRCNN(MVXTwoStageDetector):
    """Multi-modality VoxelNet using Faster R-CNN."""

    def __init__(self, **kwargs):
        super(MVXFasterRCNN, self).__init__(**kwargs)

    def export_backbone_neck_head(self, x):
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        x = self.pts_bbox_head(x)
        x =  [[t.permute(0, 2, 3, 1).reshape(-1, t.shape[1]) for t in outputs] for outputs in x]
        x = [torch.cat((x[i][0], x[i][1], x[i][2]), dim = 0) for i in range(len(x))]
        return x



@MODELS.register_module()
class DynamicMVXFasterRCNN(MVXTwoStageDetector):
    """Multi-modality VoxelNet using Faster R-CNN and dynamic voxelization."""

    def __init__(self, **kwargs):
        super(DynamicMVXFasterRCNN, self).__init__(**kwargs)

    def extract_pts_feat(
            self,
            voxel_dict: Dict[str, Tensor],
            points: Optional[List[Tensor]] = None,
            img_feats: Optional[Sequence[Tensor]] = None,
            batch_input_metas: Optional[List[dict]] = None
    ) -> Sequence[Tensor]:
        """Extract features of points.

        Args:
            voxel_dict(Dict[str, Tensor]): Dict of voxelization infos.
            points (List[tensor], optional):  Point cloud of multiple inputs.
            img_feats (list[Tensor], tuple[tensor], optional): Features from
                image backbone.
            batch_input_metas (list[dict], optional): The meta information
                of multiple samples. Defaults to True.

        Returns:
            Sequence[tensor]: points features of multiple inputs
            from backbone or neck.
        """
        if not self.with_pts_bbox:
            return None
        voxel_features, feature_coors = self.pts_voxel_encoder(
            voxel_dict['voxels'], voxel_dict['coors'], points, img_feats,
            batch_input_metas)
        batch_size = voxel_dict['coors'][-1, 0] + 1
        x = self.pts_middle_encoder(voxel_features, feature_coors, batch_size)
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x


    def export_pfe(self, features: Tensor, voxel_count_list, pid_to_dvid_map, voxel_coors):
        import torch.nn as nn
        class GetFeatPerPoint(nn.Module):
            def forward(self, point_feats, voxel_count_list, pid_to_dvid_map):
                return GetFeatPerPointFunction.apply(point_feats, voxel_count_list, pid_to_dvid_map)

        class GetFeatPerPointFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, point_feats, voxel_count_list, pid_to_dvid_map):
                # 这里只用于 torch 推理 / 导出前
                return torch.zeros_like(point_feats).cpu()# 或 dummy 实现

            @staticmethod
            def symbolic(g, point_feats, voxel_count_list, pid_to_dvid_map):
                return g.op(
                    "DV::GetFeatPerPoint",
                    point_feats,
                    voxel_count_list, 
                    pid_to_dvid_map
                )

        class GetSparseVoxelFeat(nn.Module):
            def __init__(self, out_channels, nx, ny):
                super().__init__()
                self.out_channels = out_channels
                self.nx = nx
                self.ny = ny

            def forward(self, point_feats, voxel_count_list, pid_to_dvid_map, voxel_coors):
                return GetSparseVoxelFeatFunction.apply(
                    point_feats,
                    voxel_count_list,
                    pid_to_dvid_map, 
                    voxel_coors,
                    self.out_channels,
                    self.nx,
                    self.ny
                )

        class GetSparseVoxelFeatFunction(torch.autograd.Function):
            @staticmethod
            def forward(ctx, point_feats, voxel_count_list, pid_to_dvid_map, voxel_coors, out_channels, nx, ny):
                # dummy tensor, 仅用于 torch / onnx
                device = point_feats.device
                dtype = point_feats.dtype
                return torch.zeros(
                    1, out_channels, nx, ny,
                    device=device,
                    dtype=dtype
                )
            @staticmethod
            def symbolic(g, point_feats, voxel_count_list, pid_to_dvid_map, voxel_coors, out_channels, nx, ny):
                return g.op(
                    "DV::GetSparseVoxelFeat",
                    point_feats,
                    voxel_count_list,
                    pid_to_dvid_map, 
                    voxel_coors,
                    out_channels_i=out_channels,
                    nx_i=nx,
                    ny_i=ny,
                )
                
        get_feat_per_point = GetFeatPerPoint()
        get_sparse_voxel_feat = GetSparseVoxelFeat(self.pts_middle_encoder.in_channels, self.pts_middle_encoder.nx, self.pts_middle_encoder.ny)


        # features = self.pts_voxel_encoder.vfe_layers[0][0](features)
        # features = self.pts_voxel_encoder.vfe_layers[0][1](features)
        # point_feats = self.pts_voxel_encoder.vfe_layers[0][2](features)


        from torch.nn.utils.fusion import fuse_linear_bn_eval        
        fused_linear1 = fuse_linear_bn_eval(self.pts_voxel_encoder.vfe_layers[0][0], self.pts_voxel_encoder.vfe_layers[0][1])
        features = fused_linear1(features)
        point_feats = self.pts_voxel_encoder.vfe_layers[0][2](features)

        feat_per_point = get_feat_per_point(point_feats, voxel_count_list, pid_to_dvid_map) 
        # need to concat voxel feats if it is not the last vfe
        features = torch.cat([point_feats, feat_per_point], dim=1)


        fused_linear2 = fuse_linear_bn_eval(self.pts_voxel_encoder.vfe_layers[1][0], self.pts_voxel_encoder.vfe_layers[1][1])
        features = fused_linear2(features)
        point_feats = self.pts_voxel_encoder.vfe_layers[1][2](features)
        x = get_sparse_voxel_feat(point_feats, voxel_count_list, pid_to_dvid_map, voxel_coors)
        return x

    def export_backbone(self, x):
        x = self.pts_backbone(x)
        if self.with_pts_neck:
            x = self.pts_neck(x)
            
        x = self.pts_bbox_head(x)
        x =  [[t.permute(0, 2, 3, 1).reshape(-1, t.shape[1]) for t in outputs] for outputs in x]
        x = [torch.cat((x[i][0], x[i][1], x[i][2]), dim = 0) for i in range(len(x))]
        return x
