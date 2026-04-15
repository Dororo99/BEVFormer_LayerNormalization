import copy
import warnings

import torch
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.registry import TRANSFORMER_LAYER
from mmcv.runner.base_module import ModuleList
from mmdet.models.utils.transformer import DetrTransformerDecoderLayer

from .encoder import BEVFormerLayer


@TRANSFORMER_LAYER.register_module()
class PeriBEVFormerLayer(BEVFormerLayer):
    """BEVFormer layer with Peri-LN style pre+post normalization.

    - pre-norm: applied before each self-attn / cross-attn / ffn sublayer
    - post-norm: kept via existing `norm` ops in `operation_order`
    """

    def __init__(self, *args, norm_cfg=dict(type='LN'), **kwargs):
        super(PeriBEVFormerLayer, self).__init__(
            *args, norm_cfg=norm_cfg, **kwargs)
        num_peri_norms = self.operation_order.count('self_attn') + \
            self.operation_order.count('cross_attn') + \
            self.operation_order.count('ffn')
        self.peri_norms = ModuleList(
            [build_norm_layer(norm_cfg, self.embed_dims)[1]
             for _ in range(num_peri_norms)])

    def forward(self,
                query,
                key=None,
                value=None,
                bev_pos=None,
                query_pos=None,
                key_pos=None,
                attn_masks=None,
                query_key_padding_mask=None,
                key_padding_mask=None,
                ref_2d=None,
                ref_3d=None,
                bev_h=None,
                bev_w=None,
                reference_points_cam=None,
                mask=None,
                spatial_shapes=None,
                level_start_index=None,
                prev_bev=None,
                **kwargs):
        norm_index = 0
        attn_index = 0
        ffn_index = 0
        peri_norm_index = 0
        identity = query

        if attn_masks is None:
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor):
            attn_masks = [
                copy.deepcopy(attn_masks) for _ in range(self.num_attn)
            ]
            warnings.warn(f'Use same attn_mask in all attentions in '
                          f'{self.__class__.__name__} ')
        else:
            assert len(attn_masks) == self.num_attn, \
                f'The length of attn_masks {len(attn_masks)} must be equal ' \
                f'to the number of attention in operation_order {self.num_attn}'

        for layer in self.operation_order:
            if layer == 'self_attn':
                residual = query
                query_in = self.peri_norms[peri_norm_index](query)
                peri_norm_index += 1
                query = self.attentions[attn_index](
                    query_in,
                    prev_bev,
                    prev_bev,
                    residual,
                    query_pos=bev_pos,
                    key_pos=bev_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=query_key_padding_mask,
                    reference_points=ref_2d,
                    spatial_shapes=torch.tensor(
                        [[bev_h, bev_w]], device=query.device),
                    level_start_index=torch.tensor([0], device=query.device),
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'norm':
                query = self.norms[norm_index](query)
                norm_index += 1

            elif layer == 'cross_attn':
                residual = query
                query_in = self.peri_norms[peri_norm_index](query)
                peri_norm_index += 1
                query = self.attentions[attn_index](
                    query_in,
                    key,
                    value,
                    residual,
                    query_pos=query_pos,
                    key_pos=key_pos,
                    reference_points=ref_3d,
                    reference_points_cam=reference_points_cam,
                    mask=mask,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    spatial_shapes=spatial_shapes,
                    level_start_index=level_start_index,
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'ffn':
                residual = query
                query_in = self.peri_norms[peri_norm_index](query)
                peri_norm_index += 1
                query = self.ffns[ffn_index](query_in, residual)
                ffn_index += 1

        return query


@TRANSFORMER_LAYER.register_module()
class PeriDetrTransformerDecoderLayer(DetrTransformerDecoderLayer):
    """DETR decoder layer with Peri-LN style pre+post normalization."""

    def __init__(self, *args, norm_cfg=dict(type='LN'), **kwargs):
        super(PeriDetrTransformerDecoderLayer, self).__init__(
            *args, norm_cfg=norm_cfg, **kwargs)
        num_peri_norms = self.operation_order.count('self_attn') + \
            self.operation_order.count('cross_attn') + \
            self.operation_order.count('ffn')
        self.peri_norms = ModuleList(
            [build_norm_layer(norm_cfg, self.embed_dims)[1]
             for _ in range(num_peri_norms)])

    def forward(self,
                query,
                key=None,
                value=None,
                query_pos=None,
                key_pos=None,
                attn_masks=None,
                query_key_padding_mask=None,
                key_padding_mask=None,
                **kwargs):
        norm_index = 0
        attn_index = 0
        ffn_index = 0
        peri_norm_index = 0
        identity = query

        if attn_masks is None:
            attn_masks = [None for _ in range(self.num_attn)]
        elif isinstance(attn_masks, torch.Tensor):
            attn_masks = [
                copy.deepcopy(attn_masks) for _ in range(self.num_attn)
            ]
            warnings.warn(f'Use same attn_mask in all attentions in '
                          f'{self.__class__.__name__} ')
        else:
            assert len(attn_masks) == self.num_attn, \
                f'The length of attn_masks {len(attn_masks)} must be equal ' \
                f'to the number of attention in operation_order {self.num_attn}'

        for layer in self.operation_order:
            if layer == 'self_attn':
                residual = query
                query_in = self.peri_norms[peri_norm_index](query)
                peri_norm_index += 1
                temp_key = temp_value = query_in
                query = self.attentions[attn_index](
                    query_in,
                    temp_key,
                    temp_value,
                    residual,
                    query_pos=query_pos,
                    key_pos=query_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=query_key_padding_mask,
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'norm':
                query = self.norms[norm_index](query)
                norm_index += 1

            elif layer == 'cross_attn':
                residual = query
                query_in = self.peri_norms[peri_norm_index](query)
                peri_norm_index += 1
                query = self.attentions[attn_index](
                    query_in,
                    key,
                    value,
                    residual,
                    query_pos=query_pos,
                    key_pos=key_pos,
                    attn_mask=attn_masks[attn_index],
                    key_padding_mask=key_padding_mask,
                    **kwargs)
                attn_index += 1
                identity = query

            elif layer == 'ffn':
                residual = query
                query_in = self.peri_norms[peri_norm_index](query)
                peri_norm_index += 1
                query = self.ffns[ffn_index](query_in, residual)
                ffn_index += 1

        return query
