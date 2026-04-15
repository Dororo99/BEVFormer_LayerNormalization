_base_ = ['./bevformer_tiny_fp16.py']

import os

wandb_entity = os.getenv('WANDB_ENTITY', 'ircv-e2e')
wandb_project = os.getenv('WANDB_PROJECT', 'bevformer-dyt')
wandb_name = os.getenv('WANDB_NAME', 'bevformer_tiny_fp16_periln_e1')
del os

model = dict(
    pts_bbox_head=dict(
        transformer=dict(
            encoder=dict(
                transformerlayers=dict(
                    type='PeriBEVFormerLayer',
                    norm_cfg=dict(type='LN'),
                ),
            ),
            decoder=dict(
                transformerlayers=dict(
                    type='PeriDetrTransformerDecoderLayer',
                    norm_cfg=dict(type='LN'),
                ),
            ),
        ),
    ),
)

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),
        dict(
            type='WandbLoggerHook',
            init_kwargs=dict(
                entity=wandb_entity,
                project=wandb_project,
                name=wandb_name,
            ),
        ),
    ],
)
