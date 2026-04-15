_base_ = ['./bevformer_tiny_fp16.py']

import os

dyt_norm_cfg = dict(type='DyT', alpha_init=0.5, per_channel_alpha=True)
wandb_entity = os.getenv('WANDB_ENTITY', 'ircv-e2e')
wandb_project = os.getenv('WANDB_PROJECT', 'bevformer-dyt')
wandb_name = os.getenv('WANDB_NAME', 'bevformer_tiny_fp16_dyt_e1')
del os

model = dict(
    pts_bbox_head=dict(
        transformer=dict(
            encoder=dict(
                transformerlayers=dict(
                    norm_cfg=dyt_norm_cfg,
                ),
            ),
            decoder=dict(
                transformerlayers=dict(
                    norm_cfg=dyt_norm_cfg,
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
