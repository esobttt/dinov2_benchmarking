# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

import logging
import torch
from . import vision_transformer as vits


logger = logging.getLogger("dinov2")


def build_model(args, only_teacher=False, img_size=224):
    args.arch = args.arch.removesuffix("_memeff")
    if "vit" in args.arch:
        vit_kwargs = dict(
            img_size=img_size,
            patch_size=args.patch_size,
            init_values=args.layerscale,
            ffn_layer=args.ffn_layer,
            block_chunks=args.block_chunks,
            qkv_bias=args.qkv_bias,
            proj_bias=args.proj_bias,
            ffn_bias=args.ffn_bias,
            num_register_tokens=args.num_register_tokens,
            interpolate_offset=args.interpolate_offset,
            interpolate_antialias=args.interpolate_antialias,
            in_chans=args.in_chans,
            channel_adaptive=args.channel_adaptive,
        )
        teacher = vits.__dict__[args.arch](**vit_kwargs)
        if only_teacher:
            return teacher, teacher.embed_dim
        student = vits.__dict__[args.arch](
            **vit_kwargs,
            drop_path_rate=args.drop_path_rate,
            drop_path_uniform=args.drop_path_uniform,
        )
        embed_dim = student.embed_dim
    return student, teacher, embed_dim



# def load_mae_weights(model, checkpoint_path):
#     if not checkpoint_path:
#         return

#     checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
#     # 1. 딕셔너리 내부 키 확인 (보통 'model' 혹은 'state_dict' 아래에 있음)
#     if "model" in checkpoint:
#         state_dict = checkpoint["model"]
#     elif "state_dict" in checkpoint:
#         state_dict = checkpoint["state_dict"]
#     else:
#         state_dict = checkpoint

#     # 2. MAE 특유의 키 이름 변경 (필요한 경우)
#     # MAE는 보통 'patch_embed.proj.weight' 형식을 사용하며 DINOv2와 호환됩니다.
#     # 만약 'encoder.' 접두사가 붙어 있다면 이를 제거합니다.
#     new_state_dict = {}
#     for k, v in state_dict.items():
#         if k.startswith("encoder."):
#             new_state_dict[k.replace("encoder.", "")] = v
#         else:
#             new_state_dict[k] = v

#     # 3. 가중치 로드 (Head 제외하고 Backbone만)
#     # strict=False를 설정해야 MAE의 decoder나 DINO의 head가 없어도 에러가 나지 않습니다.
#     msg = model.load_state_dict(new_state_dict, strict=False)
#     logger.info(f"Weights loaded with message: {msg}")

# def build_model_mae(args, only_teacher=False, img_size=224, mae_checkpoint_path=None):
#     args.arch = args.arch.removesuffix("_memeff")
#     if "vit" in args.arch:
#         vit_kwargs = dict(
#             img_size=img_size,
#             patch_size=args.patch_size,
#             # ... 기존 vit_kwargs 유지 ...
#         )
        
#         # Teacher 생성 및 초기화
#         teacher = vits.__dict__[args.arch](**vit_kwargs)
#         if mae_checkpoint_path:
#             load_mae_weights(teacher, mae_checkpoint_path)
            
#         if only_teacher:
#             return teacher, teacher.embed_dim
            
#         # Student 생성 및 초기화
#         student = vits.__dict__[args.arch](
#             **vit_kwargs,
#             drop_path_rate=args.drop_path_rate,
#             drop_path_uniform=args.drop_path_uniform,
#         )
#         if mae_checkpoint_path:
#             # Student도 반드시 동일한 가중치로 시작해야 합니다.
#             load_mae_weights(student, mae_checkpoint_path)
            
#         embed_dim = student.embed_dim
        
#     return student, teacher, embed_dim


def build_model_from_cfg(cfg, only_teacher=False):
    return build_model(cfg.student, only_teacher=only_teacher, img_size=cfg.crops.global_crops_size)
