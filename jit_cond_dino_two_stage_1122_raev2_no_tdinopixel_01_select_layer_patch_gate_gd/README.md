# Patch-gate ground-truth clean grounding（gd）

此目录从 `_select_layer_patch_gate` 派生，用于 ground-truth clean-image upper bound。训练和评估都不使用 RAEv2 采样 latent，也不使用 latent cache 或单步 DDT prediction。

## 条件构造

训练图像和评估图像统一经过：

```text
clean RGB [-1,1]
  -> (x + 1) × 0.5，还原到 [0,1]
  -> ImageNet mean/std normalization
  -> frozen DINOv3-L k=7 encoder
  -> RAEv2 stats mean/var z-score normalization
  -> clean latent [B,1024,16,16]
  -> patch tokens [B,256,1024]
```

训练使用 `condition_mode_pixel=clean`，直接把这份 clean latent 注入 Pixel JiT，不加噪、不做 pred。类别与 grounding 仍分别独立 dropout，默认概率均为 0.1，以保留 CFG 所需的四种条件组合。

四个 pooled-patch gate 位于 JiT-B/16 的 blocks `[4,5,6,7]`，其余配置与当前最佳 patch-gate 实验一致：JiT-B/16、80 epochs、独立 label/grounding dropout、Pixel CFG 2.0、interval `[0.1,1]`、Heun-50。

## 训练与在线评估

```bash
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_clean_4567_patch_gate_gd_e80.sh --dry-run
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_clean_4567_patch_gate_gd_e80.sh
```

默认 GPU2 八卡，可用 `GPU_HOST=agent-gpu-l2-1` 覆盖。默认输出到 `checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-clean-4567-patch-gate-gd-e80/`。每 20 epoch 的在线评估也由 `configure_grounding_dataset` 使用真实 clean 图片，而不是 RAEv2 自由采样。`GROUNDING_SPLIT` 同时控制训练和在线评估的真实图片来源，默认 `val`；显式设置 `RESUME` 才会续训。

## Ground-truth upper-bound 评估

```bash
bash sh/sample_clean_4567_patch_gate_gd_e80.sh --dry-run
bash sh/sample_clean_4567_patch_gate_gd_e80.sh
```

评估默认使用验证集 `val`，按类别和类内索引一对一配对 clean 图片。可用 `GROUNDING_SPLIT=train` 切换到训练集。评估条件不会执行 RAEv2 sampler，输出目录名为 `eval_checkpoint-80_jitcfg2.0_v_1_1-v_0_0_groundtruth-clean_pixelheun50_image50000/`。

`--resume` 只恢复本 `pixel_patch_gate_gd` 阶段的 checkpoint。`--init_pixel` 可从兼容的 ungated JiT 权重初始化，但新增门控仍按本实验规则初始化。
