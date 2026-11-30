# Pixel JiT with RAEv2 DINOv3-L k=7 (_no_tdinopixel_01)

`_01` 表示修正 clean 图像的像素值域。训练与真实图 grounding 评估共用 `encode_grounding()`，先把 Pixel 的 `[-1,1]` RGB 转回 `[0,1]`，再按 ImageNet 的 mean/std 归一化，送入冻结的 DINOv3-L。clean、noised、pred 都从这份 clean latent 出发。标准生成直接使用 RAEv2 DDT 采样的 latent。

此目录使用 RAEv2 DINOv3-L k=7 encoder 提供 `[1024,16,16]` 条件 latent，训练 Pixel JiT 生成 RGB。默认训练条件来自对应真实图片的 clean latent；也可选择按 `t_dino_pixel ~ U[0.75,1)` 加噪。在线评估和独立采样使用 RAEv2 Stage 2 EMA 模型生成 latent，不需要训练 DinoDiT。

三种模式的 Pixel 条件均为 `E_pixel(t_pixel) + E_y(y) + W_g(z_cond)`。加噪时间只用于构造 latent，以及 pred 模式中冻结 DDT 的一步预测。

Pixel 训练按 `--label_drop_prob` 和 `--grounding_drop_p` 为每个样本独立抽取两个 mask，默认概率各为 0.1。采样用 `--cfg_branches_pixel 正分支 参考分支` 从四个分支中选择有序的一对，默认 `v_1_1 v_0_0`。

```bash
EXP_NAME=jitb-independent-drop LABEL_DROP_PROB=0.1 GROUNDING_DROP_P=0.1 bash sh/train_pixel_raev2.sh --dry-run
```

```bash
bash sh/train_pixel_raev2.sh --dry-run
GPU_HOST=agent-gpu-l2-1 bash sh/train_pixel_raev2.sh

# 可选：训练时使用 t_dino_pixel ~ U[0.75,1) 的加噪 grounding
CONDITION_MODE=noised NOISE_BETA_DINO_PIXEL=0.25 bash sh/train_pixel_raev2.sh

# 可选：加噪后先经过冻结的 RAEv2 DDT-XL 单步 clean prediction
CONDITION_MODE=pred NOISE_BETA_DINO_PIXEL=0.25 bash sh/train_pixel_raev2.sh

# JiT-B/16 + pred + 80 epoch，t_dino_pixel ~ U[0.75,1)，默认 GPU2
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_e80.sh

# JiT-B/16 + pred + 80 epoch，固定 t_dino_pixel=0.75，默认 GPU2
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_pred_e80.sh

# JiT-B/16 + pred + 80 epoch，t_dino_pixel ~ U[0.5,1)，默认 GPU2
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.5_1_pred_e80.sh

# 固定 t_dino_pixel=0.5：所有 latent 都使用 50% clean + 50% noise
T_DINO_PIXEL=0.5 CONDITION_MODE=pred EPOCHS=80 bash sh/train_pixel_raev2.sh

# 自定义均匀分布 t_dino_pixel ~ U[0.5,0.75)
T_DINO_PIXEL_LEFT=0.5 T_DINO_PIXEL_RIGHT=0.75 \
  CONDITION_MODE=noised EPOCHS=80 bash sh/train_pixel_raev2.sh
```

`--t_dino_pixel_left` 和 `--t_dino_pixel_right` 控制训练时的均匀分布 `t_dino_pixel ~ U[left,right)`，默认分别为 `0.75` 和 `1.0`。`--t_dino_pixel` 设置固定值并覆盖区间；例如 `--t_dino_pixel 0.5` 表示 `z_cond = 0.5 * clean + 0.5 * noise`。这些时间仅用于 corruption 或 pred teacher，不进入 Pixel condition。旧 `noise_beta_dino_pixel` 仅在未指定左端点时用于确定默认值，非默认时间配置建议同时设置独立的 `EXP_NAME` 或 `OUTPUT_DIR`。

脚本名中的 `stage1_dinov3l_k7_raev2` 表示只加载 frozen RAEv2 DDT-XL 作为 latent-space DiT，不在本目录训练 Stage 1；`stage2_jitb` 表示 Pixel-space JiT-B/16。文件名中的 `0.75_1` 表示均匀分布 `U[0.75,1)`，默认输出目录对应写为 `0.75-1`；单独的 `0.75` 表示固定 `t_dino_pixel=0.75`。

使用 noised/pred checkpoint 采样或续训时，也需设置相同的 `CONDITION_MODE`；旧 clean checkpoint 在新代码下仍默认按 clean 模式恢复。`pred` 仅训练时额外调用 DDT 单步预测，clean/noised 训练不加载 DDT。

默认 GPU1 8 卡、每卡 batch 128、160 epoch、Pixel Heun-50 CFG 2.9，每 20 epoch 在线评估。完整方法、资源路径和续训说明见 [README_raev2.md](README_raev2.md) 和 [中文改动说明](中文改动说明.md)。
