# JiT 指定层 patch AdaLN

此目录从相邻的 `_01` 版本派生。索引从 0 开始。JiT-B/16 默认只在第 5–8 个 block（索引 4、5、6、7）对第 i 个图像 patch 使用 `E_t(t) + E_y(y) + W_g g_i`。其他 block 的所有 patch、选中 block 内的类别前缀 token，以及 Final Layer，都只使用全局 `E_t(t) + E_y(y)`。被选层写入残差流的特征仍会传播到后续层。原有 label/grounding dropout 与 Pixel CFG 分支沿用 `_01` 实现。

## 训练

训练脚本通过 `LABEL_DROP_PROB` 和 `GROUNDING_DROP_P` 分别设置类别和 grounding 的独立丢弃概率，默认均为 0.1。同一样本的所有选中层共用一个 grounding mask。采样用 `--cfg_branches_pixel 正分支 参考分支` 选择两路速度，默认 `v_1_1 v_0_0`。

在本目录运行。命名脚本沿用 Table 7 的 JiT-B/16、pred、均匀时间 U[0.75,1)、80 epoch、Pixel CFG 2.9 和 GPU2 八卡配置。使用与原实验相同的 ImageNet、DINO/RAEv2 权重及统计文件。若共享存储路径不同，通过 `DINO_STAT_PATH` 等原有环境变量指定。

```bash
# 先查看实际命令，再启动中间四层实验
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_e80.sh --dry-run
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_e80.sh

# 等数量早层 / 晚层对照
GROUNDING_LAYERS="0 1 2 3" bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_e80.sh
GROUNDING_LAYERS="8 9 10 11" bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_e80.sh
```

全层无 Final 对照可设 `GROUNDING_LAYERS="0 1 2 3 4 5 6 7 8 9 10 11"`。全层含 Final 基线使用相邻的原 `_01`。改变模型或加噪方案时可直接使用 `sh/train_pixel_raev2.sh`。默认输出在本目录的 `checkpoints/`，名称包含模型、训练模式、epoch 和选层索引。

## 采样与续训

Python 入口通过空格分隔的整数指定层，例如 `--grounding_layers 4 5 6 7`。训练、在线评估与独立采样使用同一 JiT。使用 `sh/sample_pixel.sh` 时连同原有 checkpoint、RAEv2、数据和评估参数传入相同层号及 `--condition_mode_pixel pred`。续训在原启动命令前指定 `RESUME=/path/to/checkpoint-last.pth`，使用同一组层。索引必须唯一且位于该模型的 block 范围内。

checkpoint 保存训练层号，续训或采样时会核对。原全层 checkpoint 可通过 Python 参数 `--init_pixel` 初始化权重；正式选层实验应记录是否使用该初始化。
