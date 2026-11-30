# JiT 指定层的 grounding 门控

此实验基于相邻的 `_select_layer`。默认在 JiT-B/16 的零基索引 `[4, 5, 6, 7]` 上给 grounding 分量加入门控。每个选中层有独立的两层全连接网络，使用当前 block 入口处的图像 patch 计算逐样本标量。

对第 $\ell$ 层的样本 $b$，令 $h_{\ell,b,i}$ 表示进入该层的第 $i$ 个图像 patch。先沿 patch 维度取平均，再计算门控和 AdaLN 条件。

$$
\bar h_{\ell,b}=\frac{1}{N}\sum_{i=1}^N h_{\ell,b,i},\qquad
s_{\ell,b}=\sigma\!\left(W_{2,\ell}\,\mathrm{SiLU}(W_{1,\ell}\bar h_{\ell,b}+b_{1,\ell})+b_{2,\ell}\right).
$$

$$
c_{\ell,b,i}=E_t(t_b)+E_y(y_b)+s_{\ell,b}\,W_g(g_{b,i}).
$$

在 ImageNet-256 的 JiT-B/16 中，$N=256$，门控的两层维度为 $768\to768\to1$。输出形状为 `[B,1,1]`，同一样本在该层的所有 patch 和通道共享一个系数。类别前缀 token 从池化中排除。前缀、未选层和 Final Layer 使用全局条件。训练和每次采样前向都从当前层输入重新计算门控。

## 训练

在本目录运行以下脚本。默认使用 pred grounding、均匀时间 `U[0.75,1)` 和 80 epochs。类别与 grounding 的 dropout 概率分别由 `LABEL_DROP_PROB` 和 `GROUNDING_DROP_P` 指定，默认均为 0.1，各自独立采样。grounding 被屏蔽的样本只接收全局条件。

```bash
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_patch_gate_e80.sh --dry-run
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_patch_gate_e80.sh
```

用 `GROUNDING_LAYERS="0 1 2 3"` 等设置覆盖选层。默认训练输出目录名包含层索引和 `patch-gate`，例如 `checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-pred-4567-patch-gate-e80/`。所有选中层复用原 JiT 的同一个 grounding 投影。投影沿用零初始化，门控线性层采用 Xavier 初始化和零偏置。

## 采样与权重加载

`sh/sample_pixel_raev2_e80_jit_cfgs.sh` 默认读取本实验的 E80 checkpoint。用 `CFGS` 指定引导强度，`CFG_BRANCHES_PIXEL` 按正分支、参考分支指定，引导默认使用 `v_1_1 v_0_0`。自定义选层时，采样请传入对应的 `CHECKPOINT` 和 `GROUNDING_LAYERS`。

`--resume` 使用本实验的 checkpoint 恢复模型、EMA 和优化器。`--init_pixel` 可以从 ungated JiT 的兼容权重初始化主干；新增的各层门控采用本实验的初始化。
