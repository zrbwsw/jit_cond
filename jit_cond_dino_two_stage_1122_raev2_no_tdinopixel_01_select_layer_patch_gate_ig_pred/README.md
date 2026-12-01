# JiT patch gate 与单步 internal-guidance pred

此实验从 [patch-gate 基线](../jit_cond_dino_two_stage_1122_raev2_no_tdinopixel_01_select_layer_patch_gate/README.md) 派生，对照实验是 Table 12 的独立 dropout 配方。改动位于训练模式 `--condition_mode_pixel pred` 的冻结 RAEv2 teacher。E80 启动脚本使用 JiT-B/16、选层 `[4,5,6,7]`、两个独立 dropout 概率 0.1 和 Pixel CFG 2.0。

## 训练 grounding 的单步预测

令 $z_\tau=\tau z_{\rm clean}+(1-\tau)\epsilon$。冻结 DDT 一次接收整批 $(z_\tau,r,y)$，其中 $r=1-\tau$，输出同一样本的 full 和 base clean latent 预测 $f,b$。按照 `--raev2_config` 中 `guidance.ig` 的 `scale`、`t_min`、`t_max` 逐样本选择：

$$
\hat z =
\begin{cases}
b+s(f-b), & t_{\min}\leq r\leq t_{\max},\\
f, & \text{otherwise}.
\end{cases}
$$

k=7 默认配置取 $s=1.78$、闭区间 $[0.1,1]$。训练输入已经按 $\tau$ 加噪，因此直接使用互补时间。对 $\tau\sim U[0.75,1)$，约 60% 的样本启用 IG。$s=1$ 时直接使用 full，便于数值对照。官方 YAML 使用 `transport.prediction: x`，两路在 clean latent 空间的仿射组合与同一时刻的速度组合等价。预测展开为 256 个 grounding token。自由生成沿用 YAML 指定的完整 latent 采样器。

## 指定层门控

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
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_ig_pred_4567_patch_gate_inddrop_e80.sh --dry-run
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_ig_pred_4567_patch_gate_inddrop_e80.sh
```

默认输出到 `checkpoints/stage1-dinov3l-k7-raev2-stage2-jitb-0.75-1-ig-pred-4567-patch-gate-inddrop-e80/`。用 `RAEV2_CONFIG` 可指定另一份 IG 配置；改动实验配方时可用 `EXP_NAME` 指定独立输出目录。选中层共享 grounding 投影，各层的门控参数独立。

## 采样与权重加载

`sh/sample_pixel_raev2_e80_jit_cfgs.sh` 默认读取上述 IG-pred 实验的 E80 checkpoint。用 `CFGS=2.0` 对齐 Table 12 的 Pixel 引导强度，`CFG_BRANCHES_PIXEL` 按正分支、参考分支指定，默认 `v_1_1 v_0_0`。自定义选层时，采样请传入对应的 `CHECKPOINT` 和 `GROUNDING_LAYERS`。

`--resume` 使用本实验的 checkpoint 恢复模型、EMA 和优化器。`--init_pixel` 可以从 ungated JiT 的兼容权重初始化主干；新增的各层门控采用本实验的初始化。
