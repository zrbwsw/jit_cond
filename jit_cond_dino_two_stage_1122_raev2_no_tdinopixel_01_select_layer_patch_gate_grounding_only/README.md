# Pixel JiT 只使用 grounding 的 patch-gate 实验

本实验从 `_select_layer_patch_gate` 派生。RAEv2 DDT-XL 学习的类别条件分布为 $p_\phi(g\mid y)$，Pixel JiT 建模 $p_\theta(x\mid g)$。生成时先按真实类别采样一组 grounding tokens，再用这组 tokens 完成整条像素采样轨迹。

## Pixel 分支

沿用仓库的 $v_{y,g}$ 记法，第一位表示是否直接向 Pixel 输入真实类别，第二位表示是否提供 grounding。Pixel 主干的输入为带噪图像、像素时间步和可选 grounding。

| Pixel 速度 | 训练条件 | 推理用途 |
| --- | --- | --- |
| $v_{0,1}$ | 保留 grounding，默认占 90% | CFG 正分支 |
| $v_{0,0}$ | 屏蔽 grounding，默认占 10% | CFG 参考分支 |

训练通过 `--grounding_drop_p` 对每个样本抽取一个掩码，在投影后屏蔽该样本的全部 grounding patches。默认选中零基索引 $\ell\in\{4,5,6,7\}$。每个选中层对当前的 256 个图像 patch 求均值，经各自的 $768\to768\to1$ MLP 与 sigmoid 得到门控 $a_\ell$。对保留 grounding 的第 $i$ 个 patch，AdaLN 条件为

$$
c_{\ell,i}=E_t(t)+a_\ell\,\mathrm{Proj}(g_i).
$$

屏蔽 grounding 时，全局条件为 $E_t(t)$。未选中的层、前缀和 Final Layer 的 AdaLN 也只接收 $E_t(t)$。32 个 in-context token 以跨样本共享的可学习向量初始化，门控的均值只统计图像 patch。

## E80 训练

默认使用基线的 `pred` 配方。给真实图像的 RAE latent 加噪，干净分量系数 $\tau\sim U[0.75,1)$。冻结的 DDT-XL 接收 $1-\tau$ 和真实类别，其 full 输出作为配对的 grounding。Pixel 的 dropout 在此之后执行。

在本实验目录运行以下命令。设置 `GROUNDING_DROP_P` 可覆盖默认的 0.1。在命令末尾追加 `--dry-run` 可预览启动参数。

```bash
bash sh/stage1_dinov3l_k7_raev2_stage2_jitb_0.75_1_pred_4567_patch_gate_grounding_only_e80.sh
```

## 采样

默认 Pixel CFG 强度为 $s=2.0$。在像素时间 $0.1<t<1.0$ 内使用下式，区间外使用 $v_{0,1}$。

$$
v=v_{0,0}+s\,(v_{0,1}-v_{0,0}).
$$

采样脚本默认读取本实验的 E80 checkpoint，使用 50 步 Pixel Heun 采样。在同一个模型上比较多个强度时，可设置例如 `CFGS="1.0 1.5 2.0"`。

```bash
bash sh/sample_pixel_raev2_e80_jit_cfgs.sh
```

若已有 `[B,N,D]` 的 grounding，可直接调用 `model.generate(grounding_tokens=g)`。常规评估使用 `model.generate(labels)`，标签只用于 RAEv2 采样。

## Checkpoint

`--resume` 恢复本实验的模型和 EMA，继续训练时也恢复优化器。默认从头训练。若显式用 `--init_pixel` 从带类别的兼容 JiT 权重初始化，加载器将旧 null 类别向量并入时间 MLP 的输出偏置和 context 初值，从而保留原 null 分支的起始函数。新模型中没有类别 embedding 表。
