# Flame Steak 实验结果统一核查

日期：2026-12-13  
范围：只读核查现有 metrics、manifest、配置、日志和 checkpoint；没有训练、重渲染或修改实验产物。

## 1. 结论摘要

- 当前综合最值得保留的配置是 **V2-fixed-A**。它的 DSSIM1、DSSIM2 和 LPIPS 都是七组中最好，且比 V1-fixed 少约 10.3 万 Gaussian。
- V2-fixed-A 相比 V1-fixed 在四项指标上全部改善，因此 RKD 有值得继续研究的证据。但当前只有单 seed，而且实际训练使用的是 Jaccard@8 很低的 `legacy_window` KNN，尚不能把全部收益严格归因给 RKD。
- α=5 优于 α=10。V2-fixed-B 多出约 9.1 万 Gaussian，但四项指标全部弱于 V2-fixed-A。
- 现有实验不能证明“关闭 Weight Decay 单独改善了重建质量”。V1-fixed 同时改变了 Weight Decay、α、训练代码版本和 Gaussian 数量，并且 PSNR/DSSIM 反而变差。
- 旧 V3/V4 UA-NDF 分支处于退化状态，且没有优于 V2-fixed-A。修复版 UA-NDF 尚未完整训练，暂不建议直接进入下一轮完整实验。

## 2. 评测协议核查

### 已证实

- 七份最终评测均包含 `5100` 张图像。
- 测试集均为 17 台留出相机：`cam00, cam02, cam03, cam04, cam05, cam06, cam07, cam08, cam09, cam11, cam12, cam14, cam15, cam16, cam17, cam18, cam19`。
- 每台相机均为 `0–299` 帧。
- 训练相机均为 `cam01, cam10, cam13, cam20`。
- 所有 manifest 的 `(index, image_name, ground_truth)` 规范化序列完全一致，语义 SHA256 为：

```text
bee9db34e9e7d1eb258919847a57010185d2bbb59e3be91105fa3c2c8f9fde92
```

- V1、V2、V3、V4、V2-fixed-A、V2-fixed-B 的原始 manifest SHA256 完全相同：

```text
0df047ea75eb7daf7c3a771d1dcf2f90e8579f1109739a4bec8dd3a0b6669614
```

- V1-fixed 的 manifest 因为新增 render 路径和格式化方式而文件哈希不同，但上述语义序列与其余六组完全相同。
- GT 路径指向同一份 `flame_steak_full` 数据；审计记录确认 GT 为 RGB、`1352x1014`。
- 指标定义一致：
  - PSNR：官方 tensor PSNR。
  - DSSIM1：`(1 - SSIM(data_range=1.0)) / 2`。
  - DSSIM2：`(1 - SSIM(data_range=2.0)) / 2`。
  - LPIPS：AlexNet LPIPS 0.1，RGB/NCHW，输入保持 `0–1`，内部执行标准归一化，全程 `torch.no_grad()`。
- 历史 V1–V4 的重评记录和 V2-fixed-A/B 的协议审计使用了同一 evaluator、LPIPS 实现、AlexNet 权重和 Python 环境。
- V1-fixed 本轮使用修复后的 evaluator；相对历史 evaluator，核心渲染与指标代码未变化，只增加了可选的评测分片参数。
- evaluator 正确从 checkpoint tuple 中恢复 NDF coefficient，并将该 coefficient 传入 renderer。
- 每次测试渲染前恢复 checkpoint 的基准 opacity，渲染完成后再次恢复，因此没有跨帧累计 opacity decay。

### 仍需注意

- V1-fixed 使用双 shard 并行评测。合并脚本已校验 5100 个全局索引完整覆盖 `0–5099`，无重复、无遗漏。
- V1 的历史训练参数文件和最终 checkpoint 已不存在；V1 的 τ 统计来自当时针对 checkpoint 保存的 `rmtndf_v1_motion_diagnostics.json`。其他可用 checkpoint 的结果均由本轮 CPU 只读重算。
- 所有最终评测协议可横向比较；训练协议并非每一项都完全受控，见第 6 节。

## 3. 统一结果表

Weight Decay 指 coefficient optimizer 的 `coefficient_weight_decay`。  
τ 为 4096 个有效 Gaussian 抽样上的 checkpoint 输出；不同实验的抽样实现基本一致，但 V1 无 checkpoint 可重新抽样。

| 实验 | PSNR ↑ | DSSIM1 ↓ | DSSIM2 ↓ | LPIPS ↓ | Gaussian | τ mean ± std | Output head norm | WD | α | RKD | UA-NDF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| V1 | **24.6589** | 0.069407 | 0.042059 | 0.129245 | 3,283,446 | 0.503906 ± 0.000000 | N/A* | 1e-4 | 10 | 否 | 否 |
| V1-fixed | 24.2882 | 0.071687 | 0.044427 | 0.107581 | 4,140,554 | 0.567464 ± 0.049085 | 0.362380 | 0 | 5 | 否 | 否 |
| V2-fixed-A | 24.6063 | **0.068832** | **0.041989** | **0.103800** | 4,037,605 | 0.596666 ± 0.051167 | 0.368193 | 0 | 5 | 是 | 否 |
| V2-fixed-B | 24.5011 | 0.069487 | 0.042542 | 0.106966 | 4,128,165 | 0.721548 ± 0.081609 | 0.737932 | 0 | 10 | 是 | 否 |
| V2 historical | 24.5777 | 0.070125 | 0.042618 | 0.130335 | 3,428,418 | 0.504730 ± 0.00000355 | 0.001014 | 1e-4 | 10 | 是 | 否 |
| V3 historical | 24.4647 | 0.070346 | 0.042871 | 0.128724 | 3,146,882 | 0.502517 ± 0.001186 | motion 0.010667 / base 0.000595 | 1e-4 | 10 | 否 | 是 |
| V4 historical | 24.6124 | 0.070147 | 0.042676 | 0.129433 | 3,484,965 | 0.502347 ± 0.001888 | motion 0.010846 / base 0.000361 | 1e-4 | 10 | 是 | 是 |

\* V1 最终 checkpoint 已不在磁盘上，无法重新计算 head norm 和 τ std；τ mean/std=0 来自历史 checkpoint 诊断。

### 指标差值与相对变化

| 对比 | ΔPSNR | ΔDSSIM1 | ΔDSSIM2 | ΔLPIPS | ΔGaussian |
|---|---:|---:|---:|---:|---:|
| V1-fixed − V1 | -0.3707 | +0.002280 | +0.002368 | -0.021663 | +857,108 |
| V2-fixed-A − V1-fixed | +0.3181 | -0.002855 | -0.002438 | -0.003781 | -102,949 |
| V2-fixed-B − V2-fixed-A | -0.1052 | +0.000656 | +0.000553 | +0.003166 | +90,560 |
| V4 historical − V2-fixed-A | +0.0061 | +0.001315 | +0.000687 | +0.025632 | -552,640 |

## 4. 三个重点问题

### 4.1 V1-fixed 相比 V1：Weight Decay 是否改善运动敏感性和重建质量？

**τ 运动敏感性：已证实发生变化；Weight Decay 的单独因果作用：目前无法判断。**

- V1 的 τ 在所有抽样上恒为 `0.50390625`，std 为 0。
- V1-fixed 的 τ mean/std 为 `0.567464 / 0.049085`，p10–p90 为 `0.5234–0.6250`。
- V1-fixed 的三个输入敏感度均非零：
  - Δt：`0.005276`
  - speed：`0.002724`
  - local divergence：`0.037971`
- 因此“输出不再完全塌缩为常数”是已证实事实。
- V1-fixed 同时把 α 从 10 改为 5，关闭 Weight Decay，并重新训练。两组 Gaussian 数还相差 `857,108`。
- 最终指标并非全面改善：
  - PSNR 下降 `0.3707 dB`
  - DSSIM1 恶化 `0.00228`
  - DSSIM2 恶化 `0.00237`
  - LPIPS 改善 `0.02166`
- 由此不能声称 Weight Decay 单独提高了重建质量。

### 4.2 V2-fixed-A 相比 V1-fixed：RKD 是否带来收益？

**已证实 V2-fixed-A 四项指标均优于 V1-fixed；RKD 是主要贡献因素之一，但尚未严格证明为唯一原因。**

- PSNR 提高 `0.3181 dB`。
- DSSIM1、DSSIM2、LPIPS 分别改善 `0.002855`、`0.002438`、`0.003781`。
- V2-fixed-A 的 Gaussian 数反而少 `102,949`，因此改善不是来自增加 primitive 数量。
- V1 与 V2-fixed-A 的逐图 LPIPS 对比中，V2-fixed-A 在 `5100/5100` 张图上都更好；ΔLPIPS 的 P10/P50/P90 分别为 `-0.03112 / -0.02597 / -0.02063`。该对比同时包含 RKD 之外的差异，因此只能作为支持证据。
- V1-fixed 到 V2-fixed-A 的官方逐图记录没有保留；从 V1-fixed 已保存 PNG 做的 PSNR 辅助配对检查显示约 `77.6%` 图像改善，均值约 `+0.291 dB`，方向与官方聚合差值 `+0.318 dB` 一致。PNG 量化导致该辅助值不能代替官方指标。
- 当前只训练了一个 seed，没有置信区间或配对显著性检验。
- 更关键的是，V2-fixed-A 配置没有设置 `rkd_knn_mode`，实际使用默认的 `legacy_window`。既有审计显示该 KNN 的 Jaccard@8 约为 `0.125`，因此当前 RKD 仍是在极差的运动邻域上训练。

### 4.3 α=5 与 α=10 的取舍

**有证据支持 α=5 更好；尚无多 seed 显著性证明。**

- α=5 的 V2-fixed-A 在 PSNR、DSSIM1、DSSIM2、LPIPS 上全面优于 α=10 的 V2-fixed-B。
- α=10 的平滑门明显衰减：
  - α=5：gate mean `0.01202`，p50 `0.00871`
  - α=10：gate mean `0.000567`，p50 `0.0000759`
- α=10 的 τ std 反而由 `0.05117` 增加到 `0.08161`，τ mean 也由 `0.5967` 增加到 `0.7215`。
- α=10 产生更多 Gaussian，`4,128,165` 对 `4,037,605`，但四项指标均未获益。
- 没有逐图指标来分析 A/B 的胜负是否集中于高运动帧；现有数据集上也未保留 A/B 全量渲染结果，因此目前无法把差异定位到具体运动和相机。

## 5. LPIPS、Gaussian 数量和 primitive 分布

| 实验 | Gaussian | opacity mean | opacity p50 | opacity p90 | spatial scale geometric mean | spatial scale p50 | temporal scale p50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1-fixed | 4,140,554 | 0.20320 | 0.09330 | 0.61529 | 0.004605 | 0.001492 | 0.03132 |
| V2-fixed-A | 4,037,605 | 0.19975 | 0.09037 | 0.60688 | 0.004334 | 0.001423 | 0.03247 |
| V2-fixed-B | 4,128,165 | 0.20716 | 0.09888 | 0.61611 | 0.004506 | 0.001485 | 0.03254 |

结论：

- V2-fixed-A 比 V1-fixed 更少、平均 opacity 更低、平均空间尺度也更小，但四项指标全部更好。LPIPS 改善不能简单归因于更多、更大或更高 opacity 的 Gaussian。
- V2-fixed-B 比 V2-fixed-A 更多、更大、更高 opacity，但 LPIPS 反而更差。
- V1 的 checkpoint 已被删除，无法对 V1 做对应的尺度/opacity 配对分析；因此 V1 到 V1-fixed 的 LPIPS 大幅改善仍可能与 Gaussian 数增加、尺度变化、α 平滑强度或训练版本差异有关。
- 当前比较是全局分布，未按最终不透明度或屏幕贡献加权，不能据此建立 LPIPS 改善的严格因果链。

## 6. 协议一致性与可信度

### 已证实

- 评测图像数、相机、帧范围、GT 路径和顺序一致。
- 最终比较均使用修复后的 NDF coefficient 恢复方式。
- 每帧独立恢复基准 opacity。
- PSNR、两种 DSSIM 和 LPIPS 的定义一致。
- V2-fixed-A 在所有四项指标上优于 V1-fixed，且 Gaussian 数更少。
- V2-fixed-A 在所有四项指标上优于 V2-fixed-B。
- 旧 V2 historical 的 τ 头塌缩，V3/V4 的 base head 也严重弱于 motion head。
- V4 checkpoint 存在 `727` 个非有限 Gaussian。

### 有证据支持但尚未严格证明

- RKD 是 V2-fixed-A 相对于 V1-fixed 改善的主要来源。
- α=5 比 α=10 更适合当前 MT-NDF/RKD 设置。
- V2-fixed-A 的 LPIPS 改善不是由 primitive 数量、平均尺度或平均 opacity 增大导致。

### 目前无法判断

- 单独关闭 Weight Decay 对 V1 指标和 τ 稳定性的因果贡献。
- V1-fixed 的大幅 LPIPS 改善有多少来自更多 Gaussian、更多训练阶段 densification、α=5 或 Weight Decay=0。
- 当前 RKD 增益中有多少来自运动表达本身，多少来自不同的随机初始化/网络输入维度。
- 修复版 UA-NDF 是否能超过 V2-fixed-A，因为修复版没有完成 30k 训练。

## 7. 逐相机与逐图分析

现有关键逐图数据覆盖 V1 和 V2-fixed-A，两者的 per-image PSNR/LPIPS 均值与各自 metrics.json 完全一致。

### V1 → V2-fixed-A

- 5100 张中 PSNR 改善比例：`37.98%`。
- ΔPSNR 均值 / P10 / P50 / P90：`-0.05256 / -0.27151 / -0.05908 / +0.19763 dB`。
- LPIPS 改善比例：`100%`。
- ΔLPIPS 均值 / P10 / P50 / P90：`-0.02544 / -0.03112 / -0.02597 / -0.02063`。

| 相机 | ΔPSNR | PSNR 改善图像比例 | ΔLPIPS | LPIPS 改善图像比例 |
|---|---:|---:|---:|---:|
| cam00 | -0.0733 | 28.00% | -0.02934 | 100% |
| cam02 | +0.0244 | 67.00% | -0.02256 | 100% |
| cam03 | -0.2000 | 0.00% | -0.02556 | 100% |
| cam04 | +0.0263 | 53.67% | -0.02305 | 100% |
| cam05 | +0.1445 | 74.67% | -0.02857 | 100% |
| cam06 | -0.2667 | 0.00% | -0.02318 | 100% |
| cam07 | -0.0566 | 34.67% | -0.03326 | 100% |
| cam08 | +0.0521 | 67.00% | -0.03058 | 100% |
| cam09 | -0.0456 | 34.33% | -0.00893 | 100% |
| cam11 | +0.1063 | 80.33% | -0.02528 | 100% |
| cam12 | +0.0718 | 82.33% | -0.02713 | 100% |
| cam14 | +0.2048 | 68.67% | -0.02675 | 100% |
| cam15 | -0.0793 | 30.00% | -0.02922 | 100% |
| cam16 | -0.1600 | 0.00% | -0.02850 | 100% |
| cam17 | -0.1373 | 0.00% | -0.02392 | 100% |
| cam18 | -0.0578 | 24.00% | -0.02064 | 100% |
| cam19 | -0.4473 | 1.00% | -0.02609 | 100% |

该对比不是纯 RKD 消融，因为 V1 与 V2-fixed-A 还差 Weight Decay、α 和 Gaussian 数。它只能说明最终感知改善广覆盖所有测试视角，PSNR 改善则具有明显相机依赖。

## 8. UA-NDF 历史结论

- V3 的 base head 权重范数为 `0.0005946`，仅约为 motion head `0.0106667` 的 `5.57%`。
- V4 的 base head 权重范数为 `0.0003614`，仅约为 motion head `0.0108464` 的 `3.33%`。
- confidence=1 时，旧 UA-NDF 结构对 base head 的重建梯度严格为 0。
- V3/V4 τ std 仅约 `0.00119/0.00189`，明显弱于 V2-fixed-A 的 `0.05117`。
- V4 仅比 V2-fixed-A 高约 `0.0061 dB` PSNR，但 DSSIM1、DSSIM2、LPIPS 均更差，且少约55万 Gaussian；因此 V4 不属于优于 V2-fixed-A 的完整配置。
- 已实现的 residual motion head 修复在单元测试中恢复了 base 分支梯度，但尚无完整训练结果。

## 9. 推荐

### 当前最值得保留的配置

**V2-fixed-A**：

```text
MT-NDF + RKD
coefficient weight_decay = 0
alpha = 5
30000 iterations
same 4/17 camera split and same evaluator
```

### RKD 是否值得继续

值得继续研究，但必须先把训练 KNN 从当前 `legacy_window` 切换到已验证的高精度局部 KNN。V2-fixed-A 在 Gaussian 更少的情况下取得四项指标改善，支持 RKD 方向；但当前差劲的邻域质量使增益来源尚不干净。

### UA-NDF 修复版是否进入下一轮完整训练

暂不建议。历史 V3/V4 的 UA 分支退化且效果不优于 V2-fixed-A；修复版虽通过单元测试，但仍缺少完整训练证据。只有在 RKD/KNN 对照稳定后，才值得做短程 UA-NDF 筛选。

### 下一步最值得做的一个受控实验

保持 V2-fixed-A 的 seed、数据、相机划分、α=5、Weight Decay=0 和其余训练参数完全不变，只将：

```text
legacy_window
```

替换为已验证的：

```text
robust_cells, resolution=64, radius=1
```

完整训练 30000 steps 并统一全量评测。该实验能直接回答“当前 RKD 收益是否受错误 KNN 限制”，并避免同时改动 UA-NDF 或 τ 设计。
