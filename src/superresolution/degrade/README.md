# ESP32 Camera Degradation (versioned, offline)

基于真实 `data/esp32_camera/data01` 校准的 ESP32 摄像头退化模型。当前流程是
**离线生成带版本、带变体的 LR 数据集**，再交给原有配对训练管线使用。

> **范围说明**：真实参考图 `data/esp32_camera/`、采集服务（`servers/esp32_capture_server/`）
> 和 Android 中转 App 是作者本地任务，**不随仓库分发**。队友不需要 ESP32 硬件：
> 只要有 DIV2K/Flickr2K 的 HR，就能用冻结的 v1/v2 配方生成同样的 LR。
> 参考图仅用于作者校准和人工审查；模型审核后已冻结。

本文档面向“使用退化模型/生成数据集”的队友。完整数据获取见
[`docs/DATASETS.md`](../../../docs/DATASETS.md)，最终 PSNR 见
[`docs/RESULTS.md`](../../../docs/RESULTS.md)。

## 版本与文件

```text
src/superresolution/degrade/
├── __init__.py   # 版本注册、degrade_image、代码指纹
├── ops.py        # 底层算子（随版本冻结）
├── v1.py         # v1 配方（已冻结）
├── v2.py         # v2 配方：削弱 bloom / ghosting
├── v3.py         # v3 配方：配对 HR/LR（相机固有色调作用于 HR 目标）
├── stats.py      # 模拟图 / 参考图统计
├── cli.py        # LR 数据集生成 CLI
└── __main__.py   # python -m superresolution.degrade
```

| 版本 | 说明 | 指纹 |
|---|---|---|
| `v1` | 初始审核版本，保留完整 bloom / ghosting | `555a9e08e8de9a57cc49b50564ddc8211cc8bff72bf972318b4150190c05ee9a` |
| `v2` | 默认版本；`overexposed` bloom 从 `0.15–0.55` 降到 `0–0.08`，ghosting 强度/位移/拖影减弱 | `4bee71cbf19db7a48ddc28232d096c311833a29962684187afbc0b78ceb4f28c` |
| `v3` | **配对版本**：相机固有色调/裁切/bloom/暗角/色差作用于 HR 目标，LR 只叠加拍摄退化；支持 severity 课程 | `9cf0ce7b…`（以 manifest 为准） |

> v2 的定位是“削弱 bloom / ghosting”，不再声称“修复高光黑圈”。
> 当前测试表明：v2 下黑圈仍然存在，贡献不只来自 bloom，详见
> [当前验证](#当前验证v2-的黑圈与训练问题)。

版本冻结规则：

- `v1.py`、`v2.py` 审核后不再修改。
- 后续调参新增 `v3.py` 并在 `__init__.py` 注册。
- 共享的 `ops.py` 也参与指纹；新版本如需不同底算子，应新增独立模块。
- manifest 和训练 `run_info.json` 记录指纹，旧数据始终可追溯。

## 校准方法与参考数据

参考集是作者本地用 ESP32 摄像头采集的图片，主目录为 `data/esp32_camera/data01`，
另有少量其他场景目录作为低权重补充。参考集的典型特征是：

- 室内/弱光为主，整体欠曝、暗部噪声明显；
- 荧光灯下的绿偏、低饱和；
- 镜头软焦、轻微失焦/运动模糊；
- 高光裁切 + bloom；
- 低质量 JPEG 压缩。

校准流程是“人工审查 + 统计对比”：用 `servers/degrade_review_server` 并排对比真实图、
模拟 LR 和 HR，同时用 `stats.py` 统计亮度、绿偏、饱和度、噪声等指标，再调整 profile
参数。统计结果保存在 `summary.json`，生成参数保存在 `manifest.json`。

参考图 `data01`（160 张，绝大多数为 320×480）与 v2 两个弱光 profile 的统计均值：

| 指标 | 真实 `data01` | v2 `green_indoor` | v2 `lowlight_noise` |
|---|---:|---:|---:|
| 亮度 `y_mean` | 82.4 | 95.3 | 73.8 |
| 亮度标准差 `y_std` | 34.0 | 30.4 | 24.5 |
| 绿偏 `green_cast` | 4.76 | 6.77 | 3.69 |
| 饱和度 `saturation` | 9.63 | 14.32 | 11.82 |

两个 profile 的亮度和绿偏大致把真实参考夹在中间；`day_soft` 等 profile 权重较低，
负责提供更干净/更亮的样本。参考图与模拟 LR 分辨率不同，`noise_sigma`、
`laplacian_var` 对分辨率敏感，因此上表只列尺度相对稳定的指标。真实列由
`data01` 逐图调用 `superresolution.degrade.stats.image_stats` 后取均值得到
（参考图不在仓库，队友无法直接复算）。

**参考图不随仓库分发**（体积 + 隐私），所以队友无法重跑校准；但 v1/v2 已冻结，
生成过程是确定性的，评审可以直接核对指纹和 manifest。

### v1 → v2 的主要变化

| 问题 | v1 | v2 |
|---|---|---|
| 高光周围黑圈 | bloom 较强（`0.15–0.55`） | bloom 降到 `0–0.08` |
| 残影/拖影 | ghosting 强度/位移较大 | 强度、位移、拖影均减弱 |
| 高光 | 容易过曝成块 | 用更柔和的 highlight knee |

> 原结论（人工审查）：v1 训练时模型会尝试“反演” bloom，导致高光周围出现黑圈；
v2 削弱 bloom 后该现象消失。
>
> **该结论已被后续实验修正**：v2 的 res08 在受控亮盘、`day_soft` profile 和真实
> ESP32 高光上仍会出现暗环；bloom 只是贡献之一，不是全部原因。

### 当前验证：v2 的黑圈与训练问题

以下为当前仓库状态（2026-11）的复现实验。模型均为 EDSR 128/32、patch 192、
batch 16、L1、从 `res05` 初始化。

**1) 按 profile 的验证 PSNR（res08 vs bicubic，DIV2K valid 各 8 张）**

| profile | bicubic | res08 | 提升 |
|---|---:|---:|---:|
| `day_soft`（最轻） | 20.55 | 20.25 | **-0.30** |
| `motion_blur` | 18.38 | 20.27 | +1.88 |
| `overexposed` | 17.37 | 19.27 | +1.90 |
| `jpeg_hard` | 19.35 | 21.48 | +2.13 |
| `defocus` | 16.64 | 20.48 | +3.84 |
| `green_indoor` | 14.48 | 19.05 | +4.57 |
| `ghosting` | 15.03 | 19.67 | +4.63 |
| `lowlight_noise` | 13.48 | 18.64 | +5.15 |
| `mixed_hard` | 12.22 | 18.28 | +6.06 |

- 最轻的 `day_soft` 反而比 bicubic 差；`overexposed` 提升很小；
- 重退化 profile 提升 +1.9~+6.1 dB。
- 说明模型在干净/轻退化输入上“过度修正”，在高光裁切上失败。

**2) 受控亮盘（0.42 灰底 + 软边亮盘，半径方向亮度）**

| 输出 | 背景 | 亮盘核心 | 交界最低点 |
|---|---:|---:|---:|
| HR | 0.42 | 1.00 | 0.420 |
| bicubic | 0.42 | 1.00 | 0.401（轻微振铃） |
| `res05`（bicubic/unknown） | 0.42 | 1.00 | 0.420 |
| `res07`（v1） | **0.35** | 0.96 | **0.286（暗环）** |
| `res08`（v2） | **0.33** | 0.92 | **0.280（暗环）** |

- 干净输入上，v1/v2 模型都会把背景整体压暗，并在亮盘边缘制造暗环；
- v2 没有消除黑圈；
- `res05` 没有该现象。

**3) 亮盘先过 v2 退化再送模型**

| profile | bicubic PSNR | res08 PSNR | 现象 |
|---|---:|---:|---|
| `day_soft` | **27.21** | **21.79** | 背景 0.39→0.32，暗环，明显过修正 |
| `overexposed` | 18.97 | **10.33** | 高光裁切后严重失败 |
| `mixed_hard` | 17.44 | 16.71 | 整体提亮，比 bicubic 差 |
| `green_indoor` | 17.69 | 19.18 | 正常提升 |
| `jpeg_hard` | 21.35 | 27.57 | 正常提升 |

→ 轻退化和高光裁切是薄弱环节，不是“退化越重越差”。

**4) 真实 ESP32 采集图**

- 在小面积高光（窗口/灯）处，res07/res08 输出亮区外可见暗环；
- 亮核变灰，周围偏绿/紫；
- LR nearest / bicubic 没有同样暗环。

**5) 当前证据指向的原因（按贡献排序）**

1. **LR 与 HR 光度/色调不一致**：exposure / gamma / contrast / black_lift /
   white balance / saturation / highlight_knee 只作用于 LR，HR 仍是干净 DIV2K。
   模型被迫盲反演色调；L1 的最优解是条件中位数，天然偏暗、压高光。
2. **高光裁切**：`overexposed` 的 exposure 可达 1.48，knee 0.86–0.97，再 `clip01`；
   部分图 `clip_high` 高达 0.62。信息已丢失，模型无法恢复，边缘出现暗环。
3. **随机 blur + L1**：lens_blur / defocus / motion 是随机且不可逆的，模型只能学
   平均反卷积/锐化；负旁瓣在高对比边缘产生振铃。
4. **低质量 JPEG 振铃**：`jpeg_hard` 质量 34–55，亮边本身有暗色振铃，模型会放大。
5. **没有退化条件**：模型不知道当前输入被退化到什么程度，`day_soft` 被当成重退化
   修正，就会过冲。

> EDSR-lite 的容量不是首要问题：重退化 profile 仍有 +2~+6 dB 提升，
> 单改 `--channels` / `--n-blocks` 不会消除这个偏置。

## v3：配对退化（已实现）

v3 的目标不是改“看起来像不像 ESP32”，而是解决 v1/v2 的**训练目标不一致**：
v1/v2 把曝光/白平衡/对比度/高光裁切/bloom 只加在 LR 上，HR 目标仍是干净
DIV2K，模型被迫盲反演色调，L1 下就会压暗背景、在裁切高光周围产生暗环。

v3 的做法是**先生成与 LR 同色调的 HR 目标**，再降采样出 LR：

```text
HR clean
  → 相机固有（HR 分辨率）: 镜头软焦*、色差*、曝光/gamma/对比度/黑位、
    白平衡/饱和度、高光 knee、bloom*、暗角 → clip → HR target
  → resize 到 LR
  → 拍摄退化（仅 LR）: 失焦、运动模糊、残影、拖影、条带、
    传感器噪声、posterize、JPEG → LR
```

\* 镜头软焦 / 色差 / bloom 的参数按 `scale` 放大，保证降采样后的观感与 LR 一致。

| 作用对象 | 效果 |
|---|---|
| HR + LR | 曝光、gamma、对比度、黑位、白平衡、绿偏、饱和度、高光 knee、clip、暗角、bloom、色差、镜头软焦 |
| 仅 LR | 失焦、运动模糊、残影/拖影、条带、传感器噪声、posterize、JPEG |

这样：

- LR 仍然保留 ESP32 的暗部/绿偏/低饱和/软焦/噪声/JPEG/高光裁切观感；
- HR 目标有同样的色调、裁切、暗角、bloom，模型不再需要猜色调；
- 高光在 HR/LR 中都被同样裁切，模型不会为了“恢复”高光而在边缘压出暗环；
- 模型只需要学：去失焦/运动/残影、去噪、去 JPEG、×4 上采样。

实测一致性：同一对 HR target / LR 的平均亮度完全一致（例如 112.7 ↔ 112.7），
降采样后的 MAE 约 0.01–0.03（只来自噪声/JPEG/运动）。

### 生成 v3

```bash
# 推荐：同内容、3 个强度（0.5 / 0.75 / 1.0），用于课程学习
.venv/bin/python -m superresolution.degrade \
  --version v3 --variants 3 --variant-mode severity \
  --severity-schedule 0.5,0.75,1.0 --workers 8

# 只生成一小批检查
.venv/bin/python -m superresolution.degrade \
  --version v3 --splits div2k_valid --max-items 8 --variants 3 \
  --variant-mode severity --severity-schedule 0.5,0.75,1.0
```

输出（v3 每个 LR 都有一个配对的 HR 目标）：

```text
data/DIV2K/DIV2K_train_LR_esp32_v3/X4/v0..v2/0001x4.png
data/DIV2K/DIV2K_train_HR_esp32_v3/X4/v0..v2/0001.png      # 配对 HR 目标
data/DIV2K/DIV2K_valid_LR_esp32_v3/X4/v0..v2/0801x4.png
data/DIV2K/DIV2K_valid_HR_esp32_v3/X4/v0..v2/0801.png
data/Flickr2K/Flickr2K_LR_esp32_v3/X4/v0..v2/000001x4.png
data/Flickr2K/Flickr2K_HR_esp32_v3/X4/v0..v2/000001.png
```

- `--variant-mode independent`（默认）：每个变体是独立随机退化；
- `--variant-mode severity`：同一张图的所有变体共享 profile/随机参数，只有全局强度按
  `--severity-schedule` 变化，适合“先弱后强”的课程学习；
- `--hr-format png`（默认）：HR 目标无损保存；不建议用 jpg，避免给目标再引入压缩伪影。

### 训练 v3

```bash
# 阶段 1：只用最轻的 v0（severity 0.5），从 res05 初始化
.venv/bin/python -m superresolution.train \
  --model edsr --lr-type esp32_v3 --variant v0 \
  --init-from runs/res05/best.pth --lr 1e-4 --epochs 40 \
  --patch-size 192 --batch-size 16

# 阶段 2：加入 v1（0.75），或改用 v1
.venv/bin/python -m superresolution.train \
  --model edsr --lr-type esp32_v3 --variant v0,v1 \
  --init-from runs/resXX/best.pth --lr 5e-5 --epochs 30 \
  --patch-size 192 --batch-size 16

# 阶段 3：全部 v0,v1,v2（1.0）
.venv/bin/python -m superresolution.train \
  --model edsr --lr-type esp32_v3 \
  --init-from runs/resXX/best.pth --lr 5e-5 --epochs 30 \
  --patch-size 192 --batch-size 16
```

- `--variant` 控制使用哪些变体；默认使用全部。
- 验证使用**所选变体中的第一个**（课程阶段建议始终包含 `v0`，这样各阶段 PSNR 可比）。
- v3 的验证目标是对应的 **v3 HR 目标**，不是干净 DIV2K；PSNR 不能与 v1/v2/bicubic
  的数字直接横比。
- 训练使用普通的 `SRTrainDataset`（每对 `(HR target, LR)` 一个样本），不再需要
  `SRMixTrainDataset` 的随机变体选择。

## 退化管线（v1/v2）

```text
1. resize 到 LR（bicubic/lanczos/bilinear）
2. 色差 chromatic_aberration
3. 高斯软焦 / 失焦 / 运动模糊
4. 残影 ghosting / 拖影 smear / 条带抖动 band_jitter
5. 色调、白平衡、高光 knee、bloom、banding、暗角
6. 传感器噪声（散粒/读出/色度/行列固定模式/热像素）
7. clip → posterize（可选）→ JPEG 编解码
```

顺序很重要：先做几何/镜头退化，再做色彩/噪声，最后才做 JPEG 压缩。
每个步骤对应 `ops.py` 里的同名函数；profile 参数在 `v1.py` / `v2.py` 的 `PROFILES` 中。

## 数据管理方式

LR 目录按 **版本 + 变体** 分层，方便识别和长期并存：

```text
data/
├── DIV2K/
│   ├── DIV2K_train_LR_esp32_v1/X4/v0/0001x4.png
│   ├── DIV2K_train_LR_esp32_v2/X4/v0/0001x4.png
│   ├── DIV2K_train_LR_esp32_v2/X4/v1/0001x4.png
│   ├── DIV2K_train_LR_esp32_v3/X4/v0..v2/0001x4.png
│   ├── DIV2K_train_HR_esp32_v3/X4/v0..v2/0001.png   # 配对 HR 目标
│   ├── DIV2K_valid_LR_esp32_v1/X4/v0/0801x4.png
│   ├── DIV2K_valid_LR_esp32_v2/X4/v0/0801x4.png
│   └── DIV2K_valid_LR_esp32_v3/X4/v0..v2/0801x4.png
└── Flickr2K/
    ├── Flickr2K_LR_esp32_v1/X4/v0/000001x4.png
    ├── Flickr2K_LR_esp32_v2/X4/v0/000001x4.png
    ├── Flickr2K_LR_esp32_v2/X4/v1/000001x4.png
    ├── Flickr2K_LR_esp32_v3/X4/v0..v2/000001x4.png
    └── Flickr2K_HR_esp32_v3/X4/v0..v2/000001.png   # 配对 HR 目标
```

规则：

- `LR_esp32_vN`：退化模型版本
- `X4`：放大倍数
- `v0/`、`v1/`：同一 HR 的不同随机退化变体
- 文件名保持 `<HR stem>x4.<ext>`，与原有 HR/LR 对齐规则一致
- manifest 也按版本隔离：

```text
data/esp32_degrade_dataset/
├── v1/{manifest.json,manifest.jsonl,summary.json}
├── v2/{manifest.json,manifest.jsonl,summary.json}
└── v3/{manifest.json,manifest.jsonl,summary.json}   # 配对版本，记录 hr 路径与 hr_stats
```

当前生成结果：

| 版本 | 变体 | 文件数 | 大小 |
|---|---|---:|---:|
| v1 | 1（`v0`） | 3,550 | ~718 MB |
| v2 | 2（`v0`, `v1`） | 7,100 | ~1.5 GB |
| v3 | 3（`v0..v2`，severity 0.5/0.75/1.0） | 10,650 LR + 10,650 HR targets | ~22 GB |

> v3 的实际生成结果：`generated=10650, errors=0`，
> `hr_target` 与 LR 逐对写入 `*_HR_esp32_v3/X4/vN/`。

`manifest.json` 记录版本、指纹、seed、severity、各 split 数量；`summary.json`
记录按 profile/split 的统计；逐文件 `manifest.jsonl` 记录每张图的 profile、seed、
完整 spec。仓库只提交前两个（约 100 KB），完整 jsonl 可由相同 seed 重生成。
小体积副本在 [`docs/manifests/`](../../../docs/manifests/)，字段说明和指纹核验见
[`docs/manifests/README.md`](../../../docs/manifests/README.md)。

训练时 `--lr-type esp32_v2` 会读取 `LR_esp32_v2/X4`，并把 `v0`、`v1` 都识别为
同一 HR 的候选变体，每次取 patch 时随机选一个。验证固定使用 `v0`，保证不同
epoch 的 PSNR 可比。

`--lr-type esp32_v3` 还会读取 `*_HR_esp32_v3/X4` 里的配对 HR 目标，训练直接使用
`(HR target, LR)` 对（`SRTrainDataset`），不再需要 `SRMixTrainDataset` 的随机变体选择。

> LR 图片本身不进 Git；队友要么运行生成命令，要么从 Release/网盘获取。
> 生成耗时取决于 CPU、磁盘和 workers 数量；v2 的 7,100 张建议预留几十分钟。

## 退化覆盖

- **噪声**：散粒噪声、读出噪声、色度噪声、行列固定模式噪声、热像素
- **色彩/曝光**：绿偏、白平衡误差、低饱和、欠曝、黑位抬升、低对比、gamma
- **镜头**：高斯软焦、失焦、运动模糊、色差、暗角
- **时间域**：多帧残影、慢快门拖影、滚动快门条带
- **高光**：soft highlight clipping；v2 中 bloom 已大幅削弱
- **压缩**：真实 JPEG 编解码（4:2:0 / 4:2:2 / 4:4:4）
- **配方**：9 个 profile，训练 split 按权重随机采样

| Profile | 权重 | 主要内容 |
|---|---:|---|
| `green_indoor` | 0.20 | 荧光灯绿偏、低饱和、软焦、弱光 |
| `lowlight_noise` | 0.20 | 欠曝、暗部强噪声、色度噪声、暗角 |
| `motion_blur` | 0.12 | 运动模糊、低对比 |
| `ghosting` | 0.12 | 残影、拖影、条带、轻微滚动快门 |
| `defocus` | 0.12 | 失焦、镜头软、低对比 |
| `day_soft` | 0.10 | 白天、轻软焦、轻噪声 |
| `overexposed` | 0.07 | 高光裁切、轻 bloom、雾化 |
| `jpeg_hard` | 0.05 | 低质量 JPEG、块效应、色带 |
| `mixed_hard` | 0.02 | 多种重度退化叠加 |

## 生成 LR 数据集

```bash
# 默认 v2 + 每张 HR 两个变体
python -m superresolution.degrade --version v2 --variants 2 --scale 4

# v3：配对 HR/LR + 3 个强度（课程学习）
python -m superresolution.degrade --version v3 --variants 3 \
  --variant-mode severity --severity-schedule 0.5,0.75,1.0 --workers 8

# 只生成一小批做检查
python -m superresolution.degrade --version v2 --splits div2k_valid --max-items 10
python -m superresolution.degrade --version v3 --splits div2k_valid --max-items 10 \
  --variants 3 --variant-mode severity --severity-schedule 0.5,0.75,1.0

# 只启用部分 profile
python -m superresolution.degrade --profiles green_indoor,lowlight_noise

# 先生成 v1 单变体（历史版本）
python -m superresolution.degrade --version v1 --variants 1
```

主要参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--data-root` | `data` | 数据根目录 |
| `--scale` | `4` | 降采样倍数，对应 `X4` |
| `--version` | `v2` | 退化版本：`v1` / `v2` / `v3`（v3 配对） |
| `--variants` | `2` | 每个 HR 的 LR 变体数量，写入 `v0..vN` |
| `--severity` | `1.0` | 全局退化强度 |
| `--severity-schedule` | — | 每个变体各自的强度，如 `0.5,0.75,1.0`（长度须等于 `--variants`） |
| `--variant-mode` | `independent` | `independent` 独立随机；`severity` 同图同参数，仅强度不同 |
| `--hr-format` | `png` | v3 配对 HR 目标格式；建议保持 PNG |
| `--seed` | `42` | 采样种子；每张图/每个变体使用稳定 hash |
| `--splits` | 全部 | `div2k_train,div2k_valid,flickr2k` |
| `--profiles` | 全部 | profile 子集 |
| `--profile-mode` | `auto` | 训练 split 加权随机，DIV2K valid 轮转覆盖 |
| `--output-format` | `png` | `png` / `jpg` |
| `--max-items` | `0` | 每个 split 限制 HR 数量，调试用 |
| `--workers` | `4` | 并行进程数 |
| `--overwrite` | — | 覆盖已存在文件；默认跳过 |
| `--manifest-dir` | `data/esp32_degrade_dataset` | 会自动追加 `/<version>` |
| `--no-manifest` | — | 不写 manifest |
| `--dry-run` | — | 只打印数量和输出目录 |

其它 introspection：

```bash
python -m superresolution.degrade --list-versions   # v1 v2 v3
python -m superresolution.degrade --list-profiles --version v3
```

## 训练

```bash
# 使用 v2 多变体
python -m superresolution.train \
  --model edsr --lr-type esp32_v2 \
  --patch-size 192 --batch-size 16 --epochs 80
```

用已有 run 初始化模型权重：

```bash
python -m superresolution.train \
  --model edsr --lr-type esp32_v2 \
  --init-from runs/res05/best.pth \
  --lr 1e-4 --epochs 60 \
  --patch-size 192 --batch-size 16
```

训练行为：

- `collect_hr_items` 会把同一 HR 的 `v0`、`v1` 都收集起来
- `SRMixTrainDataset` 每次取 patch 时随机选一个变体
- 每个 epoch 仍然是每张 HR 一个样本，但不同 epoch 会看到不同变体
- 验证固定用 `v0`，PSNR 在不同 epoch 间保持可比
- `--lr-type esp32_v1` 仍可读取旧的 v1 单变体数据
- **v3 走配对分支**：`collect_paired_items` 把每个变体的 HR 目标和 LR 配对，
  训练直接用 `SRTrainDataset`；具体命令见 [训练 v3](#训练-v3)。

## 注意

- 当前 v1 数据已迁移到 `LR_esp32_v1/X4/v0`；`--lr-type esp32_v1` 可继续使用。
- 预生成 LR 后，训练数据是固定的；多 variant 提供随机性。
- v2 削弱了 bloom/ghosting，但**没有消除**高光暗环；当前测试见
  [当前验证](#当前验证v2-的黑圈与训练问题)。
- 暗环不是原图问题，也不只是 bloom：LR/HR 光度不一致、高光裁切、随机模糊 + L1
  都会贡献。
- 历史的人工审查可视化服务仍在 `servers/degrade_review_server/`；当前生成器不再
  产生新的 review session。该服务依赖本地的 `data/esp32_camera/data01` 和
  `data/esp32_degrade_review/`，fresh clone 后列表为空是正常的。
- LR 退化很重，PSNR 不能与 bicubic / unknown 的绝对值直接比较；应与
  “退化 LR 直接 bicubic 放大”的基线对比。

实测（X4，232 张验证图，整体平均）：

| LR 类型 | bicubic 基线 | EDSR | 提升 |
|---|---:|---:|---:|
| `esp32_v1` | 15.79 dB | 19.46 dB（res07） | +3.67 dB |
| `esp32_v2` | 15.90 dB | **19.56 dB**（res08） | +3.66 dB |

> 上表是整体平均，掩盖了 profile 差异：`day_soft` 上 res08 低于 bicubic，
> `overexposed` 提升很小。分 profile 结果见「当前验证」。

完整结果见 [`docs/RESULTS.md`](../../../docs/RESULTS.md)。

### v3

v3 已实现，设计、生成和训练命令见 [v3：配对退化（已实现）](#v3配对退化已实现)。
v1/v2 保持冻结；旧数据仍可用 `--lr-type esp32_v1` / `esp32_v2` 读取。
