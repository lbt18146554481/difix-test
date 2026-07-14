# Difix 仿真视频对比 Demo

一键产出两段视频并排对比：

1. `outputs/difix_compare/final/original_sim.mp4` — 原始 3DGS 仿真
2. `outputs/difix_compare/final/difix_sim.mp4` — Difix 修后
3. `outputs/difix_compare/final/compare_sim.mp4` — 左原右修（CAM_FRONT）

## 依赖

- NVIDIA GPU + CUDA PyTorch（仿真与 Difix 都需要）
- 可工作的 HUGSIM / phd-gen Python 环境（`hugsim_env`、自定义 `gsplat` fork 等）
- 网络：下载 [XDimLab/HUGSIM](https://huggingface.co/datasets/XDimLab/HUGSIM) 场景与车辆、以及 `nvidia/difix` 模型

## 一键运行

```bash
cd phd-gen-main
bash run_difix_sim_demo.sh
```

常用环境变量：

```bash
MAX_FRAMES=40 \
DATA_ROOT=./data_difix_demo \
bash run_difix_sim_demo.sh
```

若场景已下载好：

```bash
SKIP_DOWNLOAD=1 bash run_difix_sim_demo.sh
```

若仿真视频帧已存在，只跑 Difix：

```bash
SKIP_SIM=1 FRAMES_DIR=/path/to/xxx_frames bash run_difix_sim_demo.sh
```

## 说明

- 本 demo 使用 `--render_only`，**不启动** UniAD/VAD。
- 默认只对 `CAM_FRONT` 做 Difix（更快）；六路都会写入帧目录，未修相机保留原图。
- 第一次跑会下载 `scene-0383` 与一辆 `3DRealCar`，体积较大，请预留磁盘与时间。
