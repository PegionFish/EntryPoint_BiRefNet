# ONNX Matting 图像抠图模块

基于 [BiRefNet](https://github.com/ZhengPeng7/BiRefNet)（MIT，Tier A，见
`reports/license-matrix.md`）ONNX 权重的图像 alpha 抠图模块。ONNX Runtime
多 EP 直跑：cuda / rocm / openvino / cpu 同一份 ONNX 权重、同一 adapter，
按 `EP_BACKEND` 分派执行 provider（恒以 CPU 兜底收尾）。

## 功能

- **matte** — 图像 alpha 抠图，输出透明 PNG（保留原分辨率）
  - 预处理：resize 1024×1024 → /255 → ImageNet mean/std → NCHW float32（对齐官方推理脚本）
  - 输出：logits → sigmoid → alpha mask 上采样回原尺寸 → 与原图合成 RGBA PNG
  - 支持 multipart 文件上传或服务器端路径输入；支持管线产物协议（`params.output_path`）

## 快速开始

```bash
# 安装依赖（cpu 基础栈）
pip install -r requirements.txt

# 启动服务（默认端口 8901）
python adapter.py

# 冒烟
curl http://127.0.0.1:8901/health
curl -X POST http://127.0.0.1:8901/predict/matte -F "file=@photo.jpg"
```

## 计算后端

| backend | ORT 发行版 | provider options | 备注 |
|---|---|---|---|
| `cuda` | `onnxruntime-gpu` | `device_id = {EP_DEVICE_INDEX}` | 需主机 CUDA 12.x + cuDNN 9 |
| `rocm` | `onnxruntime-rocm` | `device_id = {EP_DEVICE_INDEX}` | **实验性**：仅 linux wheel，未真机验证（E1 先行） |
| `openvino` | `onnxruntime-openvino` | `device_type = {OPENVINO_DEVICE}` | Intel CPU/GPU/NPU；E2/E3 载体 |
| `cpu` | `onnxruntime` | — | 回退兜底，始终可用 |

- **ORT 发行版互斥**：`onnxruntime / -gpu / -rocm / -openvino` 提供同一个
  `onnxruntime` 包命名空间，**不可共存于同一 venv**。平台经
  `[runtime].requirements_by_backend`（M2）+ 分后端 venv `<module>--<backend>`（M3）
  按当前后端安装对应文件；手动部署时请为每个后端建独立 venv。
- **provider options 键名依据**：CUDA/ROCm 为 `device_id`；OpenVINO 为
  `device_type`（onnxruntime.ai Execution Provider 文档）。`OPENVINO_DEVICE`
  值域：`CPU | GPU | GPU.<n> | NPU | NPU.<n> | AUTO:<...> | HETERO:<...> | MULTI:<...>`，
  由平台注入 `{device_name}`（如 `GPU.0` / `NPU.0`）；缺省回退 `CPU`。
- openvino 后端会话同时关闭 ORT 图优化（OV EP 官方建议，图优化交给 OpenVINO）。

## 模型与权重约定

| 变体 id | target_dir | 约定权重文件名 | 显存估算 |
|---|---|---|---|
| `birefnet-general` | `birefnet-birefnet-general` | `birefnet-general.onnx` | ~1000 MB |
| `birefnet-portrait` | `birefnet-birefnet-portrait` | `birefnet-portrait.onnx` | ~972 MB |
| `birefnet-v2-dis5k` | `birefnet-v2-dis5k` | `model.onnx`（官方直链落盘名） | **10816 MB（2026-12-13 实测）** |

查找顺序：`EP_MODELS_ROOT/<target_dir>/` → `EP_MODEL_DIR/`；目录内无约定名但
恰有一个 `*.onnx` 时按手动放置宽容接受。

### 权重获取

module.toml 以 `source=huggingface`（`ZhengPeng7/BiRefNet` /
`ZhengPeng7/BiRefNet-portrait`）声明上游出处——2026-08-22 核实上游仓库现只发布
torch/safetensors 权重、无官方 ONNX 可直链，故运行时消费的 ONNX 按上述命名约定放置：

1. **开发期（推荐）**：从本机 FaceFusion 包 `cp` 对应 ONNX（`birefnet_general.onnx`
   → `birefnet-general.onnx`、`birefnet_portrait.onnx` → `birefnet-portrait.onnx`，
   HETERO_DIST_PLAN §3.3 开发期权重使用纪律允许）；
2. **自转换**：clone 上游 repo，加载 safetensors 后按其 `inference.py` 导出 ONNX
   （输入 `1×3×1024×1024`，输出 logits 单通道）；
3. **通用变体的第三方转换件**：rembg 官方 Release 资产
   `https://github.com/danielgatis/rembg/releases/download/v0.0.0/BiRefNet-general-epoch_244.onnx`
   （重命名为 `birefnet-general.onnx` 放入 target_dir）。

权重缺失时 `/predict/matte` 返回 `503 MODEL_NOT_LOADED` 并附期望路径，绝不静默联网下载。

## API

### GET /health

健康检查（模型就绪前返回 503）。

### GET /info

模块元信息，含 `ep_backend` / `requested_providers` / `providers`
（session 实际激活 EP——E2/E3 设备验证观测点）。

### POST /predict/matte

**参数**（multipart form 或 JSON body）：

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` | file | 二选一 | 上传图片文件 |
| `input_path` | string | 二选一 | 服务器端文件路径 |
| `params.model` | string | 否 | 变体覆盖（birefnet-general / birefnet-portrait） |

**响应**（契约同 rembg adapter）：`{status:"completed", output_type:"file",
result:<输出路径>, output_path:<输出路径>, metadata:{model,...}, elapsed_seconds}`。

## 新模型档说明：BiRefNet-V2（`birefnet-v2-dis5k`）

| 项 | 内容 |
|---|---|
| 档位 id | `birefnet-v2-dis5k`（**不设** `default`；默认档仍是 `birefnet-general`，现有两档 id/target_dir/行为未改动） |
| 获取方式 | `source = "url"` 直链 `https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K/resolve/main/onnx/model.onnx` → `models/birefnet-v2-dis5k/model.onnx`（约 1194 MB） |
| 上游 | [ZhengPeng7/BiRefNet-V2-DIS5K](https://huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K)（2026-12-04 发布，arXiv:2611.11272）；权重 MIT，backbone 为 DINOv3-L，另附 `LICENSE-DINOv3.md` |
| 与旧档差异 | 架构换代：Swin-L→DINOv3-L（仅末段微调）、BN/ReLU→LN/GELU、双分支解码器；可训练参数 215M→84.9M。上游论文口径：DIS5K maxF .896→.936、HCE 916→736；1024² bf16 单卡 15.3→18.4 FPS、峰值显存 3.5→3.2 GB |
| 依赖 | 无新增：同一 ONNX Runtime 多 EP 路径；输入 `input_image` 1×3×1024×1024 float32、输出 `output_image` 1×1×1024×1024 logits，预处理（1024² + ImageNet mean/std）与 v1 档一致，adapter 推理逻辑无需改动 |

### 核实结果（2026-12-13，HF API + 上游 README/模型卡）

- 上游**没有**通用档 `ZhengPeng7/BiRefNet-V2`：仅发布 V2-DIS5K / V2-COD / V2-HRSOD /
  V2_lite-DIS5K 四个论文基准档。
- 官方 `onnx/` 目录**存在**（与 v1 不同）：`model.onnx`(fp32, 1.25GB)、`model_fp16.onnx`(626MB)、
  `model_int8|quantized|uint8.onnx`(354MB)。
- ONNX 与 torch 精度对齐由上游给出：fp32 平均绝对差 2.9e-8、mask IoU 1.0000/1.0000
  （fp16 3.5e-5 / 0.9996，q8 3.6e-4 / 0.9966）。

### 已知限制与未核实项

- **不是通用抠图档**：上游 README 明示「Models for general use in practical applications:
  *Not available yet*… the general-use weights of BiRefNet (v1) remain the ones to use in
  applications」。本档训练集为 DIS5K-TR，**不替代** `birefnet-general` / `birefnet-portrait`。
- **已实机验证（2026-12-13）**：RTX 5090 D / CUDA 13.3 / onnxruntime-gpu 1.32，
  `params.model = "birefnet-v2-dis5k"` 跑通 `matte`（输入 4608×1280 → RGBA，alpha 0–255，
  透明像素 86.8%）；冷启 3.1 s / 热 0.47 s；进程 GPU 专用内存峰值 **10816 MB**（含 CUDA
  context）、工作集 ≈1444 MB（`vram_estimate_mb` 已回填）。权重取自 ModelScope
  `freepik/BiRefNet-V2-DIS5K` 的 `onnx/model.onnx`（sha256 `7d0e39e5…69576a`）。
  未验证：openvino / rocm EP；上游的 ONNX↔torch 对齐数据本模块未复测。
- 落盘文件名为 URL 尾段 `model.onnx`（平台 URL 源按 basename 落盘），依赖 adapter
  「目录内恰有一个 `*.onnx`」分支识别；若手动放入多个 ONNX，需按 `<model_id>.onnx` 命名。
- 上游的 fp16 / int8 / uint8 ONNX 与其余 V2 基准档（COD / HRSOD / lite）**未声明为档位**，
  需要时按上述命名约定手动放置。

## 许可

代码 MIT。模型权重 MIT（ZhengPeng7/BiRefNet，Tier A 可捆绑再分发；
分发时保留上游版权与许可声明）。
