# GraphIR 导出与执行指南 · 1.6.12.x

GraphIR 是 RPP 设备执行图的中间表示，描述算子、执行依赖和输入输出张量。YOLO11-seg 示例将图像预处理、模型推理和非极大值抑制（NMS）融合为一张图，可重复加载并执行。

![从 YOLO11-seg ONNX 模型导出 GraphIR，执行端加载完整的 deploy 目录并输出张量和耗时](dist/graphir-workflow.svg)

## 环境准备

以下命令在仓库根目录执行。仅有源码时，请先按[构建说明](source/README.md)生成工具。已有 `deploy/` 时，直接进入[第 2 节](#run)。

| 工具 | 已验证环境 · Ubuntu 20.04 x86_64 |
| --- | --- |
| `dist/export/graphir-export` | 完整 XDL SDK 1.6.12.1、Python 3.13 及下列依赖 |
| `dist/run/graphir-run` | 配套 RPP 驱动（`rpp_drv_api`）及系统 C/C++ 运行库，无需 ONNX、OpenRT 或 Python |

导出校验与执行均使用 RPP 设备，默认编号为 `0`。若服务尚未启动，在独立终端运行 `/usr/local/rpp/bin/rpp_server` 并保持运行。

## 1. 导出 GraphIR

### 1.1 安装导出端依赖

首次安装使用独立的 Python 环境。后续在新终端导出时，执行 `source .venv/bin/activate`。

```bash
sudo apt-get install libyaml-cpp0.6 libjpeg-turbo8 libpng16-16 libgl1 libglib2.0-0
python3.13 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r dist/export/requirements.txt
```

| 用途 | Python 包（[版本清单](source/export/requirements.txt)） |
| --- | --- |
| 模型解析与简化 | `onnx`、`onnxsim` |
| CPU 参考推理与张量计算 | `onnxruntime`、`numpy` |
| 图像处理与校验配置解析 | `opencv-python`、`PyYAML` |

### 1.2 导出模型

示例采用 [YOLO11s-seg（80 类，不含 NMS）](source/export/README.md)，输入为静态 FP32 张量 `[1, 3, 640, 640]`。通过 `-m` 指定 ONNX 模型路径。

```bash
./dist/export/graphir-export -m /path/to/model.onnx --output output/yolo11s
```

**无需手动创建目录。** 允许使用已有的父目录 `output/`，末级目录 `yolo11s/` 必须由导出工具创建。 再次导出可改用 `--output output/yolo11s_v2`。

| `--output` 目标路径的状态 | 导出工具 | 执行工具 |
| --- | --- | --- |
| 目录不存在 | 自动创建 | 自动创建 |
| 已有空目录 | 拒绝写入 | 允许写入 |
| 已有非空目录 | 拒绝写入 | 拒绝写入 |

导出成功后，终端显示 `GraphIR ready` 和部署目录的绝对路径。

| 本例生成的路径 | 用途 |
| --- | --- |
| **`output/yolo11s/deploy/`** | 完整部署目录，作为 `--package` 的参数 |
| `output/yolo11s/validation/` | 导出失败时检查 `summary.json` 和对应步骤的日志 |

<a id="run"></a>

## 2. 执行 GraphIR

### 2.1 本地执行

默认使用部署目录中保存的样例输入。

```bash
./dist/run/graphir-run --package output/yolo11s/deploy --output output/results
```

使用指定的 640 × 640 图像进行性能测试，预热 2 次，执行 20 次。

```bash
./dist/run/graphir-run --package output/yolo11s/deploy \
  --input ./test.png --output output/single --warmup 2 --repeat 20
```

### 2.2 跨设备部署

将 `dist/run/` 和 `output/yolo11s/deploy/` 完整复制到目标设备，在两个目录的共同父目录执行以下命令。

```bash
./run/graphir-run --package ./deploy --output results
```

> `deploy/` 包含模型权重和样例输入，请按授权范围分发。仅复制 `ir_rpp_graph.json` 会缺少权重和设备模块。

## 3. 查看执行结果

以下命令对应第 2.1 节的默认样例。

```bash
od -An -t d4 output/results/frame0/count.bin
cat output/results/frame0/tensors.tsv
cat output/results/performance.json
```

| 结果文件 | 含义 |
| --- | --- |
| `frame0/count.bin` | 有效目标数量。YOLO11s-seg 在内置样例上的实测值为 `2` |
| `frame0/tensors.tsv` | 输出张量的文件名、类型、维度和字节数 |
| `performance.json` | `mean_graph_ms` 表示每帧平均设备执行耗时，单位为毫秒 |

执行工具输出原始张量，格式见[执行工具说明](source/run/README.md)。如需查看分割效果，在导出端执行以下校验命令。

```bash
./dist/export/graphir-export -m /path/to/model.onnx --output output/checked --verify
```

分割对照图保存在 `output/checked/validation/graph/reports/segmentation/comparison_panel.png`。单图校验仅用于检查转换结果。
