# GraphIR 导出与执行指南 · 1.6.12.x

GraphIR 是 RPP 设备执行图的中间表示，描述算子、执行依赖和输入输出张量。导出工具将图像预处理与推理编入图中，检测和分割模型还包含非极大值抑制（NMS）。

**[支持模型清单与验证结果](source/export/SUPPORTED_MODELS.md)** · **[60 个模型的端到端性能](#performance)**

已验证 YOLOv5、YOLOv5u、YOLOv8 和 YOLO11 共 60 个模型的导出与独立执行。检测和分割在目标重叠时可能出现漏检，详见[多图精度验证与已知限制](source/export/SUPPORTED_MODELS.md#accuracy)。

![从 ONNX 导出 GraphIR，执行端加载完整的 deploy 目录并输出张量和耗时](dist/graphir-workflow.svg)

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
| 图像处理与校验结果可视化 | `opencv-python` |

### 1.2 导出模型

将 `/path/to/model.onnx` 替换为模型路径。各型号使用同一条命令。工具根据 ONNX 输出结构和任务元数据选择处理方式，`--verify` 增加 CPU 单图校验。

```bash
./dist/export/graphir-export -m /path/to/model.onnx --output output/model --verify
```

输入为静态 FP32 `images [1, 3, 640, 640]`。默认使用内置样例，可用 `--image ./test.png` 指定同尺寸图像。工具自动创建 `output/model/`。再次导出时可复用 `output/`，请更改末级目录名，例如 `output/model_v2`。

| `--output` 目标路径的状态 | 导出工具 | 执行工具 |
| --- | --- | --- |
| 目录不存在 | 自动创建 | 自动创建 |
| 已有空目录 | 拒绝写入 | 允许写入 |
| 已有非空目录 | 拒绝写入 | 拒绝写入 |

导出成功后，终端显示 `GraphIR ready` 和部署目录的绝对路径。

| 路径 | 用途 |
| --- | --- |
| **`output/model/deploy/`** | 完整部署目录，直接传给执行工具 |
| `output/model/validation/summary.json` | 导出状态和校验结论 |
| `output/model/validation/graph/reports/` | 分任务保存校验报告，检测与分割另含对照图 |

`PASS_WITH_WARNING` 表示存在阈值附近的候选差异，实际输出数量可能少于 CPU。详见[放行条件与 YOLOv5n 实测结果](source/export/SUPPORTED_MODELS.md#warning)。

<a id="run"></a>

## 2. 执行 GraphIR

### 2.1 本地执行

默认使用导出时保存的样例。执行工具自动读取图的阶段数和输入输出信息。

```bash
./dist/run/graphir-run --package output/model/deploy --output output/results
```

指定其他 640 × 640 图像时，可同时设置预热和执行次数。

```bash
./dist/run/graphir-run --package output/model/deploy \
  --input ./test.png --output output/single --warmup 2 --repeat 20
```

### 2.2 跨设备部署

将 `dist/run/` 和所选模型的整个 `deploy/` 复制到目标设备。在两个目录的共同父目录执行以下命令。

```bash
./run/graphir-run --package ./deploy --output results
```

> `deploy/` 包含模型权重和样例输入，请按授权范围分发。仅复制 `ir_rpp_graph.json` 会缺少权重和设备模块。

## 3. 查看执行结果

```bash
cat output/results/frame0/tensors.tsv
cat output/results/performance.json
```

| 任务 | `output/results/frame0/` 中的结果 |
| --- | --- |
| 检测、实例分割 | `count.bin` 为有效目标数，`indices.bin` 为类别与候选框索引。分割另含掩码系数和原型 |
| 分类、姿态估计、旋转框检测 | `output_0.bin` 为原始 FP32 张量，应用端负责解码 |

`tensors.tsv` 列出文件名、类型、维度和字节数。在 `performance.json` 中查看单帧平均耗时，字段定义见[性能测试](#performance)。张量读取方法见[执行工具说明](source/run/README.md)。

<a id="performance"></a>

## 4. GraphIR 端到端性能（640 × 640）

[目标检测](#perf-detect) · [实例分割](#perf-seg) · [图像分类](#perf-cls) · [姿态估计](#perf-pose) · [旋转框检测](#perf-obb)

60 个模型均通过 `graphir-run` 逐个执行。使用部署目录中保存的同一张样例图像，批量大小为 1。每个模型预热 10 次，随后连续执行 100 次。表中耗时为**单帧平均值，单位为毫秒**。

| 测试环境 | 配置 |
| --- | --- |
| 设备 | RPP_R9（920 MHz），PCIe 2.0 ×4，RPP 内核驱动 2.0.16.25 |
| 主机 | AMD Ryzen 5 5600G，Ubuntu 20.04.6 x86_64，XDL SDK 1.6.12.1 |

```bash
./dist/run/graphir-run --package output/model/deploy --device 0 --warmup 10 --repeat 100 --output benchmark
cat benchmark/performance.json
```

| 指标 | `performance.json` 字段 | 计时范围 |
| --- | --- | --- |
| H2D | `mean_h2d_ms` | 主机向设备传输输入 |
| 图执行 | `mean_graph_ms` | 图内预处理、推理及已编入图的后处理 |
| D2H | `mean_d2h_ms` | 设备向主机回传全部输出张量 |
| 端到端 | `mean_host_ms` | 主机从提交输入传输前到等待输出完成的实测时间 |

前三项由设备事件计时。其他开销为端到端耗时减去前三项之和，包含主机提交与同步等开销。串行 FPS 按 `1000 / mean_host_ms` 换算。各列分别四舍五入，合计可能略有差异。

计时不含导图、加载图和权重、文件读写、图像解码或应用端后处理。分割输出包括掩码系数和原型，分类、姿态及旋转框任务回传原始张量。

<a id="perf-detect"></a>

### 目标检测

| 模型 | H2D | 图执行 | D2H | 其他开销 | 端到端 | 串行 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv5n | 0.856 | 6.076 | 4.988 | 0.275 | 12.194 | 82.0 |
| YOLOv5s | 0.852 | 7.157 | 4.971 | 0.349 | 13.330 | 75.0 |
| YOLOv5m | 0.864 | 13.425 | 4.967 | 0.326 | 19.583 | 51.1 |
| YOLOv5l | 0.903 | 17.906 | 4.995 | 0.341 | 24.145 | 41.4 |
| YOLOv5x | 0.872 | 32.049 | 5.003 | 0.339 | 38.263 | 26.1 |
| YOLOv5nu | 0.839 | 4.527 | 1.555 | 0.266 | 7.187 | 139.1 |
| YOLOv5su | 0.840 | 5.946 | 1.629 | 0.250 | 8.665 | 115.4 |
| YOLOv5mu | 0.840 | 11.932 | 1.613 | 0.354 | 14.739 | 67.8 |
| YOLOv5lu | 0.959 | 18.268 | 1.648 | 0.359 | 21.234 | 47.1 |
| YOLOv5xu | 0.884 | 34.091 | 1.598 | 0.416 | 36.988 | 27.0 |
| YOLOv8n | 0.845 | 4.557 | 1.597 | 0.265 | 7.264 | 137.7 |
| YOLOv8s | 0.838 | 6.427 | 1.553 | 0.264 | 9.081 | 110.1 |
| YOLOv8m | 0.862 | 13.670 | 1.610 | 0.300 | 16.442 | 60.8 |
| YOLOv8l | 0.862 | 22.280 | 1.614 | 0.387 | 25.142 | 39.8 |
| YOLOv8x | 0.874 | 37.192 | 1.640 | 0.281 | 39.988 | 25.0 |
| YOLO11n | 0.848 | 4.980 | 1.633 | 0.231 | 7.692 | 130.0 |
| YOLO11s | 0.823 | 7.101 | 1.557 | 0.306 | 9.786 | 102.2 |
| YOLO11m | 0.883 | 14.605 | 1.602 | 0.358 | 17.448 | 57.3 |
| YOLO11l | 0.869 | 18.568 | 1.605 | 0.368 | 21.410 | 46.7 |
| YOLO11x | 0.904 | 35.675 | 1.607 | 0.329 | 38.515 | 26.0 |

YOLOv5m 使用三阶段图，阶段之间的设备内复制计入图执行。其余模型均使用单阶段图。YOLOv5n 在内置样例上有一个候选的分数低于 0.25，设备保留 2 个目标，CPU 保留 3 个。

<a id="perf-seg"></a>

### 实例分割

| 模型 | H2D | 图执行 | D2H | 其他开销 | 端到端 | 串行 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n-seg | 0.888 | 8.742 | 3.999 | 0.324 | 13.954 | 71.7 |
| YOLOv8s-seg | 0.924 | 12.559 | 4.031 | 0.353 | 17.867 | 56.0 |
| YOLOv8m-seg | 0.921 | 22.700 | 4.029 | 0.343 | 27.993 | 35.7 |
| YOLOv8l-seg | 1.016 | 51.561 | 4.029 | 0.315 | 56.920 | 17.6 |
| YOLOv8x-seg | 0.927 | 74.828 | 4.011 | 0.318 | 80.084 | 12.5 |
| YOLO11n-seg | 0.829 | 9.182 | 4.001 | 0.403 | 14.414 | 69.4 |
| YOLO11s-seg | 0.897 | 13.267 | 4.007 | 0.331 | 18.501 | 54.1 |
| YOLO11m-seg | 0.894 | 43.887 | 4.029 | 0.318 | 49.129 | 20.4 |
| YOLO11l-seg | 0.970 | 47.752 | 4.036 | 0.310 | 53.067 | 18.8 |
| YOLO11x-seg | 0.928 | 80.814 | 4.016 | 0.347 | 86.105 | 11.6 |

<a id="perf-cls"></a>

### 图像分类

| 模型 | H2D | 图执行 | D2H | 其他开销 | 端到端 | 串行 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n-cls | 0.853 | 1.608 | 0.028 | 0.192 | 2.682 | 372.9 |
| YOLOv8s-cls | 0.834 | 2.355 | 0.018 | 0.199 | 3.406 | 293.6 |
| YOLOv8m-cls | 0.815 | 7.450 | 0.019 | 0.312 | 8.596 | 116.3 |
| YOLOv8l-cls | 0.858 | 13.753 | 0.009 | 0.347 | 14.967 | 66.8 |
| YOLOv8x-cls | 0.867 | 23.649 | 0.020 | 0.331 | 24.866 | 40.2 |
| YOLO11n-cls | 0.827 | 2.082 | 0.023 | 0.214 | 3.146 | 317.9 |
| YOLO11s-cls | 0.838 | 3.258 | 0.029 | 0.184 | 4.309 | 232.1 |
| YOLO11m-cls | 0.827 | 7.683 | 0.016 | 0.222 | 8.749 | 114.3 |
| YOLO11l-cls | 0.772 | 10.409 | 0.033 | 0.417 | 11.630 | 86.0 |
| YOLO11x-cls | 0.852 | 21.495 | 0.010 | 0.373 | 22.730 | 44.0 |

<a id="perf-pose"></a>

### 姿态估计

| 模型 | H2D | 图执行 | D2H | 其他开销 | 端到端 | 串行 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n-pose | 0.844 | 3.154 | 0.991 | 0.190 | 5.179 | 193.1 |
| YOLOv8s-pose | 0.839 | 5.213 | 0.900 | 0.277 | 7.229 | 138.3 |
| YOLOv8m-pose | 0.853 | 12.591 | 0.923 | 0.263 | 14.630 | 68.4 |
| YOLOv8l-pose | 0.886 | 21.202 | 0.975 | 0.403 | 23.466 | 42.6 |
| YOLOv8x-pose | 0.889 | 36.435 | 0.956 | 0.368 | 38.648 | 25.9 |
| YOLO11n-pose | 0.838 | 3.633 | 1.012 | 0.249 | 5.731 | 174.5 |
| YOLO11s-pose | 0.841 | 5.819 | 1.002 | 0.190 | 7.853 | 127.3 |
| YOLO11m-pose | 0.881 | 13.602 | 0.959 | 0.317 | 15.760 | 63.5 |
| YOLO11l-pose | 0.884 | 17.570 | 0.945 | 0.364 | 19.762 | 50.6 |
| YOLO11x-pose | 0.820 | 35.123 | 0.980 | 0.365 | 37.288 | 26.8 |

<a id="perf-obb"></a>

### 旋转框检测

| 模型 | H2D | 图执行 | D2H | 其他开销 | 端到端 | 串行 FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv8n-obb | 0.834 | 2.954 | 0.324 | 0.188 | 4.300 | 232.5 |
| YOLOv8s-obb | 0.847 | 5.000 | 0.232 | 0.210 | 6.288 | 159.0 |
| YOLOv8m-obb | 0.878 | 12.423 | 0.311 | 0.270 | 13.883 | 72.0 |
| YOLOv8l-obb | 0.898 | 21.145 | 0.323 | 0.352 | 22.718 | 44.0 |
| YOLOv8x-obb | 0.835 | 36.327 | 0.299 | 0.393 | 37.855 | 26.4 |
| YOLO11n-obb | 0.840 | 3.455 | 0.310 | 0.179 | 4.785 | 209.0 |
| YOLO11s-obb | 0.848 | 5.620 | 0.294 | 0.246 | 7.009 | 142.7 |
| YOLO11m-obb | 0.886 | 13.537 | 0.280 | 0.339 | 15.043 | 66.5 |
| YOLO11l-obb | 0.903 | 17.490 | 0.284 | 0.336 | 19.013 | 52.6 |
| YOLO11x-obb | 0.870 | 35.044 | 0.292 | 0.390 | 36.597 | 27.3 |
