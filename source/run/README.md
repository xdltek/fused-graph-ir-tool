# graphir-run · 执行 GraphIR

在部署机上直接运行已经导出的图。依赖配套的 RPP 驱动运行环境和系统 C/C++ 运行库，无需原始 ONNX、OpenRT 或 Python。

GraphIR 记录设备执行的算子、依赖关系和输入输出。执行工具通过 `rpp_drv_api` 加载图、权重和设备模块，提交输入并取回结果。`--package` 直接接收图目录路径。

## 运行

将导图机生成的 `deploy/` 整个目录复制到执行工具目录，保留 `run.txt` 和 `stage0/`。确认配套的 `rpp_server` 已启动。已在 Ubuntu 20.04 x86_64 和 XDL SDK 1.6.12.1 配套驱动上验证。

```bash
./graphir-run --package ./deploy --output results
```

默认使用导图时保存的输入。工具自动创建结果目录，也可写入已有空目录。若目录包含文件或子目录，执行将终止。

| 结果文件 | 内容 |
| --- | --- |
| `results/frame0/tensors.tsv` | 每个输出张量的文件名、类型、维度和字节数 |
| `results/frame0/*.bin` | 原始输出张量 |
| `results/frames.tsv` | 输入与输出目录的对应关系 |
| `results/performance.json` | 平均每帧的输入传输、图执行、输出传输和主机耗时，单位为毫秒 |

## YOLO11-seg 输出张量

以下张量位于 `results/frame0/`。执行工具保存原始张量，应用程序可结合预测和原型重建实例掩码。

| 文件 | 类型与维度 | 含义 |
| --- | --- | --- |
| `count.bin` | INT32，1 | NMS 保留的目标数量 `count` |
| `indices.bin` | INT32，8400 × 2 | 前 `count` 行有效，每行依次为类别编号、候选框索引 |
| `boxes.bin` | FP32，8400 × 4 | 按候选框索引查询中心坐标、宽和高 |
| `prediction.bin` | FP32，116 × 8400 | 每列包含 4 个框参数、80 个类别分数和 32 个掩码系数 |
| `prototype.bin` | FP32，32 × 160 × 160 | 32 个掩码原型 |

## 指定输入图像与批量执行

```bash
./graphir-run --package ./deploy --input test640.png --output single --warmup 2 --repeat 20
./graphir-run --package ./deploy --input ./images --output batch
```

- 图像尺寸需与导出的图输入一致。YOLO11-seg 示例为 640×640。支持 PNG、JPEG、BMP、交错 RGB/BGR 文件和原始张量（`.bin`、`.raw`）。
- 目录输入按文件名排序，图和权重只加载一次。默认预热 2 次，`--repeat` 指定遍历次数，保存最后一轮结果。计时不含文件读写和图片解码。
- 多输入图可重复指定 `--input 张量名=文件`。默认设备编号为 0，可用 `--device` 修改。

也可直接加载旧图包或单个 `ir_rpp_graph.json`。需保留权重和模块的相对路径。缺少 `run.txt` 时使用驱动张量名，无法核对导出清单。仅加载可信图包。更多选项见 `./graphir-run --help`。

图片解码使用随程序编译的 stb_image，许可见 `LICENSE.stb_image`。
