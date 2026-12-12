# 气溶胶 TEM 颗粒批量分析软件开发路线图

**首版交付**　研究人员在本机运行一条命令，为一批静态电镜图生成原图坐标下的 COCO 实例掩码、逐颗粒 CSV、带编号的轮廓叠加图，以及按样品汇总的二维粒径分布。COCO 可单独检查、修订和交付。指定修订版本后，普通 CPU 即可重新生成量测表、叠加图与分布。

设计依据为[原始技术笔记](tem-image-processing.zh-CN.md)和已确认的批处理与计数口径。实测样品使用本地 `data/raw/`。本文保留路线图与验收目标。已实现的命令见[使用说明](../README.md)。格式兼容性、分割质量与运行时间列入实图验收。

## 1. 研究人员怎样使用

以下命令展示首次运行和复核后重算两条路径。开发时优先打通这两条路径，再增加算法选项。

```bash
tem run --input data/raw --out runs/pilot
tem measure --images data/raw --coco runs/pilot/instances.reviewed.coco.json --out runs/reviewed
```

| 每次成功批处理的产物 | 使用方式 |
| --- | --- |
| `instances.coco.json` | 正式交付的 COCO。每张图保留原始宽高、文件对应关系及全部候选实例。零检出视野也保留图像记录。 |
| `particles.csv` | 每个实例一行。通过 `image_id`、`annotation_id` 找到同版 COCO 中的掩码，通过原图文件名找到采集图。 |
| `overlays/` | 每个视野一张 PNG。原图上绘制细轮廓和实例编号，标出截边与待核实对象；有空白视野时也输出预览。 |
| `summary.csv`、`size_distribution.csv` | 按样品汇总候选数、纳入数、排除原因、缺标尺数；输出带单位、组界和计数的 ECD 分布，便于跨样品使用同一组界。 |
| `run.json` | 记录输入指纹、样品映射、像素标定、有效视野、模型权重摘要、代码版本、预处理、提示、量测规则、COCO 摘要以及逐图成功或失败状态。 |

困难视野可通过提示文件给出原图像素坐标的示例框或正负点，指定 `image_id` 单图重跑，生成新版本并沿用其余视野。研究人员也可在支持 COCO 的标注工具中改轮廓。导回时检查图像尺寸、坐标、实例 ID 和质量标记，重新从掩码计算面积及外接框。每个版本独立保存，预览、统计和 COCO 指向同一版。若外部工具重编号或丢弃扩展字段，导入时报告差异，对无法可靠关联的复核信息标为待核实。

## 2. 技术栈与选择依据

| 层 | 首版选择 | 在本项目中承担的工作 |
| --- | --- | --- |
| 环境与运行入口 | Python 3.12、uv、pyproject.toml、Typer | 本机默认 Python 为 3.11.2，已安装 uv。创建项目专用的 3.12 环境；用 uv.lock 锁定依赖和 CUDA wheel 来源，用 CLI 暴露批跑与重算。将 GPU 推理依赖做成可选组，量测命令独立启动。[SAM 官方环境要求](https://github.com/facebookresearch/sam3#installation) · [uv 的 PyTorch 配置](https://docs.astral.sh/uv/guides/integration/pytorch/) |
| 电镜数据与标定 | tifffile、RosettaSciIO、NumPy；多维信号按需使用 HyperSpy | TIFF 保留位深和标签，DM3/DM4、SER/EMI 用 RosettaSciIO 对应读入器。统一输出二维数组、横纵轴标定、单位、平面索引和原始元数据。HyperSpy 2.x 的读写也由 RosettaSciIO 提供。普通二维批处理可直接调用读入器；需要按导航轴遍历倾转/时间序列，或把颗粒与谱像中的能量轴对应时，引入 HyperSpy 的 Signal、axes_manager 和惰性读取。[HyperSpy 数据读写](https://hyperspy.org/hyperspy-doc/current/user_guide/io.html) · [RosettaSciIO](https://hyperspy.org/rosettasciio/) |
| 本机实例分割 | Meta 官方 Python 包 sam3、SAM 3.1 权重、PyTorch、torchvision、CUDA | CLI 进程在 A100 上一次加载本地权重，每个静态视野独立建立单帧会话。先验证单卡、关闭编译和 FA3 的组合，记录端到端耗时与峰值显存。[官方构建函数](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model_builder.py) |
| 视觉结果与交付 | Supervision 0.33.2（`supervision[coco]`） | SAM 输出、人工修订版、质检预览与逐颗粒表统一使用 `sv.Detections`。复用 COCO 数据集读写、RLE 编码、实例筛选、轮廓与标签标注、CSV 输出。该版本支持 NumPy 后端，首版应用直接依赖中移除 OpenCV。[数据集接口](https://supervision.roboflow.com/latest/datasets/core/) · [OpenCV 迁移说明](https://supervision.roboflow.com/latest/how_to/opencv_migration/) |
| 电镜预处理与形貌 | NumPy、SciPy、scikit-image | NumPy 保留高位深数据并做分位数映射；SciPy 做背景估计及频域对照；scikit-image 负责 CLAHE、轻度去噪、形态学与 regionprops_table。以相同掩码在原始灰度上量测，记录库、参数和标定。[形貌量测](https://scikit-image.org/docs/stable/api/skimage.measure.html) |
| 统计与核验 | pandas、pycocotools | pandas 从逐粒表生成样品汇总与分箱计数。pycocotools 通过 coco 扩展提供参考多边形栅格化，并独立核验最终 RLE。 |

### Supervision 如何贯穿批处理与人工复核

整图与切块共用一个本地 SAM 回调。它接收一张模型输入图，返回该图坐标下的 `sv.Detections`。在切块模式下，Supervision 负责生成窗口、将框和掩码放回原图、合并候选、编码 COCO 和渲染预览。项目代码负责 TEM 标定、调用官方 SAM、维护跨版本实例编号和复核属性。第 3 节给出逐步的接口与验收条件。[切图接口](https://supervision.roboflow.com/latest/detection/tools/inference_slicer/) · [数据集接口](https://supervision.roboflow.com/latest/datasets/core/)

复核时，普通视野用 `sv.DetectionDataset.from_coco(..., force_masks=True, mask_rasterizer="pycocotools")` 读取掩码，按原 JSON 的图像与标注记录恢复 ID。8K 的正式 RLE 交付件采用第 3 节的紧凑掩码读回路径。量测在原始灰度上完成，标量结果与 COCO 编号一起交给 `sv.CSVSink` 输出逐粒表。空白图仍输出预览和图像记录。[Supervision CSV 写入器](https://supervision.roboflow.com/latest/detection/tools/save_detections/)

**已核验的范围。** 在 Python 3.12、Supervision 0.33.2、未安装 cv2 的隔离环境中，两张合成视野（含一张空白图）走通了压缩 RLE 导出、稳定实例 ID 回填、Supervision 读回和 pycocotools 独立解码。三个掩码覆盖孔洞、重叠和单像素目标，读回均逐像素一致。另验证了轮廓与自定义编号绘制、逐粒 CSV 的编号输出。实图速度、人工标注器往返和官方 SAM 3.1 全流程仍在 M1–M4 验收。

### SAM 3.1 本地部署与静态图入口

1. 在项目独立环境安装固定提交的官方 Python 包 `sam3`，取得官方模型仓库访问权后，将指定修订的 `facebook/sam3.1` 权重文件 `sam3.1_multiplex.pt` 缓存到本机。运行清单记录上游提交、权重修订和 SHA-256。普通图像入口 `build_sam3_image_model()` 默认加载 `sam3.pt`，因此本项目显式选择 3.1 构建函数。[官方模型卡](https://huggingface.co/facebook/sam3.1) · [官方构建代码](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model_builder.py)
2. 使用 `build_sam3_predictor(version="sam3.1", checkpoint_path=local_checkpoint, compile=False, use_fa3=False)`。官方加载器支持把一张图作为单帧资源读取。对每张原图派生模型输入 PNG，在独立会话的第 0 帧提交提示、取回掩码并关闭会话。复用已加载模型，隔离不同视野的对象状态。高位深原图单独保留用于定量。[官方单图加载代码](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model/io_utils.py) · [官方 3.1 提示示例](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/examples/sam3.1_video_predictor_example.ipynb)
3. M1 分别验证自动文本提示、同图示例框、单实例正负点。用横纵尺寸不同的图检查提示和掩码坐标，用密集图检查配置的对象数上限、返回实例数与切块去重。部署验收需要看到实际加载的权重、本机推理输出和独立解码的 COCO；小颗粒召回与静态图吞吐量用 TEM 样图实测。

## 3. 各模块的数据约定

**导入与标定。** 保留原始文件。每个输入图像平面分配稳定的 image_id，记录样品、批次、衬底、源文件及平面索引、横纵像素尺寸和标定来源。优先使用可核验的仪器元数据，也支持记录人工核验的标尺换算。屏幕或打印 DPI 不作为样品尺度。裁去信息栏、缩放、切块时记录变换；模型输出在有效成像区拼合，回映至完整原图画布。原生仪器格式可另导出同尺寸无标注底图供外部复核，记录与原文件的映射。

**自动分割。** 第一条可运行基线对每张图自动提交固定概念提示（例如 `particle`），返回候选、置信度与实例掩码。用相同视野与传统阈值基线比较。若小颗粒或低衬度形态系统性漏检，评估重叠切块、程序生成的候选点或网格点，通过实例提示入口分割并在原图坐标去重。按真实相邻颗粒和切块交界样本验证去重规则。困难图允许同图示例框搜索类似颗粒，也允许单实例正负点修边。保留自动结果和修订来源。[官方会话与提示接口](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model/sam3_base_predictor.py)

**COCO 与量测。** 导出标准 images、annotations、categories；每个实例写入 id、image_id、category_id、segmentation、area、bbox、iscrowd。原图大小的 RLE 可保留团聚体枝间背景和独立孔隙。质量标记放在扩展属性里，未能判定的属性保留未知状态。对外部修订版支持常见 polygon 与 RLE 输入。逐个解码实例，允许不同实例的投影相交。

| 统计情形 | COCO、CSV 与默认粒径分布 |
| --- | --- |
| 完整独立颗粒或天然团聚体 | 一个实例一行，保留外缘和可见孔隙。天然团聚体按整体纳入。 |
| 可辨边界的相邻颗粒 | 分别保存可辨轮廓。完整轮廓各计一个，无法观测的部分单独标记。 |
| 确认重叠且无法可靠拆分；有效视野边界截断 | 保留掩码和可见部分的测量值，记录原因，排除出完整颗粒的粒径分布。多项原因可并存，汇总按实例去重计数。 |
| 接触微栅或孔边 | 保存接触标记；完整轮廓仍可纳入。疑似微栅误检可在复核时剔除，并保留原始自动版本。 |
| 缺少物理标尺 | 保留像素面积、像素 ECD 等字段。物理量留空，报告缺标尺原因。跨倍率的 nm 分布仅汇总有可靠标定的实例。 |

首版 CSV 的核心字段为样品与图像 ID、原图名、实例 ID、掩码版本、复核状态、纳入状态与原因、像素面积、像素 ECD、物理面积、物理 ECD、长短轴、纵横比和掩码内平均原始强度。所有长度与面积字段在列名写明单位。对含 N 个前景像素的掩码，面积为 N × sₓ × sᵧ，ECD 为 √(4A/π)。对于非方形像素，在物理坐标下计算轴长与纵横比。原始灰度按仪器条件解释，增强图仅用于寻找边界。每个汇总标明源掩码版本和复核覆盖数，自动结果可立即出表。

### 整孔零样本分割、跨块合并与 COCO 交付

**模型边界。** 生产分析和消融均固定 Meta 官方 SAM 3.1 的代码提交、权重 SHA-256 与推理模式。可变项是图像预处理、取景尺度、提示和输出合并策略。模型保持冻结，整个路线图的 SAM 部分均限定为零样本推理。每次运行记录这些配置。自动预测的 COCO 类别统一为 `particle`；合成数据的沙尘、海盐和 SOA 样真值仅用于分组评价。单帧官方输出中的 `out_binary_masks`、`out_probs` 与当前会话的对象编号一一对齐，适配器从布尔掩码重新计算像素框，再生成 `sv.Detections`。[官方 3.1 预测输出](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model/sam3_multiplex_tracking.py)

**何时切块。** 原生 8K 图上 100 nm 目标约宽 6.55 px，若将整孔缩到模型的 1008 像素输入宽度，只剩约 0.81 px。2K 原图上相同目标约宽 1.64 px，切块仅能保留已有采样。8K 优先试重叠切块，整图推理仍作为每个分辨率独立的基线。已经取得单幅 TIFF 时可以直接做切块推理。只有输入由多次实拍组成时，才另做相邻照片的配准与标尺核验；同一沉积颗粒只分配一个最终实例 ID。[SAM 构建配置](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model_builder.py)

#### 从一张原图到一份 COCO

| 环节 | 复用的 Supervision 接口 | 本项目传入什么、取回什么 |
| --- | --- | --- |
| 切图 | `sv.InferenceSlicer` | 输入与原图同尺寸、同方向的三通道显示映射。首轮用 1024 × 1024 px、横纵各重叠 256 px。16 位灰度映射与可选增强在整幅有效视野确定，避免相邻块出现不同的对比度。 |
| 单块 SAM 推理 | `sv.mask_to_xyxy(..., coordinate_convention="exclusive")`、`sv.Detections` | 本地冻结的 SAM 3.1 对回调收到的块建立独立单帧会话。把输出掩码恢复到实际块的高宽，传入布尔掩码、半开像素框、分数和单一颗粒类别；空块返回 `sv.Detections.empty()`。 |
| 叠回原图坐标 | `slicer(image)` | 切片器按窗口原点同时平移框和掩码。`compact_masks=True` 将实例存为带偏移的紧凑掩码。返回结果已使用传入图像的坐标，可直接用于合并与导出。仅当调用前确实裁过信息栏或 ROI 时，再把该外层偏移应用一次。 |
| 跨块合并 | `sv.OverlapFilter`、`Detections.with_nms()`、`Detections.with_nmm()` | 消融时用 `KEEP_ALL` 缓存全图候选，用相同候选比较掩码 NMS 和 NMM。确定策略后可在切片器中直接配置 `NON_MAX_SUPPRESSION` 或 `NON_MAX_MERGE`、比较量与阈值。 |
| 写入正式 COCO | `CompactMask.to_coco_rle(compressed=True)`、`sv.DetectionDataset.as_coco()` | 每个最终实例编码为原图画布的一个压缩 RLE。按下述透传方式写文件，保留孔洞、单像素和投影重叠。 |
| 将 COCO 画在原图上 | `sv.MaskAnnotator` / `sv.PolygonAnnotator`，然后 `sv.LabelAnnotator` | 读回交付版 COCO，在同尺寸的原图显示副本上叠加填色或细轮廓，显式传入该图的 annotation_id 标签。原始 16 位灰度用于量测。 |

切片器接口可直接表达以下试验。示例中的 `predict_tile` 是项目需要实现的官方 SAM 适配器，`model_rgb` 是本视野的模型输入。每次只向已加载的本机模型提交一个窗口。[切片器文档](https://supervision.roboflow.com/latest/detection/tools/inference_slicer/) · [0.33.2 的切片和回映实现](https://github.com/roboflow/supervision/blob/0.33.2/src/supervision/detection/inference/inference_slicer.py)

```python
slicer = sv.InferenceSlicer(
    callback=predict_tile,
    slice_wh=(1024, 1024),
    overlap_wh=(256, 256),
    compact_masks=True,
    overlap_filter=sv.OverlapFilter.KEEP_ALL,
    thread_workers=1,
    batch_size=1,
)
candidates = slicer(model_rgb)
nms = candidates.with_nms(threshold=0.5, overlap_metric="IOU", overlap_on="mask")
nmm = candidates.with_nmm(threshold=0.4, overlap_metric="IOS", overlap_on="mask")
```

**接缝与提示。** NMS 从重叠候选中选留一个。NMM 对满足条件的候选取掩码并集。IoU 以并集为分母，IoS 以较小掩码面积为分母，因此有助于发现被切短的同一颗粒，也可能把投影重叠的两个真实颗粒合为一个。两种内置过滤都作用于全图候选。开发集同时考核跨缝拆分和邻粒误合并，阈值仅作试验起点。互不相交的碎片无法凭重叠判定归属。对仍有歧义的区域，可用 `sv.crop_image` 按已知原图 ROI 取一个覆盖双方的新窗口，重跑同一官方模型并用锁定版本的 `supervision.detection.inference.inference_slicer.move_detections(..., offset=[x0,y0], resolution_wh=(W,H))` 回映；仍有歧义就标记复核。人工框或正负点也走这个已知 ROI 的入口，按实际窗口宽高转换提示。普通切片回调只收到块图，内部可记录候选是否触块边；最终是否截断按原始有效视野判断。官方 multiplex 同会话输出可能裁去投影交叠部分，此类边界需独立实例提示或人工复核。[Supervision 合并实现](https://github.com/roboflow/supervision/blob/0.33.2/src/supervision/detection/core.py) · [官方 SAM 输出](https://github.com/facebookresearch/sam3/blob/e5c4f025d249bee7882e25251e6c331f3830d101/sam3/model/sam3_multiplex_tracking.py)

**COCO 写盘约定。** 每幅原图对应一条 `images`，包括零检出视野。每个合并后的颗粒对应一条 `annotations`，包含 `id`、`image_id`、`category_id`、`segmentation={size:[H,W], counts:字符串}`、像素框 `bbox=[x,y,w,h]`、前景像素数 `area` 和 `iscrowd`。独立颗粒取 0，包括内部带孔的颗粒。自动预测类别表为 `particle`。为保证所有掩码精确往返，按以下顺序导出。[0.33.2 COCO 写入实现](https://github.com/roboflow/supervision/blob/0.33.2/src/supervision/dataset/formats/coco.py)

1. 紧凑掩码直接调用 `to_coco_rle(compressed=True)`，用 `mask.area` 取像素数。普通小图稠密掩码可用 `sv.mask_to_rle`。两条路径的 RLE 均以原始图像尺寸编码。
2. 为写入器构造一份 `mask=None` 的 `sv.Detections`，保留半开 `xyxy` 和 `class_id`，在 `data` 中给出 `supervision.config.COCO_RAW_SEGMENTATION` 对应的 RLE 对象数组、`area` 和 `iscrowd`。这样 `as_coco(annotations_path=...)` 直接写入已编码的 RLE。若同时给它稠密 mask，写入器会优先处理 mask，可能走多边形近似。底图采用无文件名碰撞的同尺寸图像，记录与仪器源文件的映射。
3. 按确定的图像与实例映射补入跨版本稳定 ID、复核属性及实际许可信息。库默认按导出顺序编号。CSV 和预览都读取最终编号，不能依赖 SAM 会话编号或候选顺序。

**8K 预览。** 按图取出正式 COCO 的 RLE，用 `sv.CompactMask.from_coco_rle(rles, image_shape=(H,W), xyxy=...)` 还原。传入已核验的紧致裁剪框时，该 API 的右下角为**含端点**坐标，COCO 的 `[x,y,w,h]` 对应 `[x,y,x+w−1,y+h−1]`。常规 `Detections.xyxy` 在本项目继续使用半开框。将紧凑掩码直接交给标注器，库按实例局部解码，在一张原图画布上绘制；无需自行拼接各块预览或建立 N × H × W 的整幅掩码栈。核查孔隙、微粒和相邻投影时看掩码填色及单实例覆盖，编号轮廓图用于定位。[紧凑掩码实现](https://github.com/roboflow/supervision/blob/0.33.2/src/supervision/detection/shapes/compact_mask.py) · [标注器文档](https://supervision.roboflow.com/latest/detection/annotators/)

**已做的接口验收。** 用已知掩码回调处理 112 × 48 px 非方图，两个 64 × 48 px 窗口重叠 16 px。三个颗粒包括一个孔洞和一个跨缝长颗粒。`KEEP_ALL` 得到 5 个候选；掩码 NMS / IoU 0.5 和 NMM / IoU 0.5 各保留 4 个；NMM / IoS 0.4 得到 3 个。最后一组实际经过切片器内置合并、压缩 RLE 和 `as_coco` 写盘，独立解码后三个掩码、框及面积均与真值一致。读回后在紧凑和稠密两条路径分别画填色、轮廓和编号，对应图像逐像素一致。另有 4 张合成视野（含空白）从原始 TIFF 和已写盘 COCO 重绘的轮廓预览，与已有 PNG 一致。上述验收覆盖库接口。SAM 在真实 TEM 上的召回、误合并率及 8K 资源占用留待 M1/M2 测定。

### 无实测样本时的多尺度合成 TEM 数据

[生成脚本](../scripts/generate_synthetic_tem.py)与[高倍视野样例](../examples/synthetic-tem/)已提供。脚本先在同一张载网的物理坐标系中生成碳膜和颗粒，依次输出整网、完整单孔、孔内或孔边高倍视野。同一个颗粒跨层级复用位置、形状和朝向，按各自采样间距重新渲染。原始图像目录继续用于实测数据。

**尺度。** 采用 G200-Cu 方孔铜网标称直径 3.05 mm、节距 125 µm、孔宽 90 µm、网条宽 35 µm，假设孔上覆连续碳膜。2048 × 2048 的整网图覆盖 3.328 mm，每像素 1.625 µm。100 nm 颗粒在整网仅占 0.062 像素，在默认 16 nm/px 的局部视野占 6.25 像素。整网按颗粒位置和面积近似亚像素衰减；红框与编号仅绘制在单独的导航 PNG 上。铜网边框宽度、碳膜起伏、散落密度、模糊和噪声均属生成参数。[EMS 铜网规格，G200-Cu](https://www.emsdiasum.com/microscopy/products/brochures/2019/EMS_Grids_2019.pdf)

**取景与可见性。** 整网导航图框出选中的网格。每张完整单孔图居中覆盖一个 125 × 125 µm 节距，中央可见 90 × 90 µm 膜覆盖孔，四周各有 17.5 µm 宽的铜条。单孔导航副本上的红框对应高倍 TIFF。原始 TIFF 保留无标记灰度；高倍视野可从膜内或孔边取景。默认采样如下，表中数值为名义投影宽度除以像素尺寸。

| 层级 | 视野宽度 / 横向像素 | 采样间距 | 100 nm 颗粒 | 1 µm 颗粒 |
| --- | --- | --- | --- | --- |
| 整网 | 3328 µm / 2048 px | 1625 nm/px | 0.06 px | 0.62 px |
| 完整单孔 | 125 µm / 2048 px | 61.0 nm/px | 1.64 px | 16.4 px |
| 高倍局部 | 12.288 µm / 768 px | 16 nm/px | 6.25 px | 62.5 px |

单孔图中，0.7–4.0 µm 沙尘约占 11–66 px，0.45–3.0 µm 海盐约占 7–49 px，而 60–300 nm 的 SOA 样颗粒仅约占 1–5 px。单孔渲染对每个颗粒在像素内做 4 × 4 子采样，细小目标只贡献部分衬度。能否检出还取决于模糊、背景纹理、噪声和显示缩放。完整网孔可作为 SOA 样颗粒的正式分析视野。在全孔原始采样上分块推理，分别验证目标粒径段的召回、空白膜误检和 ECD 偏差，再决定可报告空间分布、计数或粒径的下限。配对的高倍原图用于抽查漏检和边界。高倍视野是局部抽样，报告数量时保留其采样面积；同一视野在导航图和高倍图中只计一次。

**按科研目标设整孔采样。** 生成器的 `--cell-pixels` 独立控制 125 µm 完整网孔的原生采样（1024、2048、4096、8192，默认 2048）；`--nm-per-px` 和 `--pixels` 控制高倍局部。以 100 nm 颗粒为例，2K、4K、8K 整孔图分别约占 1.64、3.28、6.55 px；60 nm 在 8K 时也仅约 3.93 px。整孔采样可由高原生分辨率相机或多个实拍高倍图配准拼成。已有 2K 图插值至 8K 不能补回细节；推理时按原图切块并在重叠区去重，避免整孔缩小到模型输入尺寸。原始 16 位表示灰度位深。`acquire` 中整孔与局部的模糊均为高斯 σ=0.8 px，计数模型取单位透射 2400 期望计数/像素、读出噪声标准差 4 计数。它没有标定真实镜头、探测器或束流剂量；变更原生像素数会同时改变模型中的物理模糊宽度和单位面积计数。跨档结果只用于测试软件与采样假设。

**现有样例对照。** 种子 42 的两个膜内视野，按几何真值选出 18 个离视野边缘及其他颗粒足够远的 SOA 样实例。在完整网孔及对应高倍图用同一物理中心、名义半径和邻近膜背景比较相对灰度下降。名义宽度小于 150 nm 的 9 个实例，其相对灰度下降中位数从 2K 整孔的 2.9% 变为高倍的 6.7%。这是已知位置的局部对比度；独立盲检与人工/真值掩码匹配后才能报告检出率。化学或来源标签需独立证据。

| 合成类别 | 实验观察依据 | 脚本中的几何与强度假设 |
| --- | --- | --- |
| 矿物沙尘 | 单颗粒 TEM 观察到不规则晶态颗粒，形状与粒径均有变化。[Adachi 等，图 2、4](https://acp.copernicus.org/articles/22/14421/2022/) | 名义宽度 0.7–4.0 µm，随机朝向、长宽比和不规则棱面；内部衬度随位置变化。 |
| 海盐 | 干燥富 NaCl 海盐可出现近立方晶体，外围物质衬度较淡；盐的来源与湿度会影响形态。[单颗粒显微与光谱实验](https://pubs.rsc.org/en/content/articlehtml/2013/cp/c3cp43899f) | 名义宽度 0.45–3.0 µm，以圆角程度可变的盐晶投影和较淡外围表示干态情形。 |
| SOA 样有机颗粒 | 非晶有机颗粒在明场 TEM 中常呈弱衬度。实验室 SOA 的撞击行为也会随生成条件改变。[北极颗粒 TEM 研究](https://acp.copernicus.org/articles/22/14421/2022/) · [α-蒎烯 SOA 撞击实验](https://pmc.ncbi.nlm.nih.gov/articles/PMC4040618/) | 名义宽度 60–300 nm，近圆或椭圆，边缘衰减平滑。用弱对比的小目标检验召回；SOA 样标签记录的是合成类别。 |

这些范围是为覆盖粗细颗粒和难易程度设置的沉积投影参数，实测分布需由真实样品确定。生成器在几何投影上叠加灰度渐变、碳膜细纹理、重叠衰减、有限点扩散、计数噪声及读出噪声。图像适合验证掩码、坐标、标定、截边规则与统计代码；真实 TEM 上的识别性能、仪器衬度和化学组成需另行验证。

从项目根目录运行下面的命令，在新目录生成另一张网。uv 按脚本内声明的依赖创建环境，运行无需 GPU 或 SAM 权重。

```bash
uv run scripts/generate_synthetic_tem.py --out data/synthetic/grid_43 --seed 43 --fields 3 --pixels 768 --nm-per-px 16 --density 0.16
```

**输出和验收。** `whole_grid.tif`、`cells/cell_*.tif` 和 `fields/*.tif` 均为带尺度的 16 位灰度图。`grid_locator.png` 标出各完整单孔，`cells/cell_*_locator.png` 在单孔图上标出高倍视野。`scene.json` 保存网格几何、随机种子、密度、各层的物理原点与像素尺寸，以及局部视野所属的 cell_id。默认包括两个膜内视野、一个铜条边缘及一个独立空白对照。用 Supervision 编码局部视野可见部分的逐实例 RLE 并生成编号预览；`instances.coco.json` 的图像根目录为 `fields/`。掩码来自加噪和模糊前的轮廓，保留相交的投影，并标记视野截断和铜条遮挡。`particles.truth.csv` 由 Supervision 写出，每行记录合成类别、实例编号、可见面积和等效圆直径。M0 用参考掩码和表格核对面积、外接框、物理单位换算及零检出视野；M1 将相同局部图送入 SAM，分别检查小颗粒漏检、空白膜误检和铜边误检。M2–M4 的正式质量验收使用独立实图。

## 4. 里程碑、依赖与验收

| 阶段 | 开发工作与交付 | 进入下一阶段的依据 |
| --- | --- | --- |
| M0　导入与量测 | 选首批真实格式；用 Supervision 打通原图、标尺、COCO、CSV 与编号叠加图。可先用已知掩码开发，用带孔洞、非方形像素和裁剪偏移的样例核对。 | COCO 解码后逐像素一致；裁剪回映覆盖正确位置；已知面积与 ECD 换算正确；空白图、缺标尺和重叠实例得到预期输出。 |
| M1　首个批处理版本 | 在一张 A100 上从本地加载 SAM 3.1 multiplex 权重，完成单帧文本、示例框、点提示冒烟测试。贯通目录扫描、自动分割、COCO、量测和预览。 | 一条命令跑过有颗粒、零候选和多实例的视野。COCO 可由 pycocotools 独立读取；每个实例对应一行 CSV 和一个预览编号。逐图报告错误并保留成功结果。 |
| M2　冻结 SAM 的零样本消融 | 按采集批次或载网分出调参与留出视野。两档分辨率分别执行预处理 × 切块的四组配对试验，再按失败类型检验单个算子、接缝合并和提示选择。 | 给出分衬底和粒径段的质量与耗时结果，选择默认配置并记录适用范围。样本不足的条件明确列为待验证。 |
| M3　人工复核与版本重算 | 导出可编辑 COCO 和同坐标底图，在实际选用的标注器中完成一次往返；支持单图补提示、单独重算和按样品汇总。 | 实做一次增加漏检、删除误检、调整边缘；重算后行数、面积、编号和样品分布随修改正确更新。其他视野的 ID 稳定，上一版可追溯。 |
| M4　实验室批量验收 | 在留出批次回放整套流程，记录图像大小、GPU、显存、单图推理与总体耗时。验证中断后续跑以及失败图重试。 | 与人工参考比较质量、粒径分布和研究员修订用时。复跑成功视野不重复计数，中断产生的部分结果有明确状态；达到事先约定的容差后发布首版。 |

### M2 零样本消融实验

**主试验。** 对同一批视野逐图配对。在原生 2K 和 8K 上各跑下表四组，共八种配置。P0 用同一套整图强度映射和必要的模型格式转换。P1 在该映射前加轻度去噪，在映射后加温和 CLAHE；起始试验可用高斯 σ=0.8 px、scikit-image 的 clip_limit=0.015，窗口尺寸按 µm 换算并记录。两个分辨率分别比较四组；若要比较物理尺度相同的滤波效果，σ 同样按 µm 换算。图像级指标和分箱先锁定，再看留出结果。

| 组 | 预处理 | 推理视野 | 回答的问题 |
| --- | --- | --- | --- |
| A | P0 | 整图 | 官方冻结权重加固定文本提示的基线 |
| B | P1 | 整图 | B−A 估计整图上的预处理收益 |
| C | P0 | 重叠切块、回映并去重 | C−A 估计切块工作流的收益和成本 |
| D | P1 | 同 C | D−C 估计切块时的预处理收益；(D−C)−(B−A) 检查两者是否交互 |

固定原图、有效区域、权重、单条文本提示（起点为 `particle`）、分数阈值及每会话对象上限。记录模型缩放后有效粒径、对象上限是否触顶、切块参数、合并规则、耗时和峰值显存。若整图结果受对象数上限截断，单列该条件并以可行的更高上限复验，避免把容量效应全部归于图像缩放。人工补点/修订后的结果单报，主试验只使用自动输出。

**次级对照按误差启动。**

- **输入增强。** 在固定推理方式下比较仅平坦化、仅去噪、仅 CLAHE 和保留下来的组合。评估低衬度召回、碳膜背景误检及面积偏差，保留每一步的参数。
- **切块和合并。** 固定提示、预处理与块宽，比较无重叠切块与重叠切块。复用同一批 KEEP_ALL 候选，以相同阈值分别运行掩码 NMS / NMM × IoU / IoS，再在开发集逐项改变阈值。按跨缝长颗粒、相邻颗粒及孤立小颗粒分别报告重复计数、拆分、误合并与面积偏差。疑难接缝的局部复推另设一组，单报新增耗时与收益。
- **提示。** 冻结其他配置，分别运行预先写好的单条文本，如 `particle` 与描述可见特征的 `dark particle`。同图人工示例框和单实例正负点单设辅助组，预先规定每图提示预算、选例规则和操作时间，记录像素坐标及来源；仅在实际支持对应提示的入口验证。测试真值只参与评分。多提示合并输出应另算一组并去重。

**评分范围。** 现有 2K/8K 完整网孔共用颗粒场景，当前 COCO 真值覆盖高倍局部。先在同一物理 ROI 内评分，对未标注区域采用忽略规则，并预定 ROI 边缘颗粒的纳入规则。整孔评估须先由生成器按两档像素尺寸分别导出原图坐标 RLE 和跨档 particle_id。真值类别用于分层，所有自动候选先按单类颗粒匹配。按模拟种子分开开发与留出数据；实图按载网或采集批次分组，同一网孔所有切块、分辨率和高倍局部同组。

**判定与取舍。** 主指标为 60–100、100–150、150–300 nm 三档小颗粒的实例召回率（以物理真值尺寸预先分箱，边界归入上档，末档含上限）。预先指定按掩码 IoU ≥ 0.5 一对一匹配，并对只占数个像素的实例补报带物理距离容差的中心检出率，以区分“找到了”与“轮廓可量测”。同步报告精确率、空白有效膜每 µm² 误检、跨缝重复/分裂/误合并、匹配颗粒 ECD 相对偏差及完整样品粒径分布偏移。运行时间按每张整孔计，包含预处理、全部切块、合并和导出。按图给出配对差值与分母；有多个独立载网时按载网汇总不确定性。按人工复核分歧预定误差容限，再从达标配置中选总耗时较短者。

## 5. 首版之后的科研分支

| 分支 | 启动所需数据 | 交付与验收 |
| --- | --- | --- |
| 一次颗粒与核壳投影 | 已复核的母颗粒掩码；可辨内边界的局部图和人工参考；另备无可辨内核的对照 | 在母颗粒 ROI 内产生内核候选，逐核提示并映回原图。独立子表关联父 ID，报告内核检出率、对照误检率、核并集投影面积分数偏差。 |
| 气溶胶类别预测 | 与同一颗粒配准的 EDS 谱或元素图、基底背景及批次标签 | 用形貌、原始强度与纹理训练随机森林基线，再评估 XGBoost。按载网或批次独立验证，报告各类别召回、精确率、未知比例；化学标签注明证据来源。 |
| 原位 TEM 追踪 | 同一视野的时间序列、帧间隔、漂移与人工核对的轨迹 | 沿用首版本地 SAM 3.1 后端，增加跨帧传播，输出逐帧掩码、轨迹 ID、粒径随时间变化；检查遮挡、漂移、身份切换和团聚事件。 |
| 厚度、体积与三维形貌 | 已标定的厚度图、适用的 EELS 数据或经几何标定的倾转序列；AFM 等数据按测量目标引入 | 厚度图可按像素物理面积积分体积；倾转序列用 IMOD、TomoPy 或 ASTRA 重建。分别验证尺度、配准和重建误差。单幅常规明场图交付二维投影量。 |

**开工顺序**　先用已生成的多尺度样例和可手算的掩码完成 M0 的 COCO 读写与量测。首批实图放入 `data/raw/` 后，验证真实文件和标定，接通 M1 单卡推理。M1 提供可用的批处理初版，M2–M4 给出它在哪些样品和成像条件下可以用于正式统计。
