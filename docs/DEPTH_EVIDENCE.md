# 相对深度证据

`depth_evidence` 使用 Depth Anything V2 Small ONNX 预测单图相对逆深度，只提供像素证据，不识别语义、不生成三维、不调用 UE。

## 资源与身份

原始模型来源为 [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)，Small 模型使用 Apache-2.0；该许可不能直接套用到其他模型尺寸。ONNX 来源为 [onnx-community/depth-anything-v2-small](https://huggingface.co/onnx-community/depth-anything-v2-small)。

固定 ONNX revision 为 `4472b7362082ad9968fee890ca0f1e5aca36b93d`，文件名 `depth_anything_v2_small.onnx`，SHA256 为 `afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c`。发布模型时保留预处理配置、manifest、MODEL_CARD 和原许可。资源及模型权重不作为源代码提交内容。

## API

```python
from depth_evidence import analyze_depth

evidence = analyze_depth(image_path, model_root=None,
                         on_progress=None, deadline=None)
relative_depth = evidence['relative_depth']
```

| 字段 | 含义 |
| --- | --- |
| `relative_depth` | float32 `[H,W]`，与 EXIF 校正后的原图对应，范围 0..1；越大越近 |
| `source` | `depth_anything_v2_small` |
| `image_size/input_size` | 原图与模型输入 `[W,H]` |
| `higher_is_nearer/metric` | `True/False` |
| `normalization` | 每图分位数缩放范围；`flat=True` 表示无可用变化 |
| `providers/elapsed_seconds` | 本次 provider 与总耗时，不代表质量 |
| `model_sha256` | 校验后的模型身份 |

默认从本机资源目录查找模型，也可显式传入 `model_root`。缺资源、hash 不符、模型接口不符、非有限输出或过期 deadline 均报错。截止使用绝对 `time.monotonic()`；推理阶段支持 ONNX RunOptions 中止，session 可缓存复用。

## 预处理与限制

RGB、BICUBIC、目标短边配置、保持比例、尺寸对齐 14、除以 255、ImageNet mean/std、NCHW；输出缩放回原图，保持坐标对应。运行使用 ONNX Runtime，无需 PyTorch。

归一化每图独立，因此不同图片相同值不代表相同距离。区域中位数、内部渐变、深度差可辅助前后排序；不能将 `1-depth` 直接换算为米，或把阈值分层直接挤成完整场景。反射、天空、细枝、UI 与遮挡后方可能污染深度，需要语义与结构约束。

回归使用合成数组验证方向、尺寸、有限值、平坦标记、资源拒绝与期限，不依赖用户图片或运行记录。
