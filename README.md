# Virtual Scene Translator

虚拟场景翻译器将参考图和中英文指令转成可审阅的构图线稿，并在 UE5 中生成可编辑的 Cube 和 Cylinder 白模。本地模型正由一位游戏关卡策划逐步训练。

Virtual Scene Translator turns reference images and Chinese or English instructions into reviewable composition sketches and editable UE5 blockouts made of cubes and cylinders. A game level designer is gradually training the local model.

图片配合中文或英文要求，提取主要结构、轮廓和空间关系，检查后生成可编辑的 Cube/Cylinder。支持本地分析、用户配置的 Responses API，以及教师或设计者提供的完整场景方案。

本地构图入口先识别 3–8 个语义分组，再贴合实体外轮廓。快速模式通过低纹理、明暗区域和连续长边线拆成最多12个结构区域，隐藏辅助闭合边；平衡与精细沿用原骨架展开。三档复用同一次模型分析，切档缓存分区结果。每个体块区域仍保留最多8点轮廓，纵深与类别继承语义假设。预览可在原图、线稿和体块投影之间切换。

## 源码运行

使用 Python 3.12：

```text
python -m pip install -r requirements.txt
python app.py
```

页面地址为 `http://127.0.0.1:8766`。点击选择图片或 Ctrl+V 粘贴，填写要求，先分析再生成。UE 启用 Python Editor Script Plugin，打开目标关卡，在 Python 控制台运行界面给出的连接命令，点击刷新连接。默认在编辑器视口相机位置生成，跟随水平朝向；不会自动保存关卡。

源码仓库不包含模型、引擎、运行环境或真实图片。本地模式需要另行准备 `.local_ai/` 和 `offline_bundle.json`；资源准备脚本为 `build_offline.py --engine-archive <verified-archive>`，固定模型及来源见第三方说明。可使用已准备的离线资源，或显式配置支持图片的 Responses 地址、模型和 Key。Key 不随源码分发。

## 场景方案与数据流程

```mermaid
flowchart LR
  I[图片与要求] --> A[本地或远端分析]
  A --> S[构图骨架与空间关系]
  S --> G[规则体块展开]
  G --> P[统一场景方案 v1]
  T[教师或设计者完整方案] --> P
  P --> R[人工审阅]
  R --> U[UE 校验与批量生成]
  R --> D[显式导出已审核样本]
```

“场景方案与蒸馏数据”区支持导入、导出方案；确认方案质量与文本脱敏后才能导出样本。教师提供的完整几何直接走现有生成管线，不再按图片切片重算。独立训练工具链输出真实训练记录，并将合并后的完整模型安装到离线包。是否已安装训练模型以包内清单和页面状态为准。

方案仅包含局部坐标、尺度、要求、基本体和假设。训练样本不自动携带原图、API 配置、UE 工程路径、世界坐标或生成回执。图片引用只能是相对数据集路径；自由文本、图像内容及自定义标签仍需要人工审核。

## 模块和接口

- [核心流程](docs/CORE_PIPELINE.md)
- [构图骨架契约](docs/composition_contract.md)
- [构图训练与本地验收](docs/COMPOSITION_TRAINING.md)
- [构图试验结果与质量状态](docs/COMPOSITION_PILOT_RESULT.md)
- [团队训练交付与接收](docs/TEAM_TRAINING.md)
- [统一方案契约](docs/TRANSLATION_PIPELINE.md)
- [模块与 HTTP API](docs/MODULE_API.md)
- [蒸馏样本与审核接口](docs/DISTILLATION_DATA.md)
- [蒸馏规模与验收目标](docs/DISTILLATION_ROADMAP.md)
- [第一批风景训练与发布记录](docs/DISTILLATION_BATCH1_RESULT.md)
- [多人开发约定](docs/DEVELOPMENT.md)
- [第三方许可](THIRD_PARTY_NOTICES.md)
- [提交前脱敏检查](docs/PUBLISHING.md)

分析、图像证据、空间转换、方案契约、样本审核、HTTP、前端和 UE 执行分别维护。旧图片 API 兼容保留；不同后端统一输出方案，下游无需接触后端私有实现。

## 验证与限制

```text
python -m unittest discover -s tests
node --check web/ui.js
node --check web/translation.js
node tests/test_preview_evidence.js
```

测试使用合成图片、数学几何和模拟模型/UE，无需真实推理。图片分析和空间转换默认不设总时间上限；计时仅为估算，超过预计时间会继续处理。模型首输出、输出停滞和连接健康检查仍有独立超时检测。任务失败不自动重试或切换远端，未知 UE 接收状态只查询原任务。

本地相对深度与几何仍是估计，尚未保证图像还原、落地关系或通行性。通过 JSON 校验仅代表契约合法。源码不包含历史截图、衍生场景、实验日志或个人配置。模型属于小样本试验，实际图片数与训练步数见包内安装清单，新图理解能力需要独立验收。构图线稿显示模型预测的图像锚点；体块投影是规则生成结果，旧版蒸馏仍显示投影框。原本地模型保留供比较，更多数据与空间规则依据独立验收逐步补充。

`1.0-batch1`已完成32张图片的真实训练；最初实际图片推理因达到6分钟上限未返回完整方案。`1.0-batch1-unlimited`沿用相同权重，移除默认总时限，尚未重新进行真实图片效果验收。详见[本轮结果](docs/DISTILLATION_BATCH1_RESULT.md)。
