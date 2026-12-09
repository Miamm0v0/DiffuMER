# Vibe Hard

模型与任务代码在 [diffumer/](diffumer/)，训练和推理入口在 [scripts2/](scripts2/)，配置在 [configs/](configs/)。实验计划和记录放在 [experiments/](experiments/)。

任务数据准备、评测重合检查、Stage 3 草稿处理和画布追踪工具在 [tools/](tools/)。从根目录调用时使用 `python vibe_hard/tools/<脚本名>.py`。HuBERT 特征提取使用共用的 [extract_audio_features.py](../tools/extract_audio_features.py)。

从 `DiffuMER-local` 根目录运行以下命令。Stage 3 训练和草稿收集示例使用已有的生成模型权重。推理使用配置指定的、包含已训练校验头的权重。

```text
python vibe_hard/scripts2/train.py --config vibe_hard/configs/train_stage3.json --init-from-checkpoint ../../outputs/diffumer/checkpoint-final.pt
python vibe_hard/scripts2/infer.py --config vibe_hard/configs/collect_stage3_drafts.json --checkpoint ../../outputs/diffumer/checkpoint-final.pt
python vibe_hard/scripts2/infer.py --config vibe_hard/configs/infer.yaml
```

配置中的相对路径和示例中的相对权重参数都以配置文件所在目录为基准。数据和运行产物分别位于工作区根目录的 [data/](../data/) 和 [outputs/](../outputs/)。LLaDA-V 源码位于 [third_party/LLaDA-V/](../third_party/LLaDA-V/)。
