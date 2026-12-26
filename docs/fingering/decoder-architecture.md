# Decoder 架构评估

## 结论

指法模型可以复用 Transformer decoder 的模块和训练方式，但不建议直接使用纯因果的 decoder-only LLM。输入谱子在推理前已经完整可见，指法判断经常需要看后续音符、下一和弦和句末回收动作。纯因果掩码会主动丢掉这些信息。

当前代码中的 `ArMotorNet` 已经是一个 decoder 风格基线。它使用双向 BiLSTM 编码整段谱子，再用带历史指法和手部运动状态的因果 GRU 解码。它的旧开发集 TTA 边缘匹配约为 66.9%，低于现有 CRF 集成约 70%，说明因果解码本身没有带来收益。

## 推荐结构

采用两阶段结构更适合当前任务。

1. 使用双向的局部 Transformer 或 Conformer 编码完整谱子。保留音高、时间、和弦切片和手部镜像特征。长曲目使用局部窗口和分层摘要，避免完整的 `T×T` 注意力。
2. 使用因果 Transformer decoder 读取上一指法、和弦内已用手指、手指最近位置和编码器摘要。它输出路径分数，不直接替代并行 CRF。
3. 先由现有 CRF 集成产生少量候选路径，再用 decoder 对候选路径重排。这样可以使用未来上下文，同时保留全局 CRF 约束和稳定的并行推理。

训练目标可写成

```text
L = L_crf + 0.3 L_decoder + 0.1 L_path_consistency + 0.1 L_ergonomic
```

`L_decoder` 使用 teacher forcing 的指法交叉熵，`L_path_consistency` 约束 decoder 对 CRF 候选路径的排序，`L_ergonomic` 复用现有的和弦和跨声部辅助损失。训练时加入 scheduled sampling，降低推理时历史指法错误的累积。

## 推理预算

不建议对整首曲目做大 beam 的逐音符生成。建议保留每个和弦的 top-k 候选，`k=4..8`，只在和弦边界扩展 beam。decoder 只重排候选路径，避免对每个音符重复做全量 cross-attention。这个形式更容易导出 ONNX，也更有机会保持 Mac mini 单次导入低于一分钟。

## 实施顺序

1. 先在现有四模型集成后加入 `k=4` decoder reranker，不改变生产主模型。
2. 在旧域开发集、新语料作品留出集和混合留出集分别调节 decoder 权重。
3. 只有当三个集合都不下降，再考虑把 decoder 分支放入生产清单。

直接把 BiLSTM 或 CRF 替换成 decoder-only 模型暂不推荐。现有实验表明，结构化约束和双向上下文比单纯的自回归能力更关键。
