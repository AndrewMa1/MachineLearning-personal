## 项目计划：基于 DistilBERT 的菜系预测

### 1. 任务目标
- 构建一个可根据菜品食材列表预测菜系类别的多分类模型。
- 训练数据来源 `data/train.json`，测试数据来源 `data/test.json`，最终需输出 `submission.csv`（列：`id`,`cuisine`）。
- 目标模型：`distilbert/distilbert-base-uncased`，损失函数使用交叉熵。

### 2. 数据理解与分析
- 解析 JSON，统计 20 类菜系的样本量与类别不均衡程度。
- 检查食材数量分布、常见/罕见食材、字符串清洗需求（大小写、特殊符号、重复项）。
- 记录缺失及异常情况，制定清洗策略。

### 3. 环境与依赖
- Python ≥ 3.9，安装 `torch`, `transformers`, `datasets`, `pandas`, `numpy`, `scikit-learn`, `accelerate`, `evaluate`, `tqdm`.
- 配置 GPU（若可用）并设置随机种子确保可复现性。
- 维护 `requirements.txt`，并在 README 中说明安装方式（`pip install -r requirements.txt`）。

### 4. 数据预处理流程
1. 读取 `train.json`、`test.json`，构造 DataFrame。
2. 对 `ingredients`：
   - 去除前后空格、统一转小写、替换特殊字符。
   - 删除重复食材，按字典序排序以弱化顺序噪声。
   - 将列表合并为以分隔符连接的长文本（示例：`"ingredient_1 [SEP] ingredient_2 ..."`) 以适配 BERT 分词。
3. 构建标签映射：`cuisine` ↔ `id`，保存至磁盘方便后续推理。
4. 划分训练/验证集：例如 stratified 0.8/0.2，或使用 K 折交叉验证（推荐 5 折）。

### 5. 特征表示与数据管道
- 使用 Hugging Face `AutoTokenizer` (`distilbert-base-uncased`) 对食材文本进行分词，最大长度根据统计设置（如 256）。
- 构建 `Dataset` / `DataLoader`：
  - 批次内动态 padding；
  - 处理 `attention_mask`；
  - 混洗训练数据，保留验证集顺序。

### 6. 模型搭建
- 载入 `AutoModelForSequenceClassification`，`num_labels=20`，`problem_type="single_label_classification"`。
- 启用 `torch.nn.CrossEntropyLoss`（模型内部已包含），若类别严重不平衡，可传入 class weights。
- 训练关键超参（初始建议）：
  - batch size 16（视显存调整）
  - learning rate 2e-5，带线性 warmup（10% steps）
  - weight decay 0.01，梯度裁剪 1.0
  - 训练 3–5 epochs，使用 `AdamW`
  - 提供混合精度（fp16/bf16）可选项
- 记录与保存最佳 checkpoint（依据验证集宏平均 F1 或准确率）。

### 7. 训练与验证步骤
1. 初始化 `Trainer`（或自定义训练循环）：
   - 指定 `compute_metrics`（准确率 + macro F1 + confusion matrix 统计）。
   - 设定 `evaluation_strategy="epoch"` 或基于 step。
   - 开启 `load_best_model_at_end=True`。
2. 若采用 K 折：
   - 循环折次，保存每折指标；
   - 可进行折外推理并平均 logits。
3. 记录训练日志（loss、lr、eval metrics）并持久化到 `logs/`。

### 8. 模型评估与误差分析
- 输出混淆矩阵、分类报告，查看容易混淆的菜系组合。
- 检查误差样例：列出验证集中预测错误的 top-k 食材列表，用于改进清洗或模型。
- 若验证表现不佳，尝试：
  - 增加数据增强（随机删除/替换食材）。
  - 引入加权损失或 focal loss。
  - 使用多模型集成（不同随机种子或模型变体）。

### 9. 推理与提交
1. 使用最佳模型对 `test.json` 进行同样的清洗与分词。
2. 推理输出 logits → softmax → 取 argmax 生成菜系预测。
3. 将结果与 `id` 组装为 DataFrame，保存 `submission.csv`（确保列顺序与大小写正确）。
4. 检查文件编码（UTF-8）和行数（应与测试集条数一致）。


### 11. 后续扩展方向
- 引入多模态或外部知识（如国家/地区食材统计）。
- 尝试更大模型（RoBERTa, DeBERTa）或轻量蒸馏版以提升精度/速度。
- 将食材结构视作集合/图，尝试图神经网络或 set transformer。
- 研发可解释性分析（SHAP、attention 可视化）帮助理解预测依据。

### 12. 当前实现与命令速览
1. **数据清洗**：`python src/preprocess.py`，输出位于 `processed/`（含 5 折划分与标签映射）。
2. **特征分词**：`python src/prepare_tokenized_datasets.py --num-proc 4`，将 DistilBERT 分词结果保存至 `processed/tokenized/`，并生成每折 `DatasetDict`。
3. **模型训练**：`python src/train.py --fold-ids 0 1 2 3 4 --output-dir model/distilbert --per-device-train-batch-size 16 --per-device-eval-batch-size 32`（如显存有限可调低 batch，macOS/CPU 不要加 `--fp16`）。脚本默认超参：学习率 2e-5、权重衰减 0.01、warmup 10%、训练 4 epochs，并根据宏平均 F1 保存最佳 checkpoint。
4. **模型评估**：`python src/evaluate.py --fold-ids 0 1 2 3 4 --model-root model/distilbert --output-dir analysis`，自动加载各折最优权重，输出整体指标、混淆矩阵、分类报告及误差样例（CSV/TXT）。
5. **依赖安装**：`pip install -r requirements.txt`，如需 GPU/MPS 训练请额外安装与本机匹配的 `torch`。

> 提示：`src/train.py` 支持一次传入多个 `--fold-ids` 顺序训练；如需快速调试，可使用 `--max-steps 50` 或较小 batch。训练中会自动在 `model/distilbert/fold_k/` 下保存权重与 `eval_fold_k_metrics.json`。

