
# 人工智能基础作业三：从零实现小型 GPT 与短信分类微调

本实验不依赖外部预训练权重，从零搭建并训练了一个约 62.8 万参数的字符级 GPT 模型：先在 Tiny Shakespeare 上做语言模型预训练，再微调到英文垃圾短信（SMS Spam）二分类任务，并封装了本地推理脚本和简易 Web 接口。

在基础模型之外，仓库还包含三组延伸对照实验：
1. **位置编码与头数对比**：正弦位置编码 vs RoPE，以及 2 / 4 / 8 注意力头。
2. **分词与词嵌入对比**：字符级 vs 混合分词（512 词表），以及随机初始化 vs Word2Vec CBOW 初始化。
3. **预训练消融实验**：在 100% 与 10% 训练数据下，对比“预训练后微调”与“直接随机初始化训练”。

---

## 快速运行

压缩包已附带处理好的数据和训练权重，无需重训即可在 CPU 上直接推理或启动服务。

### 环境配置

实际训练环境为 Windows + Python 3.11.15 + PyTorch 2.7.1 (cu118) + NumPy 2.2.6（GTX 1050 Ti 4GB），绘图使用 Matplotlib 3.11.2。仅跑推理不需要 GPU：

```powershell
python -m pip install torch==2.7.1 numpy==2.2.6 matplotlib

```

> 如需使用 GPU 重新训练，请按 PyTorch 官网命令安装对应 CUDA 版本。

### 命令行推理

分类默认加载 `weights/finetuned.pt`，续写默认加载 `weights/pretrained.pt`（可通过 `--checkpoint` 指定其他权重）：

```powershell
# 短信分类
python infer.py --mode spam --text "Are we meeting tonight?"

# 文本续写
python infer.py --mode generate --prompt "The king" --length 240

```

若测试混合分词模型（需搭配 `token_embedding/tokenizer.json`），使用专用推理脚本：

```powershell
python infer_token_embedding.py --variant mixed_cbow --text "Are we meeting tonight?"
python infer_token_embedding.py --variant mixed_cbow --mode generate --prompt "The king" --length 120

```

### 本地网页与 HTTP 接口

基于 Python 标准库启动本地分类服务（默认 CPU 加载基础微调权重，端口 8765，可用 `--port` 修改）：

```powershell
python serve.py

```

启动后访问 `http://127.0.0.1:8765` 即可在页面测试。接口说明：

* `GET /health`：检查服务状态
* `POST /predict`：传入 `{"text": "..."}` 返回分类结果

---

## 项目结构

```text
.
├── model.py                     # GPT 主干（词表映射、位置编码、因果多头注意力、FFN、生成与存取）
├── prepare_data.py              # 下载清洗数据集并生成固定划分
├── train.py                     # 基础模型预训练与监督微调
├── infer.py                     # 基础模型 CPU 推理（分类 / 续写）
├── serve.py                     # 本地网页与 HTTP 分类接口
├── plot_results.py              # 基础实验训练曲线绘图
├── verify_inference.py          # 核对 CPU 重载预测与 HTTP 接口一致性
│
├── run_improvements.py          # 实验一：RoPE 与注意力头数对比训练
├── plot_improvements.py         # 实验一绘图（虚线训练集、实线验证集）
├── verify_improvements.py       # 实验一校验（RoPE 性质、数据哈希、CPU 重载）
│
├── token_embedding_experiment.py # 实验二：混合分词、CBOW 与 GPT 训练
├── infer_token_embedding.py     # 实验二推理脚本
├── plot_token_embedding.py      # 实验二绘图
├── verify_token_embedding.py    # 实验二校验（词表、无损编码、权重对照、CPU 重载）
│
├── pretrain_ablation.py         # 实验三：100% / 10% 预训练消融实验
├── plot_pretrain_ablation.py    # 实验三绘图（输出 figures/pretrain_ablation_finetune.png）
├── verify_pretrain_ablation.py  # 实验三校验（子集无泄漏、初始权重一致、CPU 重载）
│
├── data/                        # 原始数据、固定划分与统计信息
├── weights/                     # 基础模型权重（initial.pt / pretrained.pt / finetuned.pt）
├── results/                     # 基础实验日志、指标、测试集预测、生成样例与部署校验记录
├── figures/                     # 全部实验曲线图
├── improvements/                # 实验一配置、权重与结果（rope_h2 / rope_h4 / rope_h8）
├── token_embedding/             # 实验二词表、CBOW 向量、权重与结果
└── pretrain_ablation/           # 实验三 10% 子集、权重与结果

```

---

## 实验配置与数据处理

* **基础网络结构**：3 层 Transformer 解码器，隐藏维度 128，4 个注意力头，FFN 维度 512，ReLU 激活，Post-LN，正弦余弦位置编码，上下文长度 192，Dropout 0.1，词表大小 130，总参数量 **628,226**。
* **优化超参数**：统一使用 Adam（`weight_decay=0`，`batch_size=32`）；预训练学习率 `1e-3`（1,800 步，种子 42），微调学习率 `3e-4`（20 轮，种子 43）。
* **预训练数据（Tiny Shakespeare）**：按原文顺序按 90% / 5% / 5% 切分。训练每步随机采样 32 段 192 字符；训练曲线固定在前 49,152 字符上统计，验证与测试按不超过 192 字符分段评估全量文本。
* **微调数据（SMS Spam）**：短信经 Unicode NFKD 规范化、转 ASCII 并合并空白（保留大小写），按模型可见的前 176 字符去重，从 5,574 条精简为 5,158 条；按种子 2026 分层划分为训练 4,125 / 验证 516 / 测试 517 条（确保各集输入无完全重复）。
* **微调方式**：构造提示 `Message: <短信正文>\nLabel:`，目标为字符 `0` 或 `1`，仅在答案位计算交叉熵损失，输出层仍保留完整 130 词表。推理时比较 `0`/`1` 的 logit（测试集全词表直接 argmax 也全部落在合法类别字符上）。
* **选型与验证原则**：所有实验均按验证集损失最低的 checkpoint 在测试集上做一次性评估，未依据测试集调参；微调曲线为便于观察后期收敛从第 1 轮起画（第 0 轮初始损失记录在 `finetune_history.json`）。所有模型均已通过脚本核对 CPU 重载预测，与训练结束时的 517 条测试预测完全一致。

---

## 实验结果

### 1. 基础模型（Sinusoidal + 4 头）

* **预训练（1,800 步）**：最优权重在第 1,800 步，测试集损失 **1.8156**，字符准确率 **46.34%**。生成文本样例保存在 `results/generation_samples.json`。
* **短信微调（20 轮，选第 10 轮）**：训练集准确率 99.44%，验证集准确率 98.45%；测试集（517 条）准确率 **98.45%**，垃圾短信精确率 **95.24%**，召回率 **92.31%**，F1 **0.9375**。
* **部署核对**：通过本地 HTTP 服务实测 6 条固定样例（含 1 条模型实际误判），接口输出与直接推理完全一致，详见 `results/deployment_check.json`。

### 2. 位置编码与注意力头数对比

保持隐藏维度（128）、参数量（628,226）、数据划分、随机种子及训练步数不变，仅替换位置编码为 RoPE 并调整注意力头数：

| 配置 | 预训练测试损失 | 字符准确率 | 短信测试准确率 | 垃圾短信 F1 | 微调验证损失 |
| --- | --- | --- | --- | --- | --- |
| `sinusoidal_h4`（基准） | 1.8156 | 46.34% | 98.45% | 0.9375 | 0.0580 |
| `rope_h4` | 1.7057 | 50.29% | 98.84% | 0.9531 | 0.0448 |
| `rope_h2` | 1.7038 | 50.00% | 99.03% | 0.9606 | 0.0605 |
| `rope_h8` | 1.7039 | 50.29% | 98.45% | 0.9403 | **0.0415** |

RoPE 相比正弦位置编码显著降低了预训练测试损失并提升了微调表现；按验证集损失选型时 `rope_h8` 最低（单种子实验且未测超长上下文，不外推长文本泛化结论）。如需在代码中加载对应权重，可调用 `load_model("improvements/rope_h4/weights/finetuned.pt", "cpu")`（按需替换目录名）。

### 3. 分词方式与词嵌入初始化对比

固定主干为 RoPE + 4 头 + 128 维 + 3 层 + 192 token 上下文。混合分词在原 130 个字符基础上，仅从 `lm_train.txt` 统计高频词补充 382 个完整单词组成 512 词表（词表外单词退回逐字符切分，无 `<UNK>` 且完全可逆），使预训练语料从 1,003,854 字符压缩至 721,635 token（减少 28.11%），模型参数量变为 726,400。短信同样先截断前 176 字符再分词。

CBOW 组仅在预训练训练集上训练 128 维词向量（窗口 ±2，完整 Softmax，5 轮，Adam `lr=1e-3`，`batch_size=512`，种子 44），缩放至标准差 0.02 后初始化 GPT 嵌入矩阵并在后续阶段继续微调；两组混合分词模型其余初始权重完全一致。

| 配置 | 选中轮次 | 验证损失 | 测试准确率 | 垃圾精确率 | 垃圾召回率 | 垃圾 F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 字符级 + 随机初始化 | 13 | 0.0448 | 98.84% | 96.83% | 93.85% | 0.9531 |
| 混合分词 + 随机初始化 | 6 | 0.0527 | 99.23% | 95.52% | 98.46% | 0.9697 |
| 混合分词 + CBOW 初始化 | 5 | 0.0505 | **99.61%** | **97.01%** | **100.00%** | **0.9848** |

混合分词 + CBOW 组在 517 条测试短信中仅误判 2 条正常短信、零漏判垃圾短信，且微调收敛轮次明显提前。（注：字符级与混合分词的预训练 token 粒度不同，预训练损失不直接跨词表对比。）

### 4. 预训练必要性消融（100% vs 10% 训练数据）

固定字符级 RoPE 4 头主干（628,226 参数），对比从预训练权重（`improvements/rope_h4/weights/pretrained.pt`）与同源随机权重（`initial.pt`）出发，在全量训练集（4,125 条，20 轮）和 10% 分层子集（412 条：361 正常 + 51 垃圾，50 轮）上的微调效果：

| 配置 | 训练样本数 | 选中轮次 | 验证损失 | 验证准确率 | 测试准确率 | 垃圾精确率 | 垃圾召回率 | 垃圾 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 预训练 + 微调（100%） | 4,125 | 13 | 0.0448 | 98.84% | 98.84% | 96.83% | 93.85% | 0.9531 |
| 随机初始化（100%） | 4,125 | 10 | 0.0658 | 98.45% | 98.84% | 92.75% | 98.46% | 0.9552 |
| 预训练 + 微调（10%） | 412 | 29 | 0.0868 | 97.87% | **99.03%** | 95.45% | 96.92% | **0.9618** |
| 随机初始化（10%） | 412 | 28 | 0.1399 | 96.90% | 97.29% | 91.80% | 86.15% | 0.8889 |

在 100% 数据下随机初始化也能达到相近分数，但数据缩减到 10% 后，预训练模型在测试 F1 上领先随机初始化 7.29 个百分点，体现出明显的少样本优势。

---

## 复现实验

重训会覆盖已有权重或跳过已完成阶段；如需彻底从头跑，建议先备份当前项目目录，并删除对应实验结果子目录。不同硬件与软件版本下浮点误差和采样序列可能略有差异。

```powershell
# 1. 基础实验（train.py 也支持 --stage pretrain / finetune 分步运行）
python prepare_data.py
python train.py --stage all
python plot_results.py
python verify_inference.py

# 2. 位置编码与注意力头数对比（--variant 支持 all / rope_h2 / rope_h4 / rope_h8）
python run_improvements.py --variant all
python plot_improvements.py
python verify_improvements.py

# 3. 分词与词嵌入对比
python token_embedding_experiment.py
python verify_token_embedding.py
python plot_token_embedding.py

# 4. 预训练消融实验
python pretrain_ablation.py
python verify_pretrain_ablation.py
python plot_pretrain_ablation.py

```

---

## 参考资料与数据来源

1. 周志强课程讲义：《基于Transformer的大语言模型技术（一）》《神经网络与深度学习》
2. [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)：参考预训练与微调流程设计
3. [karpathy/ng-video-lecture (`gpt.py`)](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py)：参考字符级 GPT 与因果注意力代码组织（位置编码、ReLU 及 Post-LN 按课程讲义自行实现）
4. Mikolov et al. (2013), *Efficient Estimation of Word Representations in Vector Space*, https://arxiv.org/abs/1301.3781
5. **Tiny Shakespeare**：[input.txt](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)（SHA-256: `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`）
6. **SMS Spam Collection**：Almeida T & Hidalgo J, UCI Machine Learning Repository (2011), CC BY 4.0（[DOI](https://doi.org/10.24432/C5CC84) / [下载页](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)，原始压缩包 SHA-256: `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3`，原始说明见 `data/sms_readme.txt`）

