使用**语义向量检索（Dense Retrieval）**是目前 RAG 系统的标配方案。它的核心逻辑是将文本转换成高维向量，通过计算“向量距离”（如余弦相似度）来寻找语义最接近的内容。

以下是实现这一过程的详细步骤和代码框架：

---

### 1. 核心技术栈
*   **模型库**：`sentence-transformers`（最流行的文本向量化工具）。
*   **向量数据库/索引**：`FAISS`（由 Facebook 开发，极速处理百万级数据的检索）。
*   **基础库**：`numpy`, `pandas`, `tqdm`。

### 2. 准备工作：构建知识库（Knowledge Base）
在 FEVER 任务中，你需要准备一份“维基百科句子库”。
*   **数据来源**：通常是 FEVER 官方提供的 `wiki_001.jsonl` 等文件。
*   **处理建议**：如果数据量太大（500万条），建议先抽取前 10w 条或者只抽取与你测试集相关的词条进行实验，否则全库向量化可能需要几个小时。

### 3. 详细实现步骤

#### 第一步：安装依赖
```bash
pip install sentence-transformers faiss-cpu tqdm
```

#### 第二步：加载模型与向量化（Encoding）
我们要选择一个高质量的 Embedding 模型。对于英文任务，`all-MiniLM-L6-v2` 兼顾速度和效果；如果追求极致效果，可用 `all-mpnet-base-v2`。

```python
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
from tqdm import tqdm

# 1. 加载预训练模型
model = SentenceTransformer('all-MiniLM-L6-v2') 

# 2. 准备你的知识库（这里模拟从 Wiki 文档中读入句子）
# wiki_sentences = ["句子1", "句子2", ...]
wiki_sentences = []
with open('fever_wiki_sentences.txt', 'r', encoding='utf-8') as f:
    for line in f:
        wiki_sentences.append(line.strip())

# 3. 将知识库转化为向量（这个过程最耗时）
print("正在生成知识库向量...")
sentence_embeddings = model.encode(wiki_sentences, show_progress_bar=True, convert_to_numpy=True)

# 4. 构建 FAISS 索引
dimension = sentence_embeddings.shape[1]  # 获取向量维度
index = faiss.IndexFlatIP(dimension)      # 使用内积（与余弦相似度正相关）
# 归一化向量（为了计算余弦相似度）
faiss.normalize_L2(sentence_embeddings)
index.add(sentence_embeddings)            # 将向量添加到索引中
```

#### 第三步：执行检索（Retrieval）
当有一个 Claim 进来时，将其转化为向量，并在 FAISS 中搜索。

```python
def retrieve_evidence(claim, top_k=5):
    # 1. 将 Claim 向量化
    claim_embedding = model.encode([claim], convert_to_numpy=True)
    faiss.normalize_L2(claim_embedding)
    
    # 2. 在索引中搜索最相似的 top_k 个句子
    distances, indices = index.search(claim_embedding, top_k)
    
    # 3. 返回对应的文本内容
    results = [wiki_sentences[i] for i in indices[0]]
    return results

# 测试
my_claim = "The Boston Celtics play their home games at TD Garden."
evidences = retrieve_evidence(my_claim, top_k=3)
print(f"检索到的证据：\n{evidences}")
```

#### 第四步：整合 RAG 流程（Feeding to LLM）
将检索到的证据塞进 Prompt 喂给大模型（如 Qwen 或 DeepSeek）。

```python
import openai # 假设你使用 API 调用

def verify_claim(claim):
    # 1. 检索证据
    evidences = retrieve_evidence(claim, top_k=3)
    evidence_text = "\n".join([f"- {e}" for e in evidences])
    
    # 2. 构造 Prompt
    prompt = f"""You are a fact-checking assistant. Based on the provided evidence, determine if the claim is SUPPORTS, REFUTES, or NOT_ENOUGH_INFO.

Evidence:
{evidence_text}

Claim: {claim}

Response (Only the label and a brief explanation):"""

    # 3. 调用大模型 (示例代码)
    # response = client.chat.completions.create(model="qwen-plus", messages=[{"role": "user", "content": prompt}])
    # return response.choices[0].message.content
    print(f"--- 发送给模型的 Prompt ---\n{prompt}")

verify_claim(my_claim)
```

---

### 4. 为什么这个方法比 BM25 先进？

1.  **处理语义分歧**：如果 Claim 是 "The Celtics **venue** is TD Garden"，而证据写的是 "The Celtics **stadium** is TD Garden"，BM25 可能会因为 venue 和 stadium 词不匹配而搜不到，但语义向量检索能识别出它们是同一个意思。
2.  **抗干扰能力**：向量模型能捕捉到句子的整体意图，而不仅仅是堆砌关键词。

### 5. 给作业加分的几个小技巧：

*   **向量持久化**：向量化 10 万条数据可能需要几分钟，你可以用 `faiss.write_index(index, "wiki.index")` 把索引存在硬盘里，下次运行直接加载，不用重复计算。
*   **混合检索 (Hybrid Search)**：在你的作业报告中提到：你同时用了 BM25（找专有名词：如 Boston Celtics）和向量检索（找语义），然后将结果合并。这是目前最强的 RAG 策略。
*   **阈值过滤**：在 `index.search` 返回的 `distances` 中，如果距离太远（比如相似度低于 0.3），你可以判断为 `NOT_ENOUGH_INFO`。

### 6. 常见坑点提醒：
*   **内存溢出 (OOM)**：如果你把 500 万条维基百科全部加载到内存里做向量化，普通的电脑内存会爆。**建议：** 只处理 FEVER 数据集里涉及到的那几万个 Wikipedia 页面。
*   **模型版本**：确保 `all-MiniLM-L6-v2` 能够下载成功，如果网络受限，可以提前从 HuggingFace 镜像站下载到本地。

这个流程已经非常接近工业界真实的 RAG 实现。你可以先在小规模数据上跑通，再慢慢扩大知识库规模。