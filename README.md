# FEVER 事实校验统一流水线（任务一 + 任务二 + 任务三）

本仓库使用一个脚本完成统一实验：

- `factcheck_pipeline.py`

支持内容：

- 任务一（Baseline）：`Claim -> LLM -> Label`
- 任务二（双模式）  
  - `oracle`（主模式）：每条样本直接注入 gold evidence  
  - `retrieval`：只在“本次样本对应的标准答案页面句子”中做检索
- 任务三（CoT）  
  - `task3_cot`：仅 Claim 输入，按 PDF 要求做 step-by-step 推理
- 冻结统一评测集（默认 `eval_v1_50`）
- 统一输出指标与对比报告（Accuracy / Precision / Recall / F1 + 幻觉率）

任务目标说明：

- 任务二重点评估“证据输入增益”（oracle/retrieval）。
- 任务三重点评估“逐步推理能力”（CoT，Claim-only）。

## 1. 目录与数据放置

## 正式实验数据（真实数据）

建议按下面路径放置：

- `data/raw/fever/fever_dev.jsonl`
- `data/raw/wiki/`（FEVER wiki dump 目录，目录下是若干 `*.jsonl`）

示例：

```text
data/
  raw/
    fever/
      fever_dev.jsonl
    wiki/
      wiki-001.jsonl
      wiki-002.jsonl
      ...
```

## `tmp_test/` 说明

- `tmp_test/` 下文件是本地冒烟测试用的**假样本/小样本**。
- 不用于正式实验结果，不建议写入最终作业报告。

## 2. 依赖安装

```bash
pip install -r requirements.txt
```

## 3. Qwen API 环境变量

推荐在项目根目录放一个 `.env` 文件（脚本默认自动读取）：

```bash
QWEN_API_KEY=YOUR_KEY_HERE
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen-plus
```

你也可以在 Mac/Linux 终端里临时设置环境变量：

```bash
export QWEN_API_KEY="YOUR_KEY_HERE"
export QWEN_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export QWEN_MODEL="qwen-plus"
```

## 4. 运行方式

## A) 任务一 + 任务二 + 任务三一起跑（推荐）

```bash
python ./factcheck_pipeline.py --fever-data data/raw/fever/fever_dev.jsonl --wiki-dump data/raw/wiki --eval-set data/eval/eval_v1_50.jsonl --corpus-version v1 --sample-size 50 --top-k 5 --run all --task2-mode both --task3-mode cot
```

## B) 只跑任务一

```bash
python ./factcheck_pipeline.py --fever-data data/raw/fever/fever_dev.jsonl --eval-set data/eval/eval_v1_50.jsonl --sample-size 50 --run baseline
```

## C) 只跑任务二 Oracle（主模式）

```bash
python ./factcheck_pipeline.py --fever-data data/raw/fever/fever_dev.jsonl --wiki-dump data/raw/wiki --eval-set data/eval/eval_v1_50.jsonl --corpus-version v1 --sample-size 50 --run task2 --task2-mode oracle
```

## D) 只跑任务二 Retrieval（仅证据页子集）

```bash
python ./factcheck_pipeline.py --fever-data data/raw/fever/fever_dev.jsonl --wiki-dump data/raw/wiki --eval-set data/eval/eval_v1_50.jsonl --corpus-version v1 --sample-size 50 --top-k 5 --run task2 --task2-mode retrieval
```

## E) 只跑任务三 CoT（仅 Claim）

```bash
python ./factcheck_pipeline.py --fever-data data/raw/fever/fever_dev.jsonl --eval-set data/eval/eval_v1_50.jsonl --sample-size 50 --run task3 --task3-mode cot
```

## 5. 关键参数

- `--run baseline|task2|task3|rag|both|all`
  - `rag` 作为 `task2` 的兼容别名
  - `both` = baseline + task2
  - `all` = baseline + task2 + task3
- `--env-file`：指定 dotenv 文件路径（默认 `.env`）
- `--task2-mode oracle|retrieval|both`
- `--oracle-max-evidence`：Oracle 模式每条 claim 最多注入几条 gold 证据（默认 5）
- `--task3-mode cot`：任务三模式（当前只支持 cot）
- `--verbose`：控制台输出逐条明细
- `--dry-run`：不调用外部 API，使用内部模拟输出
- `--force-rebuild-eval`
- `--force-rebuild-corpus`
- `--force-rebuild-index`

说明：

- 当前 retrieval 语料固定为“仅证据页子集”；`--distractor-ratio` 已不再生效（保留参数仅兼容）。

## 6. 输出文件

- 冻结评测集  
  - `data/eval/eval_v1_50.jsonl`
- 任务二语料与索引  
  - `data/corpus/corpus_v1_sentences.jsonl`
  - `data/corpus/oracle_evidence_v1_50.jsonl`
  - `artifacts/index/faiss_corpus_v1.index`
  - `artifacts/index/faiss_corpus_v1.meta.json`
- 预测结果  
  - `results/pred_baseline_v1_50.jsonl`
  - `results/pred_oracle_v1_50.jsonl`
  - `results/pred_retrieval_v1_50.jsonl`
  - `results/pred_task3_cot_v1_50.jsonl`
- 评测与报告  
  - `results/metrics_v1_50.json`
  - `results/hallucination_v1_50.json`
  - `results/compare_task1_task2_task3_v1_50.md`
- 日志  
  - `logs/run_YYYYMMDD_HHMMSS.log`
