# Training：Baseline、Prompting 与 LoRA 联合搜索

入口是 [notebooks/experiment.ipynb](notebooks/experiment.ipynb)，只有四部分：**数据准备 → Baseline → Prompting → LoRA 训练**。中文注释，点击全部运行会真正生成答案、训练并搜索，不会把已有成绩当成新结果。没有原两轮 LoRA 对照。

训练会更新 LoRA 参数；评测只生成答案并与参考答案比较，不更新参数。验证集用于选参数，测试集用于最终比较。EM 是归一化后的完全匹配率，F1 衡量答案词的重合程度，均报告为 0–100。

## 从头运行

**Colab：** [打开实验 Notebook](https://colab.research.google.com/github/oscarwyx/LLM-generalization/blob/main/training/notebooks/experiment.ipynb)，选择 GPU，再按顺序运行。第一格下载团队代码并安装依赖；保留 Colab 已有的 CUDA PyTorch。若运行时装包后要求重启，请重启后将 `INSTALL_DEPS=False`。完整搜索可能超出一次免费会话；可先挂载 Drive，将 `OUTPUT_ROOT` 改为 Drive 中的结果目录。

**本地：** 使用 Python 3.12 和可用的 NVIDIA CUDA PyTorch。在仓库根目录执行：

```bash
python -m pip install -r training/requirements.txt
python -m pip install notebook
jupyter notebook training/notebooks/experiment.ipynb
```

也可在 `training/` 目录运行同一流程：

```bash
python -m pip install -e .
python -m genqa run
```

这个命令运行的是联合搜索，输出写入新建的 `runs/joint_时间戳/`。重新绘制某次新运行的图表可用 `python -m genqa report --run-dir runs/实际目录名`，不再读取旧两轮报告。

原实验使用 PyTorch 2.7.1+cu128、Transformers 4.53.3。若尚未安装 CUDA 版 PyTorch，可按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)配置后再运行。Notebook 会先做 GPU 计算检查。已有模型或原料缓存可设置 `QA_MODEL_DIR`、`QA_RAW_DIR`，不依赖作者电脑的目录。

| 部分 | 实际做什么 |
|---|---|
| 数据准备 | 从公开原料重建 MRQA SQuAD 1.1；去重、近重复清理、文章隔离；固定 2048 条训练、256 条验证、900 条测试，并核对题目和提示词哈希 |
| Baseline | Qwen3-0.6B + 原指令，重新评 train / validation / test；不更新权重 |
| Prompting | 同一底座 + 短答案指令 + 3 条训练集示例，重新评三个集合；不更新权重 |
| LoRA | 训练 12 条轨迹，评估 48 个验证检查点；验证集选优后直接使用该检查点，评 train / test 并导出权重 |

每次创建 `training/runs/joint_时间戳/`，保存数据、逐题预测、训练日志、搜索记录、分数、两张图和 `best_adapter.zip`。已有结果不会被自动复用；失败时保留未完成目录，不把它当成完成结果。不提供从中断的优化器状态续训的功能。

## 联合搜索的版本和预算

底座固定为 `Qwen/Qwen3-0.6B`，revision 为 `c1899de289a04d12100db370d81485cdf75e47ca`。搜索配置在 [configs/joint_search.json](configs/joint_search.json)，训练实现来自产生已发布最佳 adapter 的真实运行：[src/genqa/hpo.py](src/genqa/hpo.py)。

- 学习率：`5e-5 / 1e-4 / 2e-4 / 4e-4`。
- 有效 batch：`8 / 16 / 32`；micro batch 固定为 `4`。
- 预算：完整两轮的 `1/8、1/4、1/2、1`；实际为 `111058 / 227916 / 469940 / 939880` input tokens。
- LoRA：`r=8`、`alpha=16`、`dropout=0.05`；固定 seed `17`。
- 学习率按成功处理的 token 进度做 10% warmup + cosine，调度终点固定为完整两轮。

4 个学习率 × 3 个 batch 是 **12 条独立初始化的轨迹**；每条的 4 个预算点是同一轨迹的中间检查点，共 48 个验证候选。每条完整轨迹为 **939,880 tokens**，整个搜索合计 **11,278,560 tokens**，不是整个搜索只花 939,880。这里计非 padding 的 prompt+answer+EOS，重复读到的样本重复计数；评测、padding 和重计算不计入这个训练 token 数。

先按验证 F1、EM、较低 token 成本和较短训练时间选优，保存选择后再测试。当前最优只代表这一组 48 个候选、一个 seed；重新运行可能产生小偏差，也可能选到不同组合。Notebook 不强迫新结果等于旧结果。

## 已完成的真实结果

来源：`20261126T223810_168521Z`。最佳组合为 **939,880 tokens、学习率 4e-4、有效 batch 8、seed 17**，对应 512 次参数更新。

| 方法 | Test EM (%) | Test F1 (%) |
|---|---:|---:|
| Baseline | 22.11 | 44.53 |
| Prompting | 24.44 | 49.17 |
| LoRA 联合搜索赢家 | 78.44 | 87.08 |

赢家验证集 EM=74.22、F1=86.22。原运行没有另测赢家的训练集生成 EM/F1；新 Notebook 在未来重跑时增加这项诊断，不用其他模型的分数补齐。

![三种方法测试结果](records/method_comparison.png)

![预算、学习率和 batch 的验证结果](records/search_curves.png)

完整数值与来源在 [records/joint_search_20261126.json](records/joint_search_20261126.json)；[原始记录 ZIP](records/joint_search_20261126_evidence.zip)包含逐题预测、48 个检查点记录、训练日志和选优记录，不包含 48 份模型权重。ZIP 中的原机器绝对路径只是历史记录，不是运行依赖。保存的 Notebook 输出为空，避免把历史分数误认为读者刚跑出来的结果。

## 直接使用现成最佳权重

已发布权重仍在 [published/search_winner/adapter](published/search_winner/adapter)，本次代码整理不替换它，也不改变 `genqa.pretrained` 的加载接口。仓库根目录下运行：

```python
from pathlib import Path
import sys
training = Path("training").resolve()
sys.path.insert(0, str(training / "src"))
from genqa.pretrained import load_published_model

bundle = load_published_model(training, published_dir="published/search_winner")
print(bundle["artifact_id"])  # 应以 search_winner:73096602099a 开头。
model, tokenizer = bundle["model"], bundle["tokenizer"]
```

上面只加载底座和 adapter，不训练。需要重新评已有权重的测试集时：

```bash
cd training
python -m pip install -e .
python -m genqa pretrained --published-dir published/search_winner --split test
```

**新训练的输出只写入新的 `runs/` 目录，不写入 `published/`。** Generalization、Inference、Tiny Transformer 和根目录 Demo 均不在这次更新范围内。

## 当前入口与兼容文件

当前训练使用上面的 Notebook 或 `python -m genqa run`，当前已完成结果只看 `records/`。原固定参数的两轮训练流程及其报告入口已经被联合搜索流程替换，不能再从默认入口误启动旧方案。

`published/` 是同学正在使用的冻结发布包，所有文件及路径保持原样。尤其是 `published/seed17_epoch2/reference/`：现有加载器会核对这些文件的哈希，现有 Demo 也会读取其中一些文件，因此它们属于必须保留的兼容依赖，**不代表本次联合搜索结果**。不要删除、覆盖或把新的成绩写入这些旧文件。旧发布目录不会参与新训练或新结果的生成。
