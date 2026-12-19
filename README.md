# ProtoNet 与选择性测试时增强

本项目基于 [Prototypical Networks for Few-shot Learning](http://papers.nips.cc/paper/6996-prototypical-networks-for-few-shot-learning.pdf)，实现了基于预测熵的选择性测试时增强，支持 Omniglot 5-way 和 20-way 少样本分类评估。

每个 Episode 中，模型按预测熵选出前 20% 的查询图像。对这些图像，模型将原图与上下左右各平移 1 像素后的四张图分别分类，再取类别概率的平均值。其余图像保留原始预测。

如果使用本代码，请引用原论文：

```
@inproceedings{snell2017prototypical,
  title={Prototypical Networks for Few-shot Learning},
  author={Snell, Jake and Swersky, Kevin and Zemel, Richard},
  booktitle={Advances in Neural Information Processing Systems},
  year={2017}
 }
```

## 训练原型网络

### 安装依赖

- 原始代码已在 Ubuntu 16.04、Python 3.6 和 PyTorch 0.4 环境中测试。
- 安装 [PyTorch 和 torchvision](http://pytorch.org/)。
- 运行 `pip install git+https://github.com/pytorch/tnt.git@master` 安装 [torchnet](https://github.com/pytorch/tnt)。
- 运行 `python setup.py install` 或 `python setup.py develop` 安装 `protonets` 包。

### 准备 Omniglot 数据集

- 运行 `sh download_omniglot.sh`。

### 训练模型

- 运行 `python scripts/train/few_shot/run_train.py`，训练结果默认保存到 `results`。
  - 可通过 `--log.exp_dir EXP_DIR` 指定其他输出目录。
  - 使用 GPU 时可传入 `--data.cuda`。
  - 使用 `--train.seed SEED` 设置独立且可复现的训练随机种子。
- 运行 `python scripts/train/few_shot/run_trainval.py` 可以 `trainval` 模式重新训练，模型默认保存到 `results/trainval`。

### 评估模型

- 运行 `python scripts/predict/few_shot/run_eval.py --model.model_path results/trainval/best_model.pt`。

### 运行选择性增强实验

在训练并冻结 5-way 1-shot 基线模型后，可在相同 Episode 上比较基线、全量增强、随机选择增强和不确定性引导增强，整个过程不更新模型参数：

```bash
python scripts/predict/few_shot/run_feasibility.py \
  --model.model_path results/baseline_5way_1shot/best_model.pt \
  --data.split val \
  --data.way 5 \
  --data.shot 1 \
  --data.query 15 \
  --data.episodes 1000 \
  --eval.seed 1234 \
  --augmentation.ratio 0.20 \
  --augmentation.mode four_direction \
  --augmentation.views 4 \
  --fusion.mode probability_mean \
  --selection.metric entropy
```

结果默认保存在 `results/uncertainty_5way_1shot/feasibility/`，包括完整配置、每个 Episode 的 JSON 记录和汇总结果。`--data.split val` 用于验证集实验；只有在方法与超参数完全冻结后，才应使用 `--data.split test` 进行正式测试。

## Omniglot 测试结果

下表为三个训练种子的平均准确率，每个模型在每种任务上评估 1000 个 Episode。

| 任务 | ProtoNet | 随机增强 20% | 预测熵增强 20% | 全量增强 |
| --- | ---: | ---: | ---: | ---: |
| 5-way 1-shot | 94.911% | 94.950% | 95.149% | 95.156% |
| 20-way 1-shot | 84.900% | 85.034% | 85.428% | 85.577% |

按需增强平均每个查询处理 1.8 个视图，全量增强处理 5 个。评估脚本为四种方法共享预先计算的结果，因此联合运行时间不能用于比较单个方法的速度。

## 绘图

准备好 Omniglot 数据及 `results/` 下的训练日志、消融实验和多种子测试记录后，运行 `python scripts/plot_experiment_results.py`。图表保存在 `results/experiment_figures/`。
