# 用于少样本学习的原型网络

本项目基于 [Prototypical Networks for Few-shot Learning](http://papers.nips.cc/paper/6996-prototypical-networks-for-few-shot-learning.pdf)，实现了基于预测熵的选择性测试时增强，支持 Omniglot 5-way 和 20-way 少样本分类评估。

联合评估会预先计算并共享全部增强结果。输出的计算倍率表示各策略独立执行时的理论查询视图数，实际耗时需单独测量。

准备好本地 Omniglot 数据、训练日志、验证集消融结果及多种子测试结果后，运行 `python scripts/plot_experiment_results.py` 生成图表。脚本从 `results/` 下的实验目录读取记录，输出至 `results/experiment_figures/`。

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

最终冻结的配置对预测熵最高的 20% 查询样本执行四个确定性的 1 像素方向平移，再对原始视图与增强视图的预测概率取平均。验证集消融实验表明，旋转和缩放会明显损害冻结模型的性能，而选择比例高于 20% 后不再带来有意义的额外收益。
