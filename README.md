# Project 3 · MNIST 手写数字分类

## MNIST 数据检查

运行环境为 Python 3.9 或更高版本，仅使用标准库。把原始图像和标签的四个 `.gz` 文件放在 `mnist/` 下，在项目目录运行。

```bash
python3 mnist_data.py
```

脚本检查 IDX 文件头、图像尺寸、数据长度和标签范围，打印两组样本数，并在终端显示三张训练图像及标签。只查看数据摘要时可以加 `--preview 0`。

| 用途 | 数量 | 来源 |
| --- | ---: | --- |
| 训练 | 55,000 | 官方训练集 |
| 验证 | 5,000 | 官方训练集 |
| 测试 | 10,000 | 官方测试集 |

默认用随机种子 `42` 划出验证集。后续模型可共用 `load_mnist()` 和 `train_validation_indices()`，通过返回的索引读取同一批样本。`dataset.image(index)` 返回按行排列的原始像素，`dataset.labels[index]` 返回对应标签。构建模型输入时将像素除以 `255`。

Git 跟踪课件和代码。`mnist/` 中的原始数据保留在本地。

## MLP 小样本验证

```bash
python3 train_mlp.py
```

脚本从固定训练划分里为每个数字取前 5 张图，共 50 张。网络为 `784 → 32 → 10`，两层使用 Sigmoid，损失为每张图的半平方误差之和再对样本平均。权重初始化和每轮打乱都使用种子 `42`。

训练前用中心有限差分核对两层各 3 个权重和 3 个偏置。默认训练 50 轮，每批 10 张，学习率 `0.8`，可通过 `--epochs`、`--batch-size` 和 `--learning-rate` 调整。脚本输出梯度误差、初始与最终损失和训练集正确数。验收线为最终损失低于初始值，且这 50 张训练图中至少答对 48 张。

## MLP 全量训练

```bash
python3 -u train_mlp_full.py --data-dir mnist --output-dir results/mlp_full_run
```

全量实验沿用 `784 → 32 → 10`、Sigmoid 和半平方误差，默认训练 5 轮，每批 64 张，学习率 `0.8`。种子 `42` 用于数据划分、权重初始化和训练顺序。训练指标汇总各批在更新前的预测，验证指标用该轮结束后的模型计算。官方测试集用于 MLP 和 CNN 定型后的统一评估。

每次运行指定一个新目录，内含 `config.json`、`metrics.csv` 和 `best_model.json.gz`。每轮的准确率在 CSV 中以 `[0, 1]` 的比例记录，耗时包含训练和验证。模型按验证准确率选取，准确率相同时选验证损失更低的一轮。解压权重文件并读取 JSON 后，可通过 `MLP.from_state_dict(checkpoint["model"])` 载入。已完成的基线记录在 [results/mlp_full_baseline](results/mlp_full_baseline/)。

## CNN 小样本验证

```bash
python3 -u train_cnn.py
```

输入为 `28×28` 图像，经 8 个 `3×3` 卷积核、ReLU 和 `2×2` 最大池化后得到 `8×13×13` 特征，再展平接 10 个 Sigmoid 输出。卷积步长为 1 且无填充，池化步长为 2。最大值相同时选择按行排列的第一个位置，正响应的梯度传回该位置。

脚本先用手算例子检查卷积、ReLU 和池化，再用 `6×6` 合成图像做有限差分，核对两层各 3 个权重和 3 个偏置。训练使用与 MLP 相同的 50 张图、半平方误差及 `48/50` 验收线。默认训练 50 轮，每批 10 张，学习率 `0.2`，种子 `42`。终端显示平均批次更新耗时，该计时覆盖前向传播、反向传播和参数更新。

## CNN 全量训练

```bash
python3 -u train_cnn_full.py --data-dir mnist --output-dir results/cnn_full_run --workers 12
```

CNN 使用相同的 55,000 张训练图和 5,000 张验证图。默认训练 5 轮，每批 64 张，学习率 `0.2`。多进程训练时，各进程在同一组参数下处理批内不同样本，梯度按整个批次的大小归一化，汇总后更新一次参数。`--workers 1` 运行串行版本。

模型沿用 MLP 的验证选取规则和输出文件格式。已完成的基线记录在 [results/cnn_full_baseline](results/cnn_full_baseline/)。

## 官方测试集对比

```bash
python3 -u evaluate_models.py --data-dir mnist --output-dir results/test_comparison_run
```

脚本默认载入两个全量基线各自的最佳验证权重，在同一份官方测试集上计算准确率和平均半平方误差。`test_predictions.csv` 保存每张图的真实标签与两个预测。`disagreements.png` 第一行是 CNN 答对的分歧样例，第二行是 MLP 答对的分歧样例。每行按测试集顺序选取最多三个不同真实类别，图中位置和预测对应 `disagreements.csv`。正式测试记录见 [results/test_comparison](results/test_comparison/)。

两组最佳权重均来自第 5 轮。MLP 答对 9,322 张，CNN 答对 9,682 张。配对统计中，412 张仅 CNN 答对，52 张仅 MLP 答对。

错分图左上角的 `5` 上横与下方笔画分开，下部形成小环，MLP 判成 `6`，CNN 判成 `5`。右下角的 `7` 顶部拐弯较圆，CNN 判成 `9`，MLP 判成 `7`。 [错分样例图](results/test_comparison/disagreements.png)
