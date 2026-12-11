# 从 MRI 到患者分类

[项目首页](../README.md) · [论文与实现逐项对照](methods-audit.zh-CN.md)

本项目用于研究颅内中线病变的两项分类任务。主任务的阳性是生殖细胞肿瘤（GCT）。亚型任务只纳入已确诊的 GCT，阳性是非生殖细胞瘤性生殖细胞肿瘤（NGGCT），混合型归入阳性。研究的开发、内部留出、外部和时间验证四个队列由病例清单指定。

## 1. 准备环境和病例清单

在独立的 Python 环境内，从仓库根目录运行命令。完整源码 ZIP 已含两个上游项目。使用 Git 时请选择递归克隆。原始 NIfTI 预处理还需要 ANTs 和 FSL BET。开展网络训练前请确认 PyTorch 能使用 CUDA；仅提取特征、统计已有标签或评估预测不需要训练网络。

```bash
git clone --recurse-submodules https://github.com/DrWHJ/Germ-Cell-Tumor-Diagnostic-Model.git
cd Germ-Cell-Tumor-Diagnostic-Model
python install.py
python -m gct_pipeline.data.manifest cases.csv
```

填入每名患者的一行数据。字段定义见[首页输入表](../README.md#installation-and-inputs)。`T1C` 为增强 T1，`manual` 为与增强 T1 对齐的二值人工肿瘤掩膜。图像路径可以相对于清单。请使用脱敏 ID，保持原有队列分配。标志物及其正常参考上限使用同一单位，未测值留空。

## 2. 用固定 32 箱提取影像组学特征

```bash
python -m gct_pipeline.data.preprocess cases.csv work/prepared
python -m gct_pipeline.radiomics.features work/prepared/cases.csv manual work/manual.csv --scale 1 "@protocols/radiomics_32bins.args"
```

若已有完成预处理的图像，可直接运行第二条命令并替换清单路径。参数文件把固定箱数传为 `--bins 32`。这里的 `--scale 1` 单独控制强度归一化乘数，取自 R3.4 追加说明对新分析的建议。运行后，`work/manual.json` 会记录 `bins=32`、`width=null`、`scale=1`；`work/manual.csv` 的每一行是一个患者，四序列共 4,892 个特征。单独研究 CE-T1WI 时可追加 `--seq T1C`。

## 3. 选择要运行的实验

以主任务、手工掩膜的影像组学模型为例，直接使用上一步生成的完整候选特征表。默认参数 `--feature-selection-scope development` 对应该研究的两阶段做法。先用本任务全部开发患者做一次稳定特征筛选，再用同一组列名做下游五折分类。筛选阶段采用训练子集内的中位数填补、近零方差过滤、Spearman 去冗余、标准化、ANOVA 排序和 L1 逻辑回归。下游各训练折再拟合各自的 ComBat 参数。

```bash
python -m gct_pipeline.modeling.study work/prepared/cases.csv work/manual_ra --task primary --source manual --branch RA --features work/manual.csv --feature-selection-scope development
```

筛选频率是某特征入选的次数除以筛选拟合总次数。按默认五次重复、每次五折计算，达到 80% 即至少入选 20/25 次。若无特征达标，在至少入选过一次的候选中按频率保留至多 10 项。频率刻画同一开发人群反复抽取训练子集时的重复入选情况。不同医院能否选出相同特征，需要额外的跨院验证。

使用这一开发集名单时，下游五折中暂时留出的患者，其结局也参与过选列，因而开发集折外性能可能偏高。内部随机留出、外部和时间验证队列均未参与这次选列或分类器训练，各队列的性能应分别报告。

如要检验这一分析选择的影响，换用新的输出目录并指定 `--feature-selection-scope fold`。模型调参和外层评估的每次训练均在相应训练部分内选列，各外折可以得到不同的特征。汇合五个外层验证折的预测后，每位开发患者贡献一个折外预测。两种模式均适用于影像组学和融合模型，临床及单独的深度学习分支无需选择影像组学列。

```bash
python -m gct_pipeline.modeling.study work/prepared/cases.csv work/manual_ra_fold --task primary --source manual --branch RA --features work/manual.csv --feature-selection-scope fold
```

逐折敏感性分析须从本任务、序列组合和掩膜来源对应的完整候选矩阵开始。若输入已按全开发集结局筛过的 `Fourfeature.csv`，逐折处理仍继承了第一次筛选的信息。

已有完整输入并计划训练所有网络时，可一次运行两个任务及七条分支。使用新的输出目录。自动掩膜及分类网络需反复进行折外训练，计算量明显高于上面的单一影像组学实验。

```bash
python -m gct_pipeline.workflows.suite work/prepared/cases.csv work/study --scale 1 "@protocols/radiomics_32bins.args"
```

批量入口同样默认使用 `development`。比较严格逐折结果时，另选输出目录并在同一命令追加 `--feature-selection-scope fold`。在默认模式的 RA 和 FU 运行目录中，`development_features.json` 保存本次开发集选中的列，`feature_selection_frequency.csv` 列出入选频率，`feature_selection_fold_records.csv` 记录筛选阶段各次拟合。

结果位于 `work/study/{primary,subtype}/{CL,A-RA,M-RA,A-DL,M-DL,A-FU,M-FU}/`。先查 `coverage.csv` 确认队列人数和有效评分人数，再读 `predictions.csv` 和 `metrics.csv`。阈值列区分开发集规则和共同截点 0.50。若使用自己提供的特征 CSV，程序不会重新提取，也不能从 CSV 的列名确认箱数。

## 4. 从已有分割图直接得到患者诊断票

```bash
python -m gct_pipeline.segmentation.vote class_maps votes.csv --roi tumor_masks
```

`class_maps` 放分类网络的三标签 NIfTI，0 为背景、1 为阴性类别、2 为阳性类别。`tumor_masks` 放同名、同几何空间的二值肿瘤 ROI。仅有肿瘤与背景两种标签的定位掩膜无法产生两类诊断票。

例如，一个患者的 ROI 内有 120 个阳性体素、80 个阴性体素，则 `score=0.60`、`vote=1`。背景体素不进入分母。平票按阳性处理，零前景保留缺失。融合模型接收 `vote`，输出自己的分类概率。

已有训练产物时，可使用 `python -m gct_pipeline.modeling.infer` 对新病例推理。保留训练目录和其 `frozen.json` 指向的网络缓存。自动定位的新病例不需要提供人工掩膜列，融合分支还需临床变量。仓库不分发患者资料或论文的训练权重。
