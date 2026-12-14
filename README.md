# News Recommendation System

基于 MIND 新闻数据集搭建端到端生成式新闻推荐系统，完成用户行为解析、新闻文本向量化、用户级数据划分及 Hit@K、NDCG@K 评估；分别采用 RQ-VAE 与 RQ-KMeans 将新闻向量离散化为多级 Semantic ID，使用Sinkhorn算法缓解码本冲突，对比不同量化方法的 SID 碰撞率、编码效率和召回效果；基于 T5 Encoder-Decoder 与 decoder-only 实现生成式召回；基于曝光日志构造265万组 click/unclick 偏好样本并实现 DPO 优化，在原始召回模型的基础上，Hit@10、Hit@20、NDCG@20 均有所提升。

部分代码参考 [TIGER](https://github.com/XiaoLongtaoo/TIGER) ，[RQ-KMEANS](https://github.com/EdoardoBotta/rq-kmeans)

## 数据集

本项目基于**MIND** 数据集搭建，MIND 是微软亚洲研究院基于 Microsoft News 平台匿名用户行为日志构建的新闻推荐数据集，包含新闻内容、用户历史点击行为以及曝光日志。本文使用的是 `MIND larger` 版本，包含2M条交互数据，70W用户，10W条新闻

### news.csv 示例

| 列名        | 示例                                                         |
| ----------- | ------------------------------------------------------------ |
| news_id     | N1                                                           |
| category    | sports                                                       |
| subcategory | football_nfl                                                 |
| title       | Texans defensive tackle D.J. Reader is taking advantage of his opportunities |
| abstract    | Houston Texans defensive tackle D.J. Reader is taking advantage of opportunities given by defensive end J.J. Watt |



### behaviors.csv 示例

| 列名        | 示例                                        |
| ----------- | ------------------------------------------- |
| id          | 1                                           |
| user_id     | U87243                                      |
| time        | 2019-11-10 11:30:54                         |
| history     | `['N8668', 'N39081', ..., 'N64932']`        |
| impressions | `['N78206-0', 'N26368-1', ..., 'N27822-0']` |

注意，数据中用户的多个曝光用的是同一份历史

### 历史点击长度分位数

基于 `MINDlarge_train/behaviors.tsv` 的 2,232,748 条原始曝光记录统计（不按用户去重）。历史长度为每条记录的 `history` 中的新闻 ID 数量，空历史记为 0。共有 46,065 条记录的历史为空，占 2.06%。

| 分位数 | 全部记录 | 仅非空历史 |
| ------ | -------- | ---------- |
| P1     | 0        | 1          |
| P5     | 2        | 3          |
| P10    | 4        | 4          |
| P25    | 8        | 8          |
| P50    | 19       | 20         |
| P75    | 42       | 43         |
| P90    | 79       | 80         |
| P95    | 110      | 111        |
| P99    | 194      | 195        |
| 最大值 | 801      | 801        |



### 样本划分

取`MINDlarge_train/behaviors.tsv`的80%作为训练集，20%作为测试集



预处理后构建一条样本如下所示

```json
{
  "user_id": 42,
  "history": ["7", "8"],
  "target": 12,
  "click": [12],
  "unclick": [19]
}
```



## 项目架构

```text
news.tsv ──→ 提取标题 ——>文本编码模型编码得到向量 ──→ 构建sid 
                                             
behaviors.tsv ──→ 训练 / 测试样本 ──────────────→ 训练transformer ——> 评估 

偏好对 (click, unclick) -> DPO ——> 评估
```



## 目录与运行

目录分为 `single/`（单卡，小参数，简单文本编码模型）和 `multi/`（多卡，大参数，更多实验探索）。

数据、模型权重与本地部署配置不提交，但已有本地文件保留。
