# 实验一：Feature-based Open-Vocabulary 2D VLMap

## 目标

构建一张支持开放词汇查询的二维语义地图。

核心效果：

```text
只建一次地图：
  vlmap_2d_features.npy

然后输入不同文本：
  doorway
  sofa
  table
  chair
  cabinet
  soccer ball

系统从同一张 feature map 中检索不同语义区域，并在对应语义区域附近生成目标点。
