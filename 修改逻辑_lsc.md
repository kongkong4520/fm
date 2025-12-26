引入 Teacher (train.py): 加载 DINOv2 预训练模型，用于提取目标特征。

修改 Student 模型 (models/unet.py): 在 UNet 中间层（ Middle Block）添加 Projector（投影头），将 UNet 的特征映射到与 Teacher 相同的维度。

修改训练循环 (training/train_loop.py): 在计算 FM Loss 的同时，计算 REPA Loss（投影特征的余弦相似度），并将其加权求和。