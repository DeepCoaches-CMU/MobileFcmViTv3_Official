"""
Light-CNN baseline wrapper (P2.1): any timm classification model, returning
(logits, None, None) so it plugs into train.py / predict.py unchanged.
ImageNet weights are fetched by timm (Hugging Face hub) when pretrained=True.
"""
import timm
import torch.nn as nn


class TimmClassifier(nn.Module):
    def __init__(self, name: str, num_classes: int = 3, pretrained: bool = False, dropout: float = 0.1):
        super().__init__()
        self.timm_name = name
        self.net = timm.create_model(name, pretrained=pretrained, num_classes=num_classes,
                                     drop_rate=dropout)

    def forward(self, x):
        return self.net(x), None, None
