import torch.nn as nn
import torchvision.models as models


class MyModel(nn.Module):
    def __init__(self, num_cls):
        super().__init__()
        self.num_cls = num_cls
        backbone = models.resnet50(pretrained=True)
        self.model_backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.clf = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.5),
            nn.Linear(512, self.num_cls),
        )

    def forward(self, input):
        x = self.model_backbone(input)
        x = x.view(x.size(0), -1)
        x = self.clf(x)
        return x
