import torch
import torch.nn as nn
import torch.nn.functional as F

class AVV16_FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()

        # 16 camadas (inspirado em VGG16, mas mais leve)
        self.features = nn.Sequential(
            # bloco 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),  # 112x112

            # bloco 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),  # 56x56

            # bloco 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),  # 28x28

            # bloco 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.MaxPool2d(2),  # 14x14

            # bloco 5
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d((7, 7))  # saída bem comportada
        )

        # camada final que gera as características (embedding)
        self.embedding = nn.Linear(512 * 7 * 7, 512)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # flatten
        x = self.embedding(x)      # vetor final de 512 dimensões
        return x
