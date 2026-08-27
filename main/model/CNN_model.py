import torch
import torch.nn as nn
import torch.nn.functional as F

class Base_CNN(nn.Module):
    def __init__(self, n_bit, in_features=1, num_classes=10, image_size=28):
        super().__init__()
        # 保留 n_bit 接口以保持调用兼容，但网络本身不再执行额外量化。
        self.n_bit = n_bit
        self.activation = nn.ReLU(inplace=True)

        self.conv1 = nn.Conv2d(
            in_features,
            128,
            kernel_size=3,
            padding=0,
            stride=1,
            bias=True,
        )
        self.bn1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(
            128,
            64,
            kernel_size=3,
            padding=0,
            stride=1,
            bias=True,
        )
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(
            64,
            64,
            kernel_size=3,
            padding=0,
            stride=1,
            bias=True,
        )
        self.bn3 = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(
            64,
            32,
            kernel_size=3,
            padding=0,
            stride=1,
            bias=True,
        )
        self.bn4 = nn.BatchNorm2d(32)
        self.conv5 = nn.Conv2d(
            32,
            32,
            kernel_size=3,
            padding=0,
            stride=1,
            bias=True,
        )
        self.bn5 = nn.BatchNorm2d(32)

        flattened_dim = self._infer_flatten_dim(in_features, image_size)
        self.fc1 = nn.Linear(flattened_dim, 2000)
        # self.bn6 = nn.BatchNorm1d(2000)
        self.fc2 = nn.Linear(2000, 100)
        # self.bn7 = nn.BatchNorm1d(100)
        self.fc3 = nn.Linear(100, num_classes)


    def _infer_flatten_dim(self, in_features, image_size):
        with torch.no_grad():
            sample = torch.zeros(1, in_features, image_size, image_size)
            sample = self.bn1(self.activation(self.conv1(sample)))
            sample = F.max_pool2d(sample, (3, 3), 1)
            sample = self.bn2(self.activation(self.conv2(sample)))
            sample = F.max_pool2d(sample, (3, 3), 2)
            sample = self.bn3(self.activation(self.conv3(sample)))
            sample = self.bn4(self.activation(self.conv4(sample)))
            sample = self.bn5(self.activation(self.conv5(sample)))
            sample = F.max_pool2d(sample, (3, 3), 2)
            sample = torch.flatten(sample, 1)
        return sample.shape[1]


    def forward(self, x):
        x = self.bn1(self.activation(self.conv1(x)))
        x = F.max_pool2d(x, (3, 3), 1)
        x = self.bn2(self.activation(self.conv2(x)))
        x = F.max_pool2d(x, (3, 3), 2)
        x = self.bn3(self.activation(self.conv3(x)))
        x = self.bn4(self.activation(self.conv4(x)))
        x = self.bn5(self.activation(self.conv5(x)))
        x = F.max_pool2d(x, (3, 3), 2)
        x = torch.flatten(x,1)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        x = self.fc3(x)

        return x

class CNN_simple(nn.Module):
    def __init__(self, in_features=1, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_features,
                               32,
                               kernel_size=5,
                               padding=0,
                               stride=1,
                               bias=True)
        self.conv2 = nn.Conv2d(32,
                               64,
                               kernel_size=5,
                               padding=0,
                               stride=1,
                               bias=True)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, num_classes)

        self.act = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=(2, 2))

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.maxpool(x)
        x = self.act(self.conv2(x))
        x = self.maxpool(x)
        x = torch.flatten(x, 1)
        x = self.act(self.fc1(x))
        x = self.fc2(x)
        return x


