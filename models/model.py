import torch
import torch.nn as nn
import torch.nn.functional as F

# 定义神经网络
class Net(nn.Module):
    def __init__(self, drop_ratio=0.5):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=3, stride=1,padding=1)
        self.bn1 = nn.BatchNorm2d(6) 
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        # self.rule1 = nn.Relu()

        self.conv2 = nn.Conv2d(in_channels=6, out_channels=12, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(12) 
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # self.rule2 = nn.Relu()


        self.fc1 = nn.Linear(12 * 7 * 7, 120)
        self.drop1 = nn.Dropout(drop_ratio)
        self.fc2 = nn.Linear(120, 60)
        self.drop2 = nn.Dropout(drop_ratio)
        self.fc3 = nn.Linear(60, 10)
        self.drop3 = nn.Dropout(drop_ratio)


    def forward(self, x):
        x = self.conv1(x)
        # x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)

        x = self.conv2(x)
        # x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        x = x.reshape(-1, 12 * 7 * 7)

        x = self.fc1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)

        x = self.fc3(x)
        x = self.drop3(x)

        return x


if __name__ == '__main__':
    model = Net()
    print(model)
    input = torch.randn(1, 1, 28, 28)
    output = model(input)
    print(f'output:{output.shape}')