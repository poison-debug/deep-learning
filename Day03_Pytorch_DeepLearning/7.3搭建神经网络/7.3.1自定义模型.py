import torch
import torch.nn as nn


# 方法一：自行搭建
class NN_Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.linear1 = nn.Linear(3, 4)
        self.linear2 = nn.Linear(4, 4)
        self.output = nn.Linear(4, 2)

        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.kaiming_uniform_(self.linear2.weight)


    def forward(self,x):
        x=self.linear1(x)
        x=torch.tanh(x)
        x=self.linear2(x)
        x=torch.relu(x)
        x=self.output(x)
        x=torch.softmax(x,dim=1)
        return x

model = NN_Model()
output = model(torch.randn(10, 3))
print("输出：\n", output)
print()



# 使用named_parameters()查看各层参数
print("模型参数：")
for name, param in model.named_parameters():
    print(name, param)
    print()



from torchsummary import summary

# input_size:特征数，batch_size:样本数
summary(model, input_size=(3,), batch_size=10, device="cpu")


# 方法二：使用Sequential构建模型
model = nn.Sequential(
            nn.Linear(3, 4),
        nn.Tanh(),
        nn.Linear(4, 4),
        nn.ReLU(),
        nn.Linear(4, 2),
        nn.Softmax(dim=1),
)

def init_weights(m):
    # 对Linear层进行初始化
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.01)

model.apply(init_weights)






























