import torch
import torch.nn as nn
import torch.optim as optim


class Net(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        return out

    def train_step(self, X, y, creterion, optimizer):
        outputs = self(X)
        loss = creterion(outputs, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()


def main():

    a = int(input("Введите цифру: "))
    b = int(input("Введите цифру: "))

    X = torch.tensor([[a, b]]) / 9

    net = Net(2, 64, 1)
    net.load_state_dict(torch.load("multiplication_model.pth"))
    net.eval()

    with torch.no_grad():
        preds = net(X) * 81
        print(preds.round())


if __name__ == "__main__":
    main()
