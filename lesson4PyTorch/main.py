import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np


class Net(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return out

    def train_step(self, X, y, creterion, optimizer):
        outputs = self(X)
        loss = creterion(outputs, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item()


def main():

    X = torch.tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1, 1]])
    y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

    net = Net(2, 64, 1)

    criterion = nn.BCELoss()
    optimizer = optim.SGD(net.parameters(), lr=0.1)

    epochs = 10000

    for epoch in range(epochs):
        loss = net.train_step(X, y, criterion, optimizer)
        if (epoch + 1) % 1000 == 0:
            print(f"Epoch {epoch+1}, Loass: {loss:.4f}")

    with torch.no_grad():
        preds = net(X)
        print(preds.round())
        # torch.save(net.state_dict(), f"dataset/multiplication_model{
        # np.random.randint(1, 100)}.pth")
        print("Model saved")


if __name__ == "__main__":
    main()
