import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


class Net(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, X):
        out = self.relu1(self.fc1(X))
        out = self.sigmoid(self.fc2((out)))
        return out

    def train(self, creterion, optimized, epochs, X, y):
        loss_history = []
        for epoch in range(epochs):
            optimized.zero_grad()
            outputs = self(X)
            loss = creterion(outputs, y)
            loss.backward()
            optimized.step()

            loss_history.append(loss.item())

            if (epoch + 1) % 1000 == 0:
                print(f"Epoch: {epoch+1}  Loss: {loss.item()}")

        return loss_history


def main():
    X = torch.tensor([[10.0], [20.0]])
    y = torch.tensor([[0.0], [1.0]])

    net = Net(1, 2, 1)

    criterion = nn.BCELoss()
    optimized = optim.SGD(net.parameters(), lr=0.01)

    loss_history = net.train(
        creterion=criterion, optimized=optimized, epochs=10000, X=X, y=y)

    with torch.no_grad():
        preds = net(X)
        print(preds.round())

    plt.figure(figsize=(10, 5))
    plt.plot(loss_history)
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()
