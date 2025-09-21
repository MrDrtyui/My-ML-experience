import torch
import torch.nn as nn
import torch.optim as optim
import itertools
import matplotlib.pyplot as plt
import numpy as np


class Net(nn.Module):
    def __init__(self, input_size, hidden1_size, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden1_size)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden1_size, output_size)
        self.sigmoid = nn.Sigmoid()

    def forward(self, X):
        out = self.fc1(X)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.sigmoid(out)
        return out

    def train_once(self, criterion, optimizer, epochs, X, y):
        loss_history = []
        for epoch in range(epochs):
            optimizer.zero_grad()
            output = self(X)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

            loss_history.append(loss.item())

            if (epoch+1) % 1000 == 0:
                print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

        return loss_history


def main():
    net = Net(4, 4, 1)

    X = torch.tensor(list(itertools.product(
        [0, 1], repeat=4)), dtype=torch.float32)

    y = torch.tensor([[(x[0] and x[1]) or (x[2] and not x[3])]
                     for x in X], dtype=torch.float32)
    criterion = nn.BCELoss()
    optimizer = optim.SGD(net.parameters(), lr=0.5)

    loss_history = net.train_once(criterion=criterion, optimizer=optimizer,
                                  epochs=10000, X=X, y=y)

    with torch.no_grad():
        preds = net(X)
        print("\nPredictions:")
        for i, x in enumerate(X):
            print(f"{x.tolist()} → {preds[i].item():.3f} → {
                  round(preds[i].item())}")

    plt.figure(figsize=(10, 5))
    plt.plot(loss_history)
    plt.grid(True)
    plt.show()
    torch.save(net.state_dict(), f"dataset/multiplication_model{
        np.random.randint(1, 100)}.pth")


if __name__ == "__main__":
    main()
