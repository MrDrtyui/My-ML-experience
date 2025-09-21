import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.optim as optim
from PIL import Image


class Net(nn.Module):
    def __init__(self, in_channels=1, conv1_out=16, conv2_out=32, kernel_size=3, stride=1, padding=1, hidden_size=128, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, conv1_out, kernel_size=kernel_size, stride=stride, padding=padding)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(
            conv1_out, conv2_out, kernel_size=kernel_size, stride=stride, padding=padding)
        self.fc1 = nn.Linear(conv2_out * 7 * 7, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        out = self.pool(F.relu(self.conv1(x)))
        out = self.pool(F.relu(self.conv2(out)))
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out))
        out = self.fc2(out)
        return out

    def train_model(self, train_loader, epochs=5, lr=0.001, save_path="digit_cnn.pth"):
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.parameters(), lr=lr)

        for epoch in range(5):
            running_loss = 0.0
            for images, labels in train_loader:
                optimizer.zero_grad()
                outputs = self(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()

            print(
                f"Epoch [{epoch+1}/{epochs}], Loss: {running_loss/len(train_loader):.4f}")
        torch.save(self.state_dict(), save_path)
        print(f"✅ Модель сохранена: {save_path}")

    def predict(self, image_patch, model_patch="digit_cnn.pth"):
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        net = Net()
        net.load_state_dict(torch.load(model_patch))
        net.eval()

        img = Image.open(image_patch)
        img = transform(img).unsqueeze(0)

        with torch.no_grad():
            output = net(img)
            probs = F.softmax(output, dim=1)
            pred_class = torch.argmax(probs, dim=1).item()

        print(pred_class)


def main():
    net = Net()

    net.predict("")


if __name__ == "__main__":
    main()
