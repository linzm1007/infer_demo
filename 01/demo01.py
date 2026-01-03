from typing import cast, Sized

import torch
from torch import nn, Tensor
from torch.nn import CrossEntropyLoss, Flatten, Sequential
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor


# Define model
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten: Flatten = nn.Flatten()
        self.linear_relu_stack: Sequential = nn.Sequential(
            nn.Linear(28 * 28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x: Tensor):
        x: Tensor = self.flatten(x)
        logits: Tensor = self.linear_relu_stack(x)
        return logits


def train(dataloader, model: NeuralNetwork, loss_fn, optimizer):
    size: int = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred: Tensor = model(X)
        loss: Tensor = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            loss_value, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss_value:>7f}  [{current:>5d}/{size:>5d}]")


def test(dataloader: DataLoader, model: NeuralNetwork, loss_fn: CrossEntropyLoss):
    dataset: Sized = cast(Sized, dataloader.dataset)
    size: int = len(dataset)
    num_batches: int = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred: Tensor = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100 * correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")


def train_in_epochs(train_dataloader: DataLoader, model: NeuralNetwork, loss_fn: CrossEntropyLoss, optimizer,
                    epochs: int = 5):
    for t in range(epochs):
        print(f"Epoch {t + 1}\n-------------------------------")
        train(train_dataloader, model, loss_fn, optimizer)
        test(test_dataloader, model, loss_fn)
    print("Done!")


if __name__ == '__main__':
    # Download training data from open datasets.
    training_data: FashionMNIST = datasets.FashionMNIST(
        root="data",
        train=True,
        download=False,
        transform=ToTensor(),
    )

    # Download test data from open datasets.
    test_data: FashionMNIST = datasets.FashionMNIST(
        root="data",
        train=False,
        download=False,
        transform=ToTensor(),
    )

    batch_size: int = 64
    # Create data loaders.
    train_dataloader: DataLoader = DataLoader(training_data, batch_size=batch_size)
    test_dataloader: DataLoader = DataLoader(test_data, batch_size=batch_size)

    for X, y in test_dataloader:
        print(f"Shape of X [N, C, H, W]: {X.shape}")
        print(f"Shape of y: {y.shape} {y.dtype}")
        break

    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    model: NeuralNetwork = NeuralNetwork().to(device)
    print(model)

    loss_fn: CrossEntropyLoss = nn.CrossEntropyLoss()
    optimizer: SGD = torch.optim.SGD(model.parameters(), lr=1e-3)

    train_in_epochs(train_dataloader, model, loss_fn, optimizer, epochs=1)

    torch.save(model.state_dict(), "model.pth")
    print("Saved PyTorch Model State to model.pth")

    model: NeuralNetwork = NeuralNetwork().to(device)
    model.load_state_dict(torch.load("model.pth", weights_only=True))

    classes: list = [
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle boot",
    ]

    model.eval()
    x, y = test_data[0][0], test_data[0][1]
    with torch.no_grad():
        x = x.to(device)
        pred = model(x)
        predicted, actual = classes[pred[0].argmax(0)], classes[y]
        print(f'Predicted: "{predicted}", Actual: "{actual}"')
