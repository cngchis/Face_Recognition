import torch
import torch.nn as nn
from src.dataset import get_dataloader
from src.model import MyModel


def main():
    train_loader, val_loader, test_loader = get_dataloader()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MyModel(num_cls=5).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 5

    for epoch in range(num_epochs):
        model.train()
        for i, data in enumerate(train_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            # forward + backward + optimize
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()  # Back propagation
            optimizer.step()  # Update weights = w - learning_rate * gradient
        model.eval()

        for i, data in enumerate(val_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            outputs = model(inputs)
            val_loss = criterion(outputs, labels)

        print(
            f"Epoch {epoch + 1}, Training Loss: {loss.item()}, Validation Loss: {val_loss.item()}"
        )

        torch.save(model.state_dict(), "models/model.pth")


if __name__ == "__main__":
    main()
