import torch
import torch.nn as nn
from src.dataset import get_dataloader
from src.model import MyModel


def eval():
    # Load data
    _, _, test_loader = get_dataloader()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = MyModel(num_cls=5).to(device)
    model.load_state_dict(torch.load("models/model.pth", map_location=device))
    model.eval()  # Chuyển model sang chế độ eval

    criterion = nn.CrossEntropyLoss()

    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item() * labels.size(0)

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    test_loss /= total
    test_acc = correct / total

    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    eval()
