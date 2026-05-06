import torch
import torchvision
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.transforms import ToTensor
from torch.utils.data import random_split
import torch.nn.functional as F
import copy

full_training_set = torchvision.datasets.MNIST('./data', train=True, transform=ToTensor(), download=True)
training_set, validation_set1 = random_split(full_training_set,[50000, 10000]) # split the full training set into training and validation sets to get an extra validation set
validation_set2 = torchvision.datasets.MNIST('./data', train=False, transform=ToTensor(), download=True)

training_loader = torch.utils.data.DataLoader(training_set, batch_size=64, shuffle=True)
validation_loader1 = torch.utils.data.DataLoader(validation_set1, batch_size=64, shuffle=False)
validation_loader2 = torch.utils.data.DataLoader(validation_set2, batch_size=64, shuffle=False)

class DropoutCNN(nn.Module):
    def __init__(self, dropout_rate=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 4 * 4, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        return self.fc3(x)

def train_one_epoch(model, dataloader, loss_fn, optimizer):
    model.train()
    for X, y in dataloader:
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

def compute_accuracy(model, dataloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for X, y in dataloader:
            preds = model(X).argmax(1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total

def eval_loss(model, dataloader, loss_fn):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for X, y in dataloader:
            pred = model(X)
            total_loss += loss_fn(pred, y).item()
    return total_loss / len(dataloader)

def train_to_plateau(model, patience, training_loader, validation_loader1, loss_function, optimizer):

    best_loss = float('inf')
    patience_counter = 0

    while True:
        train_one_epoch(model, training_loader, loss_function, optimizer)
        loss = eval_loss(model, validation_loader1, loss_function)

        if loss < best_loss:
            best_loss = loss
            best_accuracy = compute_accuracy(model, validation_loader1)
            patience_counter = 0
            best_model = copy.deepcopy(model.state_dict())
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    model.load_state_dict(best_model)

    return best_accuracy, model

def main():
    patience = 5
    turing_constant = 0.94
    initial_dropout_rate = 1.0
    n = 5
    step_size = initial_dropout_rate / n
    learning_rate = 1e-3
    loss_function = nn.CrossEntropyLoss()

    model1 = DropoutCNN(dropout_rate=0.0)
    optimizer1 = torch.optim.SGD(model1.parameters(), lr=learning_rate)
    f_max, _ = train_to_plateau(model1, patience, training_loader, validation_loader1, loss_function, optimizer1)
    f_max *= turing_constant  # scale down for dropout models

    results = []
    for i in range(n):
        dropout_rate = initial_dropout_rate - i * step_size
        model = DropoutCNN(dropout_rate=dropout_rate)
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

        train_acc, trained_model = train_to_plateau(model, patience, training_loader, validation_loader1, loss_function, optimizer)
        eval_acc = compute_accuracy(trained_model, validation_loader2)

        # Save results for analysis
        results.append({
            'dropout_rate': dropout_rate,
            'train_accuracy': train_acc,
            'eval_accuracy': eval_acc,
            'model_state': copy.deepcopy(trained_model.state_dict())
        })

        print(f"Dropout: {dropout_rate:.2f}, Train Acc: {train_acc:.4f}, Eval Acc: {eval_acc:.4f}")

    # Step 3: Find the best model (highest eval accuracy while train_acc > f_max)
    best_model_info = max(
        [r for r in results if r['train_accuracy'] >= f_max],
        key=lambda r: r['eval_accuracy'],
        default=None
    )

    if best_model_info:
        print(f"\nBest dropout model: {best_model_info['dropout_rate']:.2f}, Eval Acc: {best_model_info['eval_accuracy']:.4f}")
        # You can save the best model if you want
        torch.save(best_model_info['model_state'], "best_dropout_model.pth")
    else:
        print("No dropout model exceeded f_max in training accuracy.")

if __name__ == "__main__":
    main()