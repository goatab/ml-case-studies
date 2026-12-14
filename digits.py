"""How does a small convolutional network compare with a linear classifier?"""
import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def evaluate(model, x, y, train, test):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(60):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x[train]), y[train])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        guesses = model(x[test]).argmax(1)
        print(f"Accuracy: {(guesses == y[test]).float().mean():.2%}")
        # Encode each true/predicted pair as a two-digit number.
        counts = torch.bincount(10 * y[test] + guesses, minlength=100).view(10, 10)
        counts.fill_diagonal_(0)
        pair = counts.argmax().item()
        print("Most frequent error (actual, predicted):", divmod(pair, 10))


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    images, labels = load_digits(return_X_y=True)
    train, test = train_test_split(range(len(labels)), stratify=labels,
                                   test_size=0.2, random_state=42)
    x = torch.tensor(images, dtype=torch.float32).reshape(-1, 1, 8, 8) / 16
    y = torch.tensor(labels, dtype=torch.long)
    linear = nn.Sequential(nn.Flatten(), nn.Linear(64, 10))
    cnn = nn.Sequential(nn.Conv2d(1, 12, 3, padding=1), nn.ReLU(),
                        nn.MaxPool2d(2), nn.Flatten(), nn.Linear(12 * 4 * 4, 10))
    for name, model in [("Linear", linear), ("CNN", cnn)]:
        print(name)
        evaluate(model, x, y, train, test)
