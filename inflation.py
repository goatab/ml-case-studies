"""One-month-ahead US inflation forecasts using BLS CPI via FRED."""
import csv
import sys
from urllib.request import urlopen
import torch
from torch import nn

URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL"


def dataset(lines):
    rows = [r for r in csv.DictReader(lines) if "1960" <= r["observation_date"] < "2025"]
    dates = [r["observation_date"] for r in rows]
    assert dates == [f"{y}-{m:02d}-01" for y in range(1960, 2025) for m in range(1, 13)]
    prices = torch.tensor([float(r["CPIAUCSL"]) for r in rows])
    changes = 100 * (prices[1:] / prices[:-1] - 1)
    # Each row contains 12 known monthly changes and one future target.
    windows = changes.unfold(0, 13, 1)
    split = dates[13:].index("2015-01-01")
    return windows[:split], windows[split:]


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    if len(sys.argv) > 1:
        with open(sys.argv[1]) as file:
            train, test = dataset(file)
    else:
        with urlopen(URL, timeout=45) as response:
            train, test = dataset(response.read().decode().splitlines())

    model = nn.Sequential(nn.Linear(12, 8), nn.ReLU(), nn.Linear(8, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(100):
        optimizer.zero_grad()
        predictions = model(train[:, :-1])
        loss = nn.functional.mse_loss(predictions, train[:, -1:])
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        x, y = test[:, :-1], test[:, -1:]
        for name, pred in [("Last month", x[:, -1:]), ("12-month mean", x.mean(1, keepdim=True)),
                           ("Network", model(x))]:
            print(name, "MAE in percentage points:", round((pred - y).abs().mean().item(), 4))
