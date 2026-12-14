# Three machine learning case studies

Three questions about prediction, using public datasets and small models that run on a CPU.

| Project | Comparison | Result |
| --- | --- | --- |
| [US inflation](inflation.py) | Previous month vs. neural network | 0.1956 vs. 0.1800 percentage points of error |
| [Handwritten digits](digits.py) | Linear model vs. convolutional network | 92.78% vs. 96.94% accuracy |
| [Iris species](flowers.py) | Sepals vs. petals | 76.67% vs. 96.00% accuracy |

## Run locally

In a fresh Python environment, run any of the scripts after installing the dependencies.

```sh
python -m pip install -r requirements.txt
python inflation.py
python digits.py
python flowers.py
```

Only the inflation script needs internet access. To run it offline, [download the CSV](https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL) first and run `python inflation.py CPIAUCSL.csv`.

### Can a small network forecast monthly inflation?

The input is 12 consecutive monthly percentage changes in the [seasonally adjusted US CPI from the Bureau of Labor Statistics via FRED](https://fred.stlouisfed.org/series/CPIAUCSL). An eight-unit hidden layer predicts the next change. The model trains on observations from 1960 through 2014 and stays fixed for 120 monthly predictions from 2015 through 2024. Each new window uses the actual preceding observations.

A trailing 12-month average gave a mean absolute error of 0.2001 percentage points. Repeating last month did a little better, and the network reduced error by about 8% relative to that baseline. Revised CPI values can differ from what forecasters knew at the time.

### Which digits are easy to confuse?

Both models train for 60 epochs on the same stratified 80% of [scikit-learn’s digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). The convolutional model learns local patterns in 8×8 images before pooling them. It got 349 of 360 examples right, compared with 334 for the linear model. Both most often mistook an 8 for a 1 in this run.

### Do we need all four flower measurements?

A depth-three decision tree uses the same five stratified folds for each feature set on [Iris](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html). Petal length and width alone matched the average accuracy of all four measurements. The script prints a final tree trained on all 150 examples so you can inspect the rules.

These AI-assisted learning projects use seed 42. The results describe these specific runs and can vary with software, hardware and data revisions.
