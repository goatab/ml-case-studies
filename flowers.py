"""Which measurements help a decision tree identify iris species?"""
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, export_text


def main():
    iris = load_iris()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    for name, columns in [("Sepals", [0, 1]), ("Petals", [2, 3]), ("All", [0, 1, 2, 3])]:
        features = iris.data[:, columns]
        scores = cross_val_score(tree, features, iris.target, cv=folds)
        print(f"{name}: {scores.mean():.2%} mean accuracy, range {scores.min():.2%}–{scores.max():.2%}")

    # Fit once on all flowers to show the rules, separate from evaluation.
    tree.fit(iris.data, iris.target_names[iris.target])
    print(export_text(tree, feature_names=list(iris.feature_names)))


if __name__ == "__main__":
    main()
