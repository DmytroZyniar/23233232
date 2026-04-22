from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import make_regression
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


matplotlib.use("Agg")


OUTPUT_DIR = Path(__file__).resolve().parent


def task_1() -> None:
    X, y = make_regression(
        n_samples=200,
        n_features=1,
        noise=15,
        random_state=42,
    )

    linear_model = LinearRegression()
    linear_model.fit(X, y)

    polynomial_model = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("linear", LinearRegression()),
        ]
    )
    polynomial_model.fit(X, y)

    sorted_indices = X[:, 0].argsort()
    X_sorted = X[sorted_indices]

    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color="steelblue", alpha=0.65, label="Вихідні дані")
    plt.plot(
        X_sorted,
        linear_model.predict(X_sorted),
        color="darkorange",
        linewidth=2,
        label="Лінійна регресія",
    )
    plt.plot(
        X_sorted,
        polynomial_model.predict(X_sorted),
        color="crimson",
        linewidth=2,
        label="Поліноміальна регресія (ступінь 2)",
    )
    plt.title("Завдання 1: вплив поліноміальних ознак")
    plt.xlabel("Ознака X")
    plt.ylabel("Ціль y")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plot_path = OUTPUT_DIR / "task1_polynomial_regression.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()

    print("Завдання 1")
    print(f"Графік збережено у файл: {plot_path}")
    print()


def task_2() -> None:
    X, y = make_regression(
        n_samples=200,
        n_features=1,
        noise=20,
        random_state=42,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    rows = []
    for degree in [2, 5, 10]:
        model = Pipeline(
            [
                ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
                ("linear", LinearRegression()),
            ]
        )
        model.fit(X_train, y_train)

        rows.append(
            {
                "Ступінь полінома": degree,
                "R2 train": round(model.score(X_train, y_train), 4),
                "R2 test": round(model.score(X_test, y_test), 4),
            }
        )

    results = pd.DataFrame(rows)
    print("Завдання 2")
    print(results.to_string(index=False))
    print()


def prepare_task_3_and_4_data():
    X, y = make_regression(
        n_samples=500,
        n_features=20,
        n_informative=5,
        noise=10,
        random_state=42,
    )

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )


def task_3() -> None:
    X_train, X_test, y_train, y_test = prepare_task_3_and_4_data()

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    lasso_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lasso", Lasso(alpha=0.1, max_iter=10000)),
        ]
    )
    lasso_model.fit(X_train, y_train)

    linear_r2 = r2_score(y_test, linear_model.predict(X_test))
    lasso_r2 = r2_score(y_test, lasso_model.predict(X_test))
    lasso_coefficients = lasso_model.named_steps["lasso"].coef_
    zeroed_coefficients = int((lasso_coefficients == 0).sum())

    print("Завдання 3")
    print(f"LinearRegression R2 на тесті: {linear_r2:.4f}")
    print(f"Lasso(alpha=0.1) R2 на тесті: {lasso_r2:.4f}")
    print(f"Кількість коефіцієнтів, занулених Lasso: {zeroed_coefficients}")
    print()


def task_4() -> None:
    X_train, X_test, y_train, y_test = prepare_task_3_and_4_data()

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    ridge_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    ridge_model.fit(X_train, y_train)

    linear_coefficients = linear_model.coef_
    ridge_coefficients = ridge_model.named_steps["ridge"].coef_

    results = pd.DataFrame(
        [
            {
                "Модель": "LinearRegression",
                "Тест R2": round(r2_score(y_test, linear_model.predict(X_test)), 4),
                "Кількість ненульових коеф.": int((linear_coefficients != 0).sum()),
            },
            {
                "Модель": "Ridge(alpha=1.0)",
                "Тест R2": round(r2_score(y_test, ridge_model.predict(X_test)), 4),
                "Кількість ненульових коеф.": int((ridge_coefficients != 0).sum()),
            },
        ]
    )

    print("Завдання 4")
    print(results.to_string(index=False))
    print()


def main() -> None:
    task_1()
    task_2()
    task_3()
    task_4()


if __name__ == "__main__":
    main()

# test