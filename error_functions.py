import numpy as np
import seaborn as sns
from matplotlib.colors import ListedColormap
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import cross_validate, train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, accuracy_score
from tqdm import tqdm
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingRegressor
from evaluating.precision_recall_accuracy import X_train
import helper_functions
import adaboost 

def test_plot():
    X, y = datasets.fetch_california_housing(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    fig, ax = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
    ax[0].set_title("Train MSE")
    ax[0].set_xlabel("Iteration")
    ax[0].set_ylabel("MSE")
    ax[1].set_title("Test MSE")
    ax[1].set_xlabel("Iteration")

    for loss_fn in tqdm(["squared_error", "absolute_error", "huber", "quantile"]):
        mses = evaluate_loss_fn(X_train, y_train, X_test, y_test, loss_fn)
        ax[0].plot(mses[:, 0], label=loss_fn)
        ax[1].plot(mses[:, 1], label=loss_fn)

    plt.legend()
    plt.show()

def evaluate_loss_fn(X_train: np.ndarray, y_train: np.ndarray,
                     X_test: np.ndarray, y_test: np.ndarray,
                     loss_fn: str, learning_rate: float = 0.5, n_estimators: int = 200) -> np.ndarray:
    """Fits a GradientBoostingRegressor on the training data and returns the training and test mse for all iterations"""
    gb = GradientBoostingRegressor(
        loss=loss_fn,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        random_state=0,
    )
    gb.fit(X_train, y_train)

    # Collect train/test mse
    mses = []
    for y_train_pred, y_test_pred in zip(
        gb.staged_predict(X_train), gb.staged_predict(X_test)
    ):
        mse_train = mean_squared_error(y_train, y_train_pred)
        mse_test = mean_squared_error(y_test, y_test_pred)
        mses.append([mse_train, mse_test])
    return np.array(mses)

