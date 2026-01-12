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


def test():
    lrs = [2, 1, 1 / 2, 1 / 4, 1 / 8]
    plt.figure()
    for lr in lrs:
        accuracy_train, _ = get_acc_for_estimators(X_train, X_test, y_train, y_test,
                                                                  n_estimators=300, learning_rate=lr)
    plt.plot(accuracy_train, label=f"$lr={lr}$")
    plt.legend()
    plt.suptitle("AdaBoost Learning Rate Comparison")
    plt.xlabel("Number of Estimators")
    plt.ylabel("Training Accuracy")
    plt.show()

def plot_dataset(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> None:
    """Creates as scatterplot for the given dataset. The points for the first class are blue and the points for the
     second class are red. Training points are displayed as dots and testpoints are described by an X."""
    plt.figure(figsize=(4, 4))
    plt.scatter(*X_train.T, c=y_train, cmap=ListedColormap(["#FF0000", "#0000FF"]), label="Training Points", marker="o")
    plt.scatter(*X_test.T, c=y_test, cmap=ListedColormap(["#FF0000", "#0000FF"]), label="Test Points", marker="x")

    plt.xlabel("$X_0$")
    plt.ylabel("$X_1$")
    plt.legend()
    plt.show()

def plot_digit_dataset(X_train: np.ndarray, y_train: np.ndarray) -> None:
    """Plots the first 5 images of the digit dataset."""
    plt.figure()
    for i, (x_i, y_i) in enumerate(zip(X_train[:5], y_train[:5]), start=1):
        plt.subplot(150 + i)
        plt.imshow(x_i.reshape(8, 8), cmap="gray")
        plt.title("label = " + str(y_i))
        plt.axis("off")
    plt.show()

def get_acc_for_estimators(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray,
                           n_estimators: int, learning_rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Fits an AdaBoostClassifier on the given training data and returns the training and test accuracy for all
     iterations."""
    # Create a Decision Tree with depth of 1 (stump) as weak base learner
    stump = DecisionTreeClassifier(max_depth=1)
    # Create AdaBoost model
    model = AdaBoostClassifier(estimator=stump, n_estimators=n_estimators, learning_rate=learning_rate)
    # Fit model
    model.fit(X_train, y_train)
    # Evaluate model on train/test set using sklearn accuracy_score and staged_predict
    accuracy_train = [
        accuracy_score(y_pred, y_train) for y_pred in model.staged_predict(X_train)
    ]
    accuracy_test = [
        accuracy_score(y_pred, y_test) for y_pred in model.staged_predict(X_test)
    ]
    return accuracy_train, accuracy_test


def fit_gradient_boosting_regressor(X: np.ndarray, n_samples: int, y: np.ndarray,
                                    learning_rate: float, max_depth: int, random_state: int, loss: str):
    """Fits gradient tree boosting regressor and returns the learned model and training errors."""
    gb = GradientBoostingRegressor(
        n_estimators=n_samples, learning_rate=learning_rate, max_depth=max_depth, random_state=random_state, loss=loss
    )
    gb.fit(X, y)
    # Obtain loss after each training iteration
    train_errors = gb.train_score_
    return gb, train_errors 

def gradient_descent_plot_test():
    staged_y_preds = [p for p in tqdm(gb.staged_predict(X))]

    fig, axs = plt.subplots(nrows=3, ncols=2, figsize=(12, 15), dpi=300)
    axs = axs.flatten()
    step = 50
    for i in tqdm(range(0, n_samples, step)):
        visualize_gradient_boosting_sine(X, y, axs, staged_y_preds, i=i, step=step)
    plt.show()