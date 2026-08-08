"""
Time series next-step prediction benchmark: closed-form OLS vs. per-sample SGD.

Predicts the next temperature reading from the previous D readings, and
compares a closed-form OLS solve against a sequential (per-sample) SGD
implementation on both fit time and test MSE.
"""

import numpy as np
import time


def load_split_data(filepath, split=105142):
    """
    Load a temperature CSV (column 1 = temperature) and split it into a
    train/test sequence at the given index.

    Arguments:
        - filepath: path to the CSV file
        - split: index at which to split the series into train / test

    Returns:
        - train, test: 1D numpy arrays of temperature readings
    """

    data = np.genfromtxt(filepath, delimiter=",", skip_header=1)
    temps = data[:, 1]
    train = temps[:split]
    test = temps[split:]

    return train, test


def create_matrices(data, D):
    """
    Build sliding-window (X, y) pairs from a 1D time series: each row of X is
    D consecutive readings, and the corresponding y is the reading right after.

    Arguments:
        - data: 1D numpy array of length T
        - D: window size (number of past timesteps used as features)

    Returns:
        - X: (T-D, D) array of input windows
        - y: (T-D,) array of next-step targets
    """
    windows = np.lib.stride_tricks.sliding_window_view(data, window_shape=D + 1)
    X = windows[:, :D]
    y = windows[:, D]

    return X, y


#  OLS estimation
def OLS(D, X_train, y_train, X_test, y_test):
    """
    Fit linear regression weights via the closed-form normal equations
    (np.linalg.solve on X^T X w = X^T y), with a bias column appended.

    Arguments:
        D: number of timesteps
        X_train: 2D numpy array of size ((T-D), D)
        y_train: 1D numpy array of length (T-D)
        X_test: 2D numpy array of size (C, D)
        y_test: 1D numpy array of length C
    Returns:
        ols_weights: List (weights for first 10 features and the bias weight as the 11th element)
        ols_time: Float (seconds taken to fit OLS)
        ols_test_mse: Float (MSE of the model on test data)
    """

    train_bias = np.ones((X_train.shape[0], 1))
    test_bias = np.ones((X_test.shape[0], 1))
    X_train = np.hstack([X_train, train_bias])
    X_test = np.hstack([X_test, test_bias])

    start = time.perf_counter()
    ols_weights = np.linalg.solve((X_train.T @ X_train), (X_train.T @ y_train))
    ols_time = time.perf_counter() - start

    ols_test_mse = np.mean(
        np.power(((X_test @ ols_weights).flatten() - y_test.flatten()), 2)
    )

    return ols_weights.tolist()[:10], ols_time, ols_test_mse


#  SGD estimation -- Sequential not Batch
def SGD(D, X_train, y_train, X_test, y_test, num_epochs=20, lr=1e-10):
    """
    Fit linear regression weights via sequential (per-sample) stochastic
    gradient descent — i.e. one weight update per training row, not a
    vectorized batch update. This makes the OLS-vs-SGD timing comparison a fair "closed-form solve"
    vs. "iterative per-sample update" comparison, since each update here
    depends on the weights produced by the immediately preceding sample
    and therefore can't be vectorized across samples within an epoch.

    Arguments:
        D: number of timesteps
        X_train: 2D numpy array of size ((T-D), D)
        y_train: 1D numpy array of length (T-D)
        X_test: 2D numpy array of size (C, D)
        y_test: 1D numpy array of length C
        num_epochs: Int (number of epochs)
        lr: Float (learning rate)
    Returns:
        sgd_train_mse: Float (MSE of the model on train data)
        sgd_test_mse: Float (MSE of the model on test data)
        sgd_time: Float (seconds taken to train SGD)
        sgd_weights: List (weights for first 10 features and the bias weight as the 11th element)
    """

    train_bias = np.ones((X_train.shape[0], 1))
    test_bias = np.ones((X_test.shape[0], 1))
    X_train = np.hstack([X_train, train_bias])
    X_test = np.hstack([X_test, test_bias])

    # Initialize weights uniformly (1/D per feature), bias weight at 1
    sgd_weights = np.full((D,), 1 / D)
    sgd_weights = np.concatenate([sgd_weights, np.ones((1,))], axis=0)

    start = time.perf_counter()
    for epoch in range(0, num_epochs):
        for i, row in enumerate(X_train):
            gradient = 2 * (row @ sgd_weights - y_train[i]) * row
            sgd_weights = sgd_weights - (lr * gradient)
    sgd_time = time.perf_counter() - start

    return (
        np.mean((X_train @ sgd_weights - y_train) ** 2),
        np.mean((X_test @ sgd_weights - y_test) ** 2),
        sgd_time,
        sgd_weights.tolist()[:10],
    )


if __name__ == "__main__":

    filepath = "data/temperature.csv"

    # Load, split and preprocess the data
    train_data, test_data = load_split_data(filepath, split=105142)

    # Set the number of timesteps
    D = 10

    # Create data matrices
    X_train, y_train = create_matrices(train_data, D)
    X_test, y_test = create_matrices(test_data, D)

    # OLS model
    ols_weights, ols_time, ols_test_mse = OLS(D, X_train, y_train, X_test, y_test)
    print(f"ols_weights: {ols_weights}")
    print(f"ols_time: {ols_time}")
    print(f"ols_test_mse: {ols_test_mse}")

    # SGD model
    sgd_train_mse, sgd_test_mse, sgd_time, sgd_weights = SGD(
        D, X_train, y_train, X_test, y_test, num_epochs=20, lr=1e-6
    )
    print(f"sgd_train_mse: {sgd_train_mse}")
    print(f"sgd_test_mse: {sgd_test_mse}")
    print(f"sgd_time: {sgd_time}")
    print(f"sgd_weights: {sgd_weights}")
