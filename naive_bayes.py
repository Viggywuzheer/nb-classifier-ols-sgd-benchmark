"""
Bernoulli Naive Bayes classifier for bag-of-words document classification.

Estimates P(word | class) via MAP estimation under a Beta(alpha, beta) prior,
and classifies new documents by comparing log-posteriors.
"""

import numpy as np


def NB_XGivenY(XTrain, yTrain):
    """
    Compute MAP estimates of P(X_w = 1 | Y = y) for each word w, using a
    Beta(alpha, beta) conjugate prior on each Bernoulli word-feature parameter.

    Arguments:
        - XTrain: (n, V) binary array, XTrain[i, j] = 1 if doc i contains word j
        - yTrain: (n,) array of labels for each training document

    Returns:
        - D: (2, V) array of MAP estimates, D[y, w] = P(X_w = 1 | Y = y)
    """
    alpha, beta = 2, 2

    y_mask = yTrain == 1
    X_1, X_0 = XTrain[y_mask], XTrain[~y_mask]

    # MAP estimate for a Bernoulli param under a Beta(alpha, beta) prior:
    # (count of successes + alpha - 1) / (n + alpha + beta - 2)
    X_1_sum, X_0_sum = np.sum(X_1, axis=0), np.sum(X_0, axis=0)
    MAP_1 = (X_1_sum + (alpha - 1)) / (X_1.shape[0] + (alpha - 1) + (beta - 1))
    MAP_0 = (X_0_sum + (alpha - 1)) / (X_0.shape[0] + (alpha - 1) + (beta - 1))

    D = np.vstack([MAP_0, MAP_1])
    # Clip away from 0/1 so log-probabilities in NB_Classify never hit -inf
    return np.clip(D, 1e-5, 1 - 1e-5)


def NB_YPrior(yTrain):
    """
    Arguments:
        - yTrain: (n,) array of labels corresponding to each training document

    Returns:
        - p: the MLE for P(Y = 0)
    """

    return 1 - np.mean(yTrain)


def NB_Classify(D, p, X):
    """
    Classify documents by comparing log P(Y=0 | X) to log P(Y=1 | X) under the
    Naive Bayes conditional-independence assumption.

    Arguments:
        - D: (2, V) array of MAP estimates, D[y, w] = P(X_w = 1 | Y = y)
        - p: the MLE for P(Y = 0)
        - X: (m, V) binary array, X[i, j] = 1 if document i contains word j

    Returns:
        - yHat: (m, 1) array of predicted labels for each document
    """

    MAP_log = np.log(D)
    MAP_log_diff = np.log(1 - D)
    log_p_0 = (X @ MAP_log[0:1].T) + ((1 - X) @ MAP_log_diff[0:1].T) + np.log(p)
    log_p_1 = (X @ MAP_log[1:].T) + ((1 - X) @ MAP_log_diff[1:].T) + np.log(1 - p)
    yHat = np.where(log_p_1 > log_p_0, 1, 0)

    return yHat


def ClassificationError(yHat, yTruth):
    """
    Arguments:
        - yHat: (m, 1) array of predicted labels for each document
        - yTruth: (m, 1) array of ground truth labels for each document

    Returns:
        - Float, the fraction of predictions that disagree with the ground truth
    """
    return np.mean(yHat != yTruth)


if __name__ == "__main__":
    import pickle

    with open("data/hw2data.pkl", "rb") as f:
        data = pickle.load(f)

    XTrain, yTrain = data["XTrain"], data["yTrain"]
    XTest, yTest = data["XTest"], data["yTest"]

    # Convert from sparse to dense arrays
    XTrain, XTest = XTrain.todense().A, XTest.todense().A
    yTrain, yTest = np.asarray(yTrain).flatten(), np.asarray(yTest).flatten()  # (n,)

    D = NB_XGivenY(XTrain, yTrain)
    p = NB_YPrior(yTrain)
    yHat = NB_Classify(D, p, XTest)
    error = ClassificationError(yHat, yTest)

    print(f"Test classification error: {error:.4f}")
