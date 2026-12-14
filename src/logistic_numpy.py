"""Deterministic full-batch binary logistic regression with an unpenalized bias."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -np.asarray(z, dtype=float)))


def loss_gradient(X, y, weights, bias, l2):
    """Mean binary cross-entropy plus l2/2 times the squared weight norm."""
    z = X @ weights + bias
    loss = np.logaddexp(0, (1 - 2 * y.astype(float)) * z).mean()
    residual = sigmoid(z) - y
    return (loss + 0.5 * l2 * (weights @ weights),
            X.T @ residual / len(y) + l2 * weights, residual.mean())


class NumpyLogisticRegression(ClassifierMixin, BaseEstimator):
    def __init__(self, learning_rate=0.5, max_iter=300, l2=0.00005, tol=1e-7):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.l2 = l2
        self.tol = tol

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=np.float64, order="C")
        if not np.array_equal(np.unique(y), [0, 1]):
            raise ValueError("Expected both binary classes 0 and 1")
        if (not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1
                or not np.isfinite([self.learning_rate, self.l2, self.tol]).all()
                or self.learning_rate <= 0 or self.l2 < 0 or self.tol < 0):
            raise ValueError("Invalid optimization parameters")
        weights = np.zeros(X.shape[1])
        bias = 0.
        loss, dw, db = loss_gradient(X, y, weights, bias, self.l2)
        self.loss_history_ = [loss]
        self.converged_ = False
        for step in range(1, self.max_iter + 1):
            weights -= self.learning_rate * dw
            bias -= self.learning_rate * db
            loss, dw, db = loss_gradient(X, y, weights, bias, self.l2)
            if not np.isfinite(loss):
                raise FloatingPointError("Non-finite training objective")
            improvement = self.loss_history_[-1] - loss
            self.loss_history_.append(loss)
            if 0 <= improvement <= self.tol:
                self.converged_ = True
                break
        self.n_iter_ = step
        self.coef_ = weights[None, :]
        self.intercept_ = np.array([bias])
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        check_is_fitted(self, "coef_")
        return validate_data(self, X, reset=False, dtype=np.float64) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        scores = self.decision_function(X)
        return np.column_stack([sigmoid(-scores), sigmoid(scores)])

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
