"""Regularised binary logistic regression with portable JSON parameters."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def fit(features, labels, weights=None, penalty=0.001):
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1
    matrix = np.column_stack(((features - mean) / scale, np.ones(len(labels))))
    weights = np.ones(len(labels)) if weights is None else np.asarray(weights)
    weights = weights / weights.sum()

    def objective(parameters):
        logits = np.einsum("ij,j->i", matrix, parameters)
        coefficients = parameters[:-1]
        loss = np.sum(weights * (np.logaddexp(0, logits) - labels * logits))
        gradient = np.einsum("ij,i->j", matrix, weights * (expit(logits) - labels))
        gradient[:-1] += penalty * coefficients
        return loss + penalty * (np.sum(coefficients ** 2)) / 2, gradient

    result = minimize(objective, np.zeros(matrix.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Logistic regression failed to converge: {result.message}")
    return {
        "mean": mean.tolist(), "scale": scale.tolist(),
        "coefficients": result.x[:-1].tolist(), "intercept": float(result.x[-1]),
    }


def predict(model, features):
    standardised = (features - model["mean"]) / model["scale"]
    return expit(np.einsum("ij,j->i", standardised, model["coefficients"]) + model["intercept"])
