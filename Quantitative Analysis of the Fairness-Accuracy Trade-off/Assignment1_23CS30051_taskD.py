#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
from scipy.optimize import minimize
import cvxpy as cp
import warnings
warnings.filterwarnings('ignore')



def rotate_features(X, phi):
    R = np.array([
        [np.cos(phi), -np.sin(phi)],
        [np.sin(phi),  np.cos(phi)]
    ])
    return X @ R.T


def generate_dataset(n, phi):

    y_true = np.random.choice([-1, 1], size=n)

    mean1 = np.array([1, -3])
    cov1 = np.array([[3, 1],
                     [1, 2]])

    mean2 = np.array([-3, 2])
    cov2 = np.array([[7, 1],
                     [1, 10]])

    X = np.zeros((n, 2))

    for i in range(n):
        if y_true[i] == 1:
            X[i] = np.random.multivariate_normal(mean1, cov1)
        else:
            X[i] = np.random.multivariate_normal(mean2, cov2)

    X_rot = rotate_features(X, phi)

    pdf1 = multivariate_normal(mean=mean1, cov=cov1)
    pdf2 = multivariate_normal(mean=mean2, cov=cov2)

    p1 = pdf1.pdf(X_rot)
    p2 = pdf2.pdf(X_rot)

    prob_z = p2 / (p1 + p2)
    z = np.random.binomial(1, prob_z)

    return X_rot, y_true, z, p1, p2



def apply_label_noise(p1, p2, sigma):
    """
    Apply Gaussian noise on log-odds:
    E(x) = log(p1/p2) + epsilon
    """
    log_odds = np.log(p1 / (p2 + 1e-12))
    epsilon = np.random.normal(0, sigma, size=len(log_odds))
    E_x = log_odds + epsilon

    y_noisy = np.where(E_x >= 0, 1, -1)
    return y_noisy


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def covariance(theta, X, z):
    z_bar = np.mean(z)
    return np.mean((z - z_bar) * (X @ theta))


def predict(theta, X):
    return (sigmoid(X @ theta) >= 0.5).astype(int)


def compute_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def compute_p_rule(y_pred, z):
    if len(np.unique(z)) < 2:
        return 100.0
    
    y_pred = y_pred.astype(int)
    mask0 = (z == 0)
    mask1 = (z == 1)
    
    if np.sum(mask0) == 0 or np.sum(mask1) == 0:
        return 100.0
    
    p0 = np.mean(y_pred[mask0])
    p1 = np.mean(y_pred[mask1])
    
    if min(p0, p1) == 0:
        return 0.0
    
    return (min(p0, p1) / max(p0, p1)) * 100


def standardize(X):
    mean = np.mean(X[:,1:], axis=0)
    std = np.std(X[:,1:], axis=0)
    std[std == 0] = 1
    X[:,1:] = (X[:,1:] - mean) / std
    return X

def clean_zero(x, tol=1e-8):
    if abs(x) < tol:
        return 0.0
    return x


# train fair model that maximizes accuracy subject to fairness constraints
def train_fair_logistic_cvxpy(X, y, z, c):
    n_samples, n_features = X.shape
    
    theta = cp.Variable(n_features)
    
    logits = X @ theta
    
    # for each sample: -[y*log(sigmoid) + (1-y)*log(1-sigmoid)]
    loss = cp.sum(cp.logistic(-cp.multiply(2*y - 1, logits))) / n_samples
    
    # add small L2 regularization for stability
    if n_features > 1:
        reg = 0.01 * cp.sum_squares(theta[1:])
    else:
        reg = 0.01 * cp.sum_squares(theta)
    
    # objective
    objective = cp.Minimize(loss + reg)
    
    # fairness constraint: |covariance| <= c
    z_centered = z - np.mean(z)
    cov_expr = cp.mean(cp.multiply(z_centered, logits))
    
    constraints = [
        cov_expr <= c,
        -cov_expr <= c
    ]
    
    problem = cp.Problem(objective, constraints)
    
    try:
        problem.solve(solver=cp.SCS, verbose=False)
    except:
        try:
            problem.solve(solver=cp.OSQP, verbose=False)
        except:
            try:
                problem.solve(solver=cp.CVXOPT, verbose=False)
            except: 
                print(f"    No solver available for c={c}")
                return np.zeros(n_features)
    
    if theta.value is None:
        print(f"    Optimization failed for c={c}")
        return np.zeros(n_features)
    
    return theta.value

def train_unconstrained(X, y):
    n_features = X.shape[1]
    theta = cp.Variable(n_features)
    logits = X @ theta
    y_encoded = 2*y - 1
    loss = cp.sum(cp.logistic(-cp.multiply(y_encoded, logits))) / len(y)
    
    # add small regularization for stability
    if n_features > 1:
        loss = loss + 0.001 * cp.sum_squares(theta[1:])
    
    problem = cp.Problem(cp.Minimize(loss))
    
    try:
        problem.solve(solver=cp.ECOS, verbose=False)
    except:
        problem.solve(solver=cp.SCS, verbose=False)
    
    return theta.value if theta.value is not None else np.zeros(n_features)

def train_fair_model_cvxpy(X, y, z, gamma, theta_star, lambda_reg=0.001):
    n_samples, n_features = X.shape
    
    # calculate average loss of theta_star
    logits_star = X @ theta_star
    losses_star = np.log(1 + np.exp(-(2*y - 1) * logits_star))
    avg_loss_star = np.mean(losses_star)
    
    # define variable with warm start from theta_star
    theta = cp.Variable(n_features)
    theta.value = theta_star.copy()
    
    logits = X @ theta
    
    # fairness objective: minimize squared covariance for smoother optimization
    z_centered = z - np.mean(z)
    cov_expr = cp.mean(cp.multiply(z_centered, logits))
    
    
    objective = cp.Minimize(cp.square(cov_expr))
    

    y_encoded = 2*y - 1 
    loss = cp.sum(cp.logistic(-cp.multiply(y_encoded, logits))) / n_samples
    constraints = [loss <= (1 + gamma) * avg_loss_star]
    
    problem = cp.Problem(objective, constraints)
    
    try:
        problem.solve(solver=cp.ECOS, verbose=False, max_iters=200, abstol=1e-4)
    except:
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=5000, eps=1e-4)
        except:
            try:
                problem.solve(solver=cp.OSQP, verbose=False, max_iters=5000, eps_abs=1e-4)
            except:
                print(f"    Optimization failed for gamma={gamma}")
                return theta_star
    
    if theta.value is None:
        print(f"    Optimization failed for gamma={gamma}")
        return theta_star
    
    return theta.value

#main starts from here 

np.random.seed(42)

n = 10000
phi = np.pi / 4
sigma_list = [0.4, 0.7]

print("="*60)
print("TASK D: Checking Robustness with Label Noise")
print("="*60)

all_results = []

for sigma in sigma_list:

    print(f"\n===== Noise Level σ = {sigma} =====")

    # generate clean data
    X, y_true, z, p1, p2 = generate_dataset(n, phi)

    # apply Gaussian noise
    y_noisy = apply_label_noise(p1, p2, sigma)

    # convert {-1,1} → {0,1}
    y_binary = ((y_noisy + 1) // 2)

    # add bias
    X = np.hstack([np.ones((n,1)), X])
    X = standardize(X)

    # task B (c=0)
    theta_B = train_fair_logistic_cvxpy(X, y_binary, z, c=0)
    y_pred_B = predict(theta_B, X)
    
    acc_B = compute_accuracy(y_binary, y_pred_B)
    cov_B = covariance(theta_B, X, z)
    cov_B = clean_zero(cov_B)
    p_B = compute_p_rule(y_pred_B, z)
    
    print("\nTask B (c=0 - maximize accuracy subject to fairness constraint):")
    print(f"Accuracy: {acc_B:.4f}")
    print(f"Covariance: {abs(cov_B):.4f}")
    print(f"p%-rule: {p_B:.2f}")
    
    all_results.append(["Task B(c=0)", sigma, acc_B, abs(cov_B), p_B])

    # task C (gamma=0)
    theta_star = train_unconstrained(X, y_binary)
    theta_C = train_fair_model_cvxpy(X, y_binary, z, gamma=0, theta_star=theta_star)
    y_pred_C = predict(theta_C, X)
    
    acc_C = compute_accuracy(y_binary, y_pred_C)
    cov_C = covariance(theta_C, X, z)
    cov_C = clean_zero(cov_C)
    p_C = compute_p_rule(y_pred_C, z)
    
    print("\nTask C (γ=0 - maximize fairness subject to accuracy constraint):")
    print(f"Accuracy: {acc_C:.4f}")
    print(f"|Covariance|: {abs(cov_C):.4f}")
    print(f"p%-rule: {p_C:.2f}")
    
    all_results.append(["Task C(γ=0)", sigma, acc_C, abs(cov_C), p_C])

# printing final summary
print("\n" + "="*70)
print("OVERALL ROBUSTNESS SUMMARY (Task D)")
print("="*70)

results_df = pd.DataFrame(
    all_results,
    columns=["Model", "Sigma (Noise)", "Accuracy", "Covariance", "p%-rule"]
)

results_df = results_df.round(4)
print(results_df)


# In Task D, we studied how both fairness approaches behave when Gaussian label noise is added. We tested two noise levels, σ = 0.4 and σ = 0.7, and compared Task B (covariance constraint with c = 0) and Task C (individual fairness constraint with γ = 0).
# 
# **Observations for Task B (c = 0)**
# 
# At both noise levels, the covariance remains exactly 0 and the p%-rule stays at 100%. This confirms that the fairness constraint is strictly enforced even after adding noise.
# 
# However, the accuracy is relatively low — around 55% for both σ = 0.4 (0.5518) and σ = 0.7 (0.5573). Increasing noise does not significantly affect the model’s behavior. Since covariance is forced to zero, the classifier cannot use any information correlated with the sensitive attribute. As a result, fairness is perfect and stable, but accuracy remains limited.
# 
# **Observations for Task C (γ = 0)**
# 
# For Task C, the accuracy remains very high at both noise levels — 0.9495 for σ = 0.4 and 0.9444 for σ = 0.7.
# 
# However, the covariance is very large (around 2.47 and 2.41), and the p%-rule is extremely low (around 14%). This indicates strong group unfairness.
# 
# Because γ = 0 keeps the solution very close to the unconstrained optimum, the model prioritizes predictive performance. It freely uses correlations with the sensitive attribute, which leads to high accuracy but highly unfair outcomes.
# 
# **Overall Conclusion**
# 
# From these results, increasing label noise does not significantly change the behavior of either approach.
# Task B remains perfectly fair (covariance = 0, p%-rule = 100%) but less accurate (~55%).
# Task C remains highly accurate (~94–95%) but strongly unfair (very high covariance, very low p%-rule).
# This clearly shows the trade-off between fairness and accuracy, and importantly, this trade-off remains stable even when moderate label noise is introduced.

# In[ ]:




