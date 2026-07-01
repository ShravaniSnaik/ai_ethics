#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import cvxpy as cp
import warnings
warnings.filterwarnings('ignore')


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def covariance(theta, X, z):
    z_centered = z - np.mean(z)
    return np.mean(z_centered * (X @ theta))

# train fair model that maximizes fairness subject to accuracy constraints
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
    
  # use squared covariance for smoother optimization
    objective = cp.Minimize(cp.square(cov_expr))
    
    # accuracy constraint
    
    y_encoded = 2*y - 1  # convert to {-1, 1}
    loss = cp.sum(cp.logistic(-cp.multiply(y_encoded, logits))) / n_samples
    constraints = [loss <= (1 + gamma) * avg_loss_star]
    
   
    problem = cp.Problem(objective, constraints)
# first try ECOS for convex problems  if fails Then try SCS with better parameters if fails thern finaly  try OSQP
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

# find prediction
def predict(theta, X):
    return (sigmoid(X @ theta) >= 0.5).astype(int)

#function to compute accuracy
def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

# function to compute p%-rule 
def p_rule(y_pred, z):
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

# do standardization
def standardize(X_train, X_test):
    if X_train.shape[1] > 1:
        mean = np.mean(X_train[:, 1:], axis=0)
        std = np.std(X_train[:, 1:], axis=0)
        std[std == 0] = 1
        
        X_train[:, 1:] = (X_train[:, 1:] - mean) / std
        X_test[:, 1:] = (X_test[:, 1:] - mean) / std
    
    return X_train, X_test

# train unconstrained logistic regression 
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

# calculate average loss for a model
def average_loss(theta, X, y):
    logits = X @ theta
    losses = np.log(1 + np.exp(-(2*y - 1) * logits))
    return np.mean(losses)
# main code 
base_path = "datasets"
gamma_values = [0, 0.5, 1, 1.5]

all_results = {}

synthetic_path = os.path.join(base_path, "synthetic")

print("\nProcessing synthetic datasets...\n")

for phi_folder in sorted(os.listdir(synthetic_path)):

    train_df = pd.read_csv(os.path.join(synthetic_path, phi_folder, "train.csv"))
    test_df = pd.read_csv(os.path.join(synthetic_path, phi_folder, "test.csv"))

    X_train = train_df[["x1", "x2"]].values
    X_test = test_df[["x1", "x2"]].values

    y_train = ((train_df["y"].values + 1) // 2)
    y_test = ((test_df["y"].values + 1) // 2)

    z_train = train_df["z"].values
    z_test = test_df["z"].values

    X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
    X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

    X_train, X_test = standardize(X_train, X_test)

    theta_star = train_unconstrained(X_train, y_train)

    accuracies = []
    p_rules = []
    covariances = []

    for gamma in gamma_values:
        theta = train_fair_model_cvxpy(X_train, y_train, z_train, gamma, theta_star)

        y_pred = predict(theta, X_test)
        acc = accuracy(y_test, y_pred)
        cov = abs(covariance(theta, X_train, z_train))
        p = p_rule(y_pred, z_test)

        accuracies.append(acc)
        p_rules.append(p)
        covariances.append(cov)

    all_results[phi_folder] = {
        "gamma": gamma_values,
        "accuracy": accuracies,
        "p_rule": p_rules,
        "covariance": covariances
    }

    print(f"\nResults for {phi_folder}")
    print("-" * 50)
    print(f"{'Gamma':<8} {'Accuracy':<10} {'|Cov|':<12} {'p%-rule':<10}")
    print("-" * 50)

    for i, gamma in enumerate(gamma_values):
        print(f"{gamma:<8.1f} {accuracies[i]:<10.4f} {covariances[i]:<12.6f} {p_rules[i]:<10.2f}")



print("\nProcessing real dataset...\n")

train_df = pd.read_csv(os.path.join(base_path, "real", "train.csv"))
test_df = pd.read_csv(os.path.join(base_path, "real", "test.csv"))

train_df.columns = train_df.columns.str.strip()
test_df.columns = test_df.columns.str.strip()

numeric_cols = [col for col in train_df.columns
                if col not in ["income", "sex"]
                and train_df[col].dtype in [np.int64, np.float64]]

X_train = train_df[numeric_cols].values
X_test = test_df[numeric_cols].values
y_train = train_df["income"].values
y_test = test_df["income"].values
z_train = train_df["sex"].values
z_test = test_df["sex"].values

X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

X_train, X_test = standardize(X_train, X_test)

theta_star = train_unconstrained(X_train, y_train)

accuracies = []
p_rules = []
covariances = []

for gamma in gamma_values:
    theta = train_fair_model_cvxpy(X_train, y_train, z_train, gamma, theta_star)

    y_pred = predict(theta, X_test)
    acc = accuracy(y_test, y_pred)
    cov = abs(covariance(theta, X_train, z_train))
    p = p_rule(y_pred, z_test)

    accuracies.append(acc)
    p_rules.append(p)
    covariances.append(cov)

all_results["real_dataset"] = {
    "gamma": gamma_values,
    "accuracy": accuracies,
    "p_rule": p_rules,
    "covariance": covariances
}

print("\nResults for real dataset")
print("-" * 50)
print(f"{'Gamma':<8} {'Accuracy':<10} {'|Cov|':<12} {'p%-rule':<10}")
print("-" * 50)

for i, gamma in enumerate(gamma_values):
    print(f"{gamma:<8.1f} {accuracies[i]:<10.4f} {covariances[i]:<12.6f} {p_rules[i]:<10.2f}")




plt.figure(figsize=(8,6))

for name, results in all_results.items():
    plt.plot(results["gamma"], results["p_rule"], marker='o', label=name)

plt.xlabel("Gamma")
plt.ylabel("p%-rule")
plt.title("Gamma vs p%-rule (All Datasets)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("gamma_vs_p_rule.png", dpi=300)
plt.show()



plt.figure(figsize=(8,6))

for name, results in all_results.items():
    plt.plot(results["gamma"], results["accuracy"], marker='o', label=name)

plt.xlabel("Gamma")
plt.ylabel("Accuracy")
plt.title("Gamma vs Accuracy (All Datasets)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("gamma_vs_accuracy.png", dpi=300)
plt.show()


# In Task C, instead of directly enforcing fairness, we controlled how much the model’s loss is allowed to increase using γ. The objective was to reduce covariance (improve fairness) while keeping accuracy close to the unconstrained model.
# 
# **phi = 0.39 (Highly Biased Data)**
# 
# This dataset is strongly biased.
# Accuracy remains very high but slightly decreases as γ increases
# (0.9570 → 0.9360).
# Covariance drops significantly
# (2.48 → 0.44).
# p%-rule improves only slightly
# (8.86% → 12.72%).
# Even though covariance reduces, the p%-rule stays extremely low. This shows that when the underlying bias is very strong, relaxing the loss constraint alone cannot substantially improve fairness.
# 
# **phi = 0.52 (Highly Biased Data)**
# 
# This case is also strongly biased.
# Accuracy stays high with a small decline
# (0.9570 → 0.9330).
# Covariance decreases steadily
# (2.40 → 0.41).
# p%-rule improves gradually
# (10.65% → 15.98%).
# Fairness improves slightly as γ increases, but the p%-rule is still very low. Similar to phi = 0.39, strong inherent bias limits how much fairness can be recovered.
# 
# **phi = 0.79 (Moderate Bias)**
# 
# Here the bias is weaker compared to previous cases.
# Accuracy decreases more noticeably as γ increases
# (0.9565 → 0.9085).
# Covariance reduces clearly
# (2.19 → 0.34).
# p%-rule improves more significantly
# (18.48% → 29.08%).
# When bias is moderate, relaxing the loss constraint leads to more meaningful fairness gains. However, the dataset is still biased, so fairness does not become high.
# 
# **phi = 1.57 (Nearly Balanced Data)**
# 
# This dataset is almost naturally fair.
# Accuracy remains high for all γ values
# (around 0.94–0.96).
# Covariance quickly drops to nearly zero
# (0.23 → ~0.000).
# p%-rule becomes very high
# (97–99%).
# Here, increasing γ makes the model almost perfectly fair without sacrificing much accuracy. Since the data is already balanced, fairness improvement is easy to achieve.
# 
# **phi = 3.14 (Strong Opposite Bias)**
# 
# This dataset has very strong bias in the opposite direction.
# Accuracy remains high with a slight decline
# (0.9495 → 0.9385).
# Covariance decreases steadily
# (2.16 → 0.39).
# p%-rule remains extremely low
# (0% → 3.06%).
# Even with larger γ, fairness barely improves. This confirms that when bias in data is extreme, controlling loss alone cannot effectively fix discrimination.
# 
# **Real Dataset**
# 
# For the real dataset:
# Accuracy decreases moderately as γ increases
# (0.8141 → ~0.785).
# Covariance reduces almost to zero
# (0.132 → 0.000).
# p%-rule improves significantly
# (51.68% → 73.00%).
# This suggests that the real dataset has moderate bias. Allowing a controlled increase in
# loss helps improve fairness while maintaining reasonable accuracy.
# 
# **Overall Interpretation**
# 
# When bias is extreme (phi = 0.39, 0.52, 3.14), increasing γ reduces covariance but does not significantly improve p%-rule.
# When bias is moderate (phi = 0.79), fairness improves more noticeably but accuracy drops more.
# When data is naturally balanced (phi = 1.57), fairness can be achieved almost perfectly with minimal accuracy loss.
# 

# In[ ]:




