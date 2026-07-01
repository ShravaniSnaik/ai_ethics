#!/usr/bin/env python
# coding: utf-8

# In[3]:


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
    z_bar = np.mean(z)
    return np.mean((z - z_bar) * (X @ theta))

# train fair model that maximizes accuracy subject to fairness constraints
def train_fair_logistic_cvxpy(X, y, z, c):
    n_samples, n_features = X.shape
    
   
    theta = cp.Variable(n_features)
    

    logits = X @ theta
    
 
    # for each sample calculate loss as this
    loss = cp.sum(cp.logistic(-cp.multiply(2*y - 1, logits))) / n_samples
    
    # add small L2 regularization for stability
    if n_features > 1:
        reg = 0.01 * cp.sum_squares(theta[1:])
    else:
        reg = 0.01 * cp.sum_squares(theta)
    
    # objective is to minimize loss+regularization
    objective = cp.Minimize(loss + reg)
    
    # fairness constraint: |covariance| <= c
    z_centered = z - np.mean(z)
    cov_expr = cp.mean(cp.multiply(z_centered, logits))
    
    constraints = [
        cov_expr <= c,
        -cov_expr <= c
    ]
    
   
    problem = cp.Problem(objective, constraints)
    
#try SCS first if fails then try OSQP if fails try CVXOPT 
    try:
        problem.solve(solver=cp.SCS, verbose=False)
    except:
        try:
            problem.solve(solver=cp.OSQP, verbose=False)
        except:
            try:
                problem.solve(solver=cp.CVXOPT, verbose=False)
            except: #if no one works 
                print(f"    No solver available for c={c}")
                return np.zeros(n_features)
    
    if theta.value is None:
        print(f"    Optimization failed for c={c}")
        return np.zeros(n_features)
    
    return theta.value

#do prediction
def predict(theta, X):
    return (sigmoid(X @ theta) >= 0.5).astype(int)

# accuracy function
def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

# compute p%-rule
def p_rule(y_pred, z):
    if len(np.unique(z)) < 2:
        return 100.0
    
    p1 = np.mean(y_pred[z == 1]) if np.sum(z == 1) > 0 else 0
    p0 = np.mean(y_pred[z == 0]) if np.sum(z == 0) > 0 else 0
    
    if p0 == 0 or p1 == 0:
        return 0.0
    
    return (min(p1, p0) / max(p1, p0)) * 100

# do standardization
def standardize(X_train, X_test):
    if X_train.shape[1] > 1:
        mean = np.mean(X_train[:, 1:], axis=0)
        std = np.std(X_train[:, 1:], axis=0)
        std[std == 0] = 1
        
        X_train[:, 1:] = (X_train[:, 1:] - mean) / std
        X_test[:, 1:] = (X_test[:, 1:] - mean) / std
    
    return X_train, X_test

# main code 
base_path ="datasets"
c_values = [0.8, 0.5, 0.2, 0]

# store all results
all_results = {}

# process synthetic datasets
print("="*50)
print("PROCESSING SYNTHETIC DATASETS")
print("="*50)

synthetic_path = os.path.join(base_path, "synthetic")

for phi_folder in sorted(os.listdir(synthetic_path)):
    print(f"\n--- Dataset: {phi_folder} ---")
    
    # load data
    train_df = pd.read_csv(os.path.join(synthetic_path, phi_folder, "train.csv"))
    test_df = pd.read_csv(os.path.join(synthetic_path, phi_folder, "test.csv"))
    
    # prepare data
    X_train = train_df[["x1", "x2"]].values
    X_test = test_df[["x1", "x2"]].values
    
    # convert y from {-1,1} to {0,1} again to be sure its done 
    y_train = ((train_df["y"].values + 1) // 2)
    y_test = ((test_df["y"].values + 1) // 2)
    #get sensitive attribute data
    z_train = train_df["z"].values
    z_test = test_df["z"].values
    
    # add bias term as 1 for alk
    X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
    X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])
    
    # standardize
    X_train, X_test = standardize(X_train, X_test)
    
    # train for each c value
    accuracies = []
    p_rules = []
    covariances = []
    
    for c in c_values:
        print(f"  Training with c={c}...")
        
        theta = train_fair_logistic_cvxpy(X_train, y_train, z_train, c)
        
        # check if we got a valid solution
        if np.all(theta == 0):
            print(f"    Warning: Got zero theta for c={c}")
            acc = 0.5  # random guessing accuracy if solution not got 
            cov = 0
            p = 100 if len(np.unique(z_test)) < 2 else 50
        else:
            y_pred = predict(theta, X_test)
            acc = accuracy(y_test, y_pred)
            cov = covariance(theta, X_train, z_train)
            p = p_rule(y_pred, z_test)
        
        print(f"    Accuracy: {acc:.4f}, Covariance: {cov:.4f}, p%-rule: {p:.2f}")
        
        accuracies.append(acc)
        p_rules.append(p)
        covariances.append(cov)
    
    # store results
    all_results[phi_folder] = {
        'c': c_values.copy(),
        'accuracy': accuracies,
        'p_rule': p_rules,
        'covariance': covariances
    }
    
    # simple plot for this dataset
    plt.figure(figsize=(12, 4))

    #Accuracy vs c
    plt.subplot(1, 3, 1)
    plt.plot(c_values, accuracies, 'bo-')
    plt.xlabel('c')
    plt.ylabel('Accuracy')
    plt.title(f'{phi_folder}: Accuracy vs c')
    plt.gca().invert_xaxis()
    plt.grid(True)
    
    #Fairness vs c
    plt.subplot(1, 3, 2)
    plt.plot(c_values, p_rules, 'ro-')
    plt.xlabel('c')
    plt.ylabel('p%-rule')
    plt.title(f'{phi_folder}: Fairness vs c')
    plt.gca().invert_xaxis()
    plt.grid(True)

    #Tradeoff
    plt.subplot(1, 3, 3)
    plt.plot(p_rules, accuracies, 'go-')
    plt.xlabel('p%-rule')
    plt.ylabel('Accuracy')
    plt.title(f'{phi_folder}: Tradeoff')
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# process real dataset
print("\n" + "="*50)
print("PROCESSING REAL DATASET")
print("="*50)

# load real data
train_df = pd.read_csv(os.path.join(base_path, "real", "train.csv"))
test_df = pd.read_csv(os.path.join(base_path, "real", "test.csv"))

# clean column names
train_df.columns = train_df.columns.str.strip()
test_df.columns = test_df.columns.str.strip()

# get numeric columns which are not already
numeric_cols = [col for col in train_df.columns 
                if col not in ["income", "sex"] 
                and train_df[col].dtype in [np.int64, np.float64]]

X_train = train_df[numeric_cols].values
X_test = test_df[numeric_cols].values
y_train = train_df["income"].values
y_test = test_df["income"].values
z_train = train_df["sex"].values
z_test = test_df["sex"].values

# add bias term
X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
X_test = np.hstack([np.ones((X_test.shape[0], 1)), X_test])

# standardize
X_train, X_test = standardize(X_train, X_test)

# train for each c value
accuracies = []
p_rules = []
covariances = []

print("\nTraining on real dataset:")

for c in c_values:
    print(f"  Training with c={c}...")
    
    theta = train_fair_logistic_cvxpy(X_train, y_train, z_train, c)
    
    # check if we got a valid solution
    if np.all(theta == 0):
        print(f"    Warning: Got zero theta for c={c}")
        acc = 0.5 # random guessing accuracy if solution not got 
        cov = 0
        p = 100 if len(np.unique(z_test)) < 2 else 50
    else:
        y_pred = predict(theta, X_test)
        acc = accuracy(y_test, y_pred)
        cov = covariance(theta, X_train, z_train)
        p = p_rule(y_pred, z_test)
    
    print(f"    Accuracy: {acc:.4f}, Covariance: {cov:.4f}, p%-rule: {p:.2f}")
    
    accuracies.append(acc)
    p_rules.append(p)
    covariances.append(cov)

# store real dataset results
all_results['real_dataset'] = {
    'c': c_values.copy(),
    'accuracy': accuracies,
    'p_rule': p_rules,
    'covariance': covariances
}

# plot real dataset results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(c_values, accuracies, 'bo-', linewidth=2, markersize=8)
plt.xlabel('c (fairness constraint)')
plt.ylabel('Accuracy')
plt.title('Real Dataset: Accuracy vs c')
plt.gca().invert_xaxis()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.plot(c_values, p_rules, 'ro-', linewidth=2, markersize=8)
plt.xlabel('c (fairness constraint)')
plt.ylabel('p%-rule')
plt.title('Real Dataset: Fairness vs c')
plt.gca().invert_xaxis()
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(p_rules, accuracies, 'go-', linewidth=2, markersize=8)
for i, c in enumerate(c_values):
    plt.annotate(f'c={c}', (p_rules[i], accuracies[i]), 
                xytext=(5, 5), textcoords='offset points')
plt.xlabel('p%-rule')
plt.ylabel('Accuracy')
plt.title('Real Dataset: Fairness-Accuracy Tradeoff')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for name, results in all_results.items():
    plt.plot(results['c'], results['accuracy'], 'o-', label=name)

plt.xlabel('c')
plt.ylabel('Accuracy')
plt.title('All Datasets: Accuracy vs c')
plt.gca().invert_xaxis()
plt.legend()
plt.grid(True, alpha=0.3)


plt.subplot(1, 2, 2)
for name, results in all_results.items():
    plt.plot(results['c'], results['p_rule'], 'o-', label=name)

plt.xlabel('c')
plt.ylabel('p%-rule')
plt.title('All Datasets: Fairness vs c')
plt.gca().invert_xaxis()
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig("all_datasets_comparison.png", dpi=300, bbox_inches='tight')

plt.show()

# print final summary table
print("\n" + "="*60)
print("FINAL RESULTS SUMMARY")
print("="*60)

for name, results in all_results.items():
    print(f"\n{name}:")
    print("-" * 50)
    print(f"{'c':<6} {'Accuracy':<10} {'p%-rule':<10} {'Covariance':<12}")
    print("-" * 50)
    
    for i, c in enumerate(results['c']):
        print(f"{c:<6.2f} {results['accuracy'][i]:<10.4f} "
              f"{results['p_rule'][i]:<10.2f} {results['covariance'][i]:<12.4f}")

    


# Trends Observed (Synthetic Data):
# The behavior of the model clearly depends on the rotation parameter ϕ, which controls the amount and direction of bias in the dataset.
# 
# **Case 1: ϕ = 0.39 and ϕ = 0.52**
# 
# For these values, the dataset is highly biased.
# With weak fairness constraints (large c), accuracy is very high (~0.94–0.95), but the p%-rule is extremely low (around 10–12%), showing severe unfairness.
# As c decreases, covariance reduces and the p%-rule steadily increases.
# When strict fairness is enforced (c = 0), covariance becomes zero and the p%-rule jumps above 90%.
# However, accuracy drops sharply (to ~0.57–0.60).
# This shows a strong fairness–accuracy trade-off as the data is heavily biased.
# 
# **Case 2: ϕ = 0.79**
# 
# Here, the bias is weaker.
# Accuracy is still high under weak constraints (~0.95).
# The initial p%-rule is higher (~20%), indicating less severe bias.
# As fairness is tightened, the p%-rule improves smoothly.
# At c = 0, fairness exceeds 90%, and accuracy drops to ~0.66.
# The trade-off still exists.
# 
# **Case 3: ϕ = 1.57**
# 
# At this value, the dataset is nearly balanced.
# Accuracy stays almost constant (~0.955) for all c ≥ 0.2.
# The p%-rule is already high (~95%) even without strict constraints.
# Enforcing strict fairness only slightly improves fairness and causes a very small accuracy drop.
# When the data is naturally fair, fairness constraints have minimal impact.
# 
# **Case 4: ϕ = 3.14**
# 
# Here, strong bias appears again but in the opposite direction.
# Accuracy is high (~0.95) when bias is allowed.
# The p%-rule is extremely low (~1%), indicating severe unfairness.
# As c decreases, fairness improves sharply.
# At c = 0, fairness exceeds 90%, but accuracy falls to ~0.55.
# This behavior mirrors ϕ = 0.39, just with reversed bias. The trade-off is again very strong.
# 
# **Overall (Synthetic Data)**
# 
# Decreasing c reduces covariance and increases the p%-rule.
# Stronger dataset bias leads to a larger drop in accuracy under strict fairness.
# When the dataset is naturally balanced, fairness constraints are not disruptive.
# 
# 
# **Trends Observed (Real Dataset)**
# 
# The real dataset behaves differently from the highly biased synthetic cases.
# Accuracy remains stable (~0.81) for c ≥ 0.2.
# The p%-rule is moderate (~50%) under weak constraints.
# When c = 0, fairness improves (to ~69%) and covariance becomes zero.
# Accuracy decreases slightly (~0.78).
# 
# **This suggests the real dataset has moderate bias. Enforcing fairness significantly improves group fairness while causing only a small reduction in accuracy.**

# In[ ]:




