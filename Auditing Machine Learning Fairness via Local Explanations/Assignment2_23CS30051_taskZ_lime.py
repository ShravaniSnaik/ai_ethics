#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np

# Load Task Y data
taskY_data = np.load("taskY_data.npy", allow_pickle=True).item()

sigma = 1.0

interpretable_cols = [
    'age_encoded', 'balance_encoded', 'housing_encoded',
    'education_encoded', 'marital_encoded', 'loan_encoded'
]

def hamming_distance(x1, x2):
    return np.sum(x1 != x2)

def kernel_weight(z, x_original, sigma=1.0):
    d = hamming_distance(z, x_original)
    return np.exp(-(d ** 2) / (sigma ** 2))

def fit_local_model(Z_interpretable, probs, x_original, sigma=1.0):
    weights = np.array([
        kernel_weight(z, x_original, sigma)
        for z in Z_interpretable
    ])

    X = np.hstack([np.ones((Z_interpretable.shape[0], 1)), Z_interpretable])
    y = probs.reshape(-1, 1)

    W = np.diag(weights)

    lambda_reg = 1.0
    I = np.eye(X.shape[1])
    I[0, 0] = 0

    XtWX = X.T @ W @ X
    XtWy = X.T @ W @ y

    try:
        theta = np.linalg.inv(XtWX + lambda_reg * I) @ XtWy
    except:
        theta = np.linalg.pinv(XtWX + lambda_reg * I) @ XtWy

    return theta.flatten()[1:]

# Selected indices
disagree_indices = [5, 73, 577]
agree_indices    = [0, 1]
selected_indices = disagree_indices + agree_indices

print("\n===== TASK Z (LIME) =====")

for idx in selected_indices:

    label = "DISAGREEMENT" if idx in disagree_indices else "AGREEMENT"

    print(f"\n{'='*60}")
    print(f"Instance {idx} | {label}")
    print(f"{'='*60}")

    data = taskY_data[idx]

    x_original      = data["x_original"]
    Z_interpretable = data["Z_interpretable"]
    probs_acc       = data["probs_acc"]
    probs_fair      = data["probs_fair"]

    coefs_acc  = fit_local_model(Z_interpretable, probs_acc, x_original, sigma)
    coefs_fair = fit_local_model(Z_interpretable, probs_fair, x_original, sigma)

    print(f"\n{'Feature':<22} {'Acc Coef':>10} {'Fair Coef':>11}")
    print("-" * 50)

    for i, col in enumerate(interpretable_cols):
        print(f"{col:<22} {coefs_acc[i]:>10.4f} {coefs_fair[i]:>11.4f}")

    print("\nTop Feature (Acc):", interpretable_cols[np.argmax(np.abs(coefs_acc))])
    print("Top Feature (Fair):", interpretable_cols[np.argmax(np.abs(coefs_fair))])


# In[ ]:




