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


# Selects top-k important features across ALL instances.
# Goal is to find high importance i.e large coefficients and good coverage i.e important across different instances
#Used greedy submodular optimization (from LIME paper).
def submodular_feature_selection(all_coefs, top_k=3):
    n_instances = len(all_coefs)
    n_features  = len(all_coefs[0])

    normalized = []
    for coefs in all_coefs:
        abs_c = np.abs(coefs)
        s = abs_c.sum()
        normalized.append(abs_c / s if s > 0 else abs_c)

    # Normalize coefficients per instance
    normalized = np.array(normalized)

    selected_features = []
    covered = np.zeros(n_instances)

    # Greedy selection
    for _ in range(top_k):
        best_f = -1
        best_gain = -np.inf

        for f in range(n_features):
            if f in selected_features:
                continue

            # marginal gain calculation
            gain = np.sum(np.maximum(covered, normalized[:, f])) - np.sum(covered)

            if gain > best_gain:
                best_gain = gain
                best_f = f

        selected_features.append(best_f)
        # update coverage
        covered = np.maximum(covered, normalized[:, best_f])

    return selected_features

# Collect coefficients
all_coefs_acc  = []
all_coefs_fair = []



for idx in taskY_data.keys():
    data = taskY_data[idx]

    coefs_acc  = fit_local_model(data["Z_interpretable"], data["probs_acc"], data["x_original"], sigma)
    coefs_fair = fit_local_model(data["Z_interpretable"], data["probs_fair"], data["x_original"], sigma)

    all_coefs_acc.append(coefs_acc)
    all_coefs_fair.append(coefs_fair)

# Run selection
top3_acc  = submodular_feature_selection(all_coefs_acc, 3)
top3_fair = submodular_feature_selection(all_coefs_fair, 3)

print("\n===== TASK Z (SUBMODULAR) =====")
print("Top 3 Features (Acc):", [interpretable_cols[i] for i in top3_acc])
print("Top 3 Features (Fair):", [interpretable_cols[i] for i in top3_fair])


# In[ ]:




