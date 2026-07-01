#!/usr/bin/env python
# coding: utf-8

# **task x**

# In[28]:


import numpy as np
import pandas as pd
import cvxpy as cp



def standardize(X_train, X_test):    
    if X_train.shape[1] > 1:
        mean = np.mean(X_train[:, 1:], axis=0)
        std = np.std(X_train[:, 1:], axis=0)
        std[std == 0] = 1  
        # avoid division by zero

        X_train[:, 1:] = (X_train[:, 1:] - mean) / std
        X_test[:, 1:] = (X_test[:, 1:] - mean) / std

    return X_train, X_test


#Standard sigmoid function used in logistic regression Converts logits → probabilities
def sigmoid(z):
    return 1 / (1 + np.exp(-z))



#Predict class labels (0 or 1) using learned parameters
def predict(theta, X):
    return (sigmoid(X @ theta) >= 0.5).astype(int)




#used same previous task models same code
def train_fair_logistic_cvxpy(X, y, z, c):
    n_samples, n_features = X.shape
    
    # model parameters to learn
    theta = cp.Variable(n_features)
    
    logits = X @ theta
    
    # logistic loss (cross entropy)
    loss = cp.sum(cp.logistic(-cp.multiply(2*y - 1, logits))) / n_samples
    
    # small L2 regularization for stability
    if n_features > 1:
        reg = 0.01 * cp.sum_squares(theta[1:])
    else:
        reg = 0.01 * cp.sum_squares(theta)
    
    # objective: minimize loss + regularization
    objective = cp.Minimize(loss + reg)
    
    # fairness constraint: covariance between z and logits
    z_centered = z - np.mean(z)
    cov_expr = cp.mean(cp.multiply(z_centered, logits))
    
    constraints = [
        cov_expr <= c,
        -cov_expr <= c
    ]
    
    problem = cp.Problem(objective, constraints)
    
    # try multiple solvers for robustness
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
    
    # small regularization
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
    
    # compute baseline loss from unconstrained model
    logits_star = X @ theta_star
    losses_star = np.log(1 + np.exp(-(2*y - 1) * logits_star))
    avg_loss_star = np.mean(losses_star)
    
    # initialize with theta_star (warm start)
    theta = cp.Variable(n_features)
    theta.value = theta_star.copy()
    
    logits = X @ theta
    
    # fairness objective (minimize covariance)
    z_centered = z - np.mean(z)
    cov_expr = cp.mean(cp.multiply(z_centered, logits))
    
    # minimize squared covariance (smooth optimization)
    objective = cp.Minimize(cp.square(cov_expr))
    
    # accuracy constraint
    y_encoded = 2*y - 1
    loss = cp.sum(cp.logistic(-cp.multiply(y_encoded, logits))) / n_samples
    
    constraints = [loss <= (1 + gamma) * avg_loss_star]
    
    problem = cp.Problem(objective, constraints)

    # try multiple solvers
    try:
        problem.solve(solver=cp.ECOS, verbose=False, max_iters=200)
    except:
        try:
            problem.solve(solver=cp.SCS, verbose=False, max_iters=5000)
        except:
            try:
                problem.solve(solver=cp.OSQP, verbose=False)
            except:
                print(f"    Optimization failed for gamma={gamma}")
                return theta_star
    
    if theta.value is None:
        print(f"    Optimization failed for gamma={gamma}")
        return theta_star
    
    return theta.value


#to split dataset in train and test
def manual_split(X, y, z, test_ratio=0.2, seed=42):
    import random
    random.seed(seed)

    idx = list(range(len(X)))
    random.shuffle(idx)

    split = int(len(idx) * (1 - test_ratio))
    tr, te = idx[:split], idx[split:]

    return (X.iloc[tr].values, X.iloc[te].values,
            y[tr], y[te],
            z[tr], z[te])



#load cleaned data
df = pd.read_csv("embedding_features.csv").astype(float)
df_i = pd.read_csv("interpretable_features.csv").astype(float)

# bianry sensitive attribute (age)
z = df_i['age_encoded'].values

feature_cols = df.columns

X_full = df
y_full = df_i['target'].values



#do splitiing
X_train, X_test, y_train, y_test, z_train, z_test = manual_split(X_full, y_full, z)
print("X_full shape:", X_full.shape)
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

#add bias
X_train = np.hstack([np.ones((X_train.shape[0], 1)), X_train])
X_test  = np.hstack([np.ones((X_test.shape[0], 1)), X_test])


#standarised data
X_train, X_test = standardize(X_train, X_test)


#best paramenter i choosed 
#used for training maximum accuracy in fairness constrain
BEST_C = 0.8        # allows more accuracy, less fairness

#used for training maximum fairness in accuracy constrain 
BEST_GAMMA = 1.5    # allows more fairness, less strict accuracy


#model expected to give more accuracy
print("\nTraining Model-Accurate...")
theta_acc = train_fair_logistic_cvxpy(X_train, y_train, z_train, BEST_C)


#model expected to give more fairness
print("Training Model-Fair...")
theta_star = train_unconstrained(X_train, y_train)
theta_fair = train_fair_model_cvxpy(X_train, y_train, z_train, BEST_GAMMA, theta_star)

# save models for later tasks
np.save("theta_acc.npy",  theta_acc)
np.save("theta_fair.npy", theta_fair)

print("✓ theta_acc.npy saved")
print("✓ theta_fair.npy saved")



#predict using trained model
y_pred_acc  = predict(theta_acc, X_test)
y_pred_fair = predict(theta_fair, X_test)


#find disagreement cases
disagree_idx = np.where(y_pred_acc != y_pred_fair)[0]
print("\nNumber of disagreement cases:", len(disagree_idx))

disagree_samples = disagree_idx[:3]

#find agreement cases
agree_idx = np.where(y_pred_acc == y_pred_fair)[0]
agree_sample = agree_idx[:2]

print("\nNumber of agreement cases:", len(agree_idx))




print("\n===== DISAGREEMENT CASES =====")
for i in disagree_samples:
    print(f"\nIndex: {i}")
    print(f"Model-Accurate: {y_pred_acc[i]}")
    print(f"Model-Fair: {y_pred_fair[i]}")
    print(f"Sensitive Attribute (age_encoded): {z_test[i]}")

print("\n===== AGREEMENT CASE =====")
print(f"\nIndex: {agree_sample}")
print(f"Prediction: {y_pred_acc[agree_sample]}")
print(f"Sensitive Attribute: {z_test[agree_sample]}")


df_test = pd.DataFrame(X_test[:, 1:], columns=feature_cols)

print("\n================ FINAL SELECTED INSTANCES ================\n")

final_indices = list(disagree_samples) + list(agree_sample)

for idx in final_indices:
    print(f"Individual Index: {idx}")
    
    print("Feature Vector:")
    print(df_test.iloc[idx].values)
    
    print(f"Model-Accurate Prediction: {y_pred_acc[idx]}")
    print(f"Model-Fair Prediction: {y_pred_fair[idx]}")
    
    print(f"Sensitive Attribute (age_encoded): {z_test[idx]}")
    
    if y_pred_acc[idx] != y_pred_fair[idx]:
        print("Case: DISAGREEMENT")
    else:
        print("Case: AGREEMENT")
    
    print("-" * 60)


# In[22]:


print("Feature count:", len(feature_cols))  # should print 16
print(feature_cols.tolist())     
# should list all 16 features


# In[29]:


#showing properly 5 instance


disagree_idx = np.where(y_pred_acc != y_pred_fair)[0]

agree_idx = np.where(y_pred_acc == y_pred_fair)[0]

print("Total Disagreement Cases:", len(disagree_idx))
print("Total Agreement Cases:", len(agree_idx))


# Select first 3 disagreement cases (as required in assignment)
selected_disagree = disagree_idx[:3]

# Select first 2 agreement cases
selected_agree = agree_idx[:2]


print("\n===== 5 DISAGREEMENT INSTANCES =====")

# Loop through selected disagreement indices
for idx in selected_disagree:
    print(f"\nIndex: {idx}")
    
    # Predictions from both models (they will differ here)
    print(f"Model-Accurate: {y_pred_acc[idx]}")
    print(f"Model-Fair: {y_pred_fair[idx]}")
    
    # True label (ground truth)
    print(f"Actual: {y_full[idx]}")
    
    # Sensitive attribute (age_encoded)
    print(f"age_binary: {z[0]}")
    

print("\n===== 1 AGREEMENT INSTANCE =====")

# Loop through selected agreement indices
for idx in selected_agree:
    print(f"\nIndex: {idx}")
    
    # Prediction (same for both models)
    print(f"Prediction (both): {y_pred_acc[idx]}")
    
    # True label
    print(f"Actual: {y_full[idx]}")
    
    # Sensitive attribute for this specific instance
    print(f"age_binary: {z[idx]}")


# **task y** 

# In[30]:


import numpy as np
import pandas as pd

# Number of perturbations neighbors to generate for each instance
N = 10

# Probability of flipping each binary feature this controls how much we perturb
flip_prob = 0.2

# List of interpretable binary features
interpretable_cols = [
    'age_encoded', 'balance_encoded', 'housing_encoded',
    'education_encoded', 'marital_encoded', 'loan_encoded'
]


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

#Creates N perturbed versions of input x Each feature is randomly flipped (0 ↔ 1) with probability = flip_prob. 
def generate_perturbations(x, N, flip_prob):
    
    
    Z = []
    for _ in range(N):
        z = x.copy()  # start from original instance
        for i in range(len(z)):
            # randomly decide whether to flip this feature
            if np.random.rand() < flip_prob:
                z[i] = 1 - z[i]
        Z.append(z)
    return np.array(Z)


# Load embedding features which is used for model
df_embed  = pd.read_csv("embedding_features.csv").astype(float)

# Load interpretable binary features which is used for LIME explanations
df_interp = pd.read_csv("interpretable_features.csv").astype(float)

# Load trained model parameters from Task X
theta_acc  = np.load("theta_acc.npy")   # accuracy-focused model
theta_fair = np.load("theta_fair.npy")  # fairness-focused model


# Get feature names
feature_cols = df_embed.columns

# Convert dataframe to numpy array
X_raw = df_embed.values

# Add bias term (column of 1s) for intercept in logistic regression
X_raw_b = np.hstack([np.ones((X_raw.shape[0], 1)), X_raw])

# Compute mean and std (used for standardization)
mean = np.mean(X_raw_b[:, 1:], axis=0)
std  = np.std(X_raw_b[:, 1:], axis=0)

# Avoid division by zero
std[std == 0] = 1


# Convert feature names to list for indexing
feature_cols_list = list(feature_cols)

# Mapping from interpretable features → actual embedding features
interp_to_embedding = {
    'age_encoded'       : 'age',
    'balance_encoded'   : 'balance',
    'housing_encoded'   : 'housing_yes',
    'education_encoded' : 'education_secondary',
    'marital_encoded'   : 'marital_married',
    'loan_encoded'      : 'loan_yes',
}

# Find indices of interpretable features inside embedding vector +1 because of bias column
interpretable_col_indices = []
for col in interpretable_cols:
    embed_col = interp_to_embedding[col]
    idx = feature_cols_list.index(embed_col) + 1
    interpretable_col_indices.append(idx)


#Converts interpretable binary vector (z_int) back into full embedding feature vector as because models expect full numeric input, not just binary features.

def reconstruct_full(x_raw, z_int):
    x_new = x_raw.copy()

    for i, col_idx in enumerate(interpretable_col_indices):
        col_name = interpretable_cols[i]
        val = z_int[i]

        # For continuous features → map binary to realistic values
        if col_name == 'age_encoded':
            x_new[col_idx] = 39 if val == 1 else 38

        elif col_name == 'balance_encoded':
            x_new[col_idx] = 448 if val == 1 else 447

        # For categorical binary features → direct mapping
        else:
            x_new[col_idx] = val

    return x_new


def standardize(X):
    X_std = X.copy()
    X_std[:, 1:] = (X_std[:, 1:] - mean) / std
    return X_std

# Computes probability and binary prediction using logistic regression.
def predict(theta, X):
 
    probs = sigmoid(X @ theta)
    return probs, (probs >= 0.5).astype(int)

# These indices come from Task X (agreement & disagreement cases)
disagree_indices = [5, 73, 577]
agree_indices    = [0, 1]

# Combine both
selected_indices = disagree_indices + agree_indices


print("\n" + "="*60)
print("TASK Y: NEIGHBORHOOD GENERATION")
print("="*60)

# Dictionary to store everything for Task Z
taskY_data = {}

for idx in selected_indices:

    np.random.seed(42)

    # Label type
    label = "DISAGREEMENT" if idx in disagree_indices else "AGREEMENT"

    print(f"\n{'='*60}")
    print(f"Instance {idx} | {label}")
    print(f"{'='*60}")

    # Get full raw feature vector
    x_raw = X_raw_b[idx]

    # Get interpretable binary vector
    x_int = df_interp.loc[idx, interpretable_cols].values

    print("\nOriginal x':", x_int.astype(int))

    # Generate perturbed neighbors
    Z_int = generate_perturbations(x_int, N, flip_prob)

    Z_full = []

    # Convert each perturbation into model input space
    for z in Z_int:
        z_raw = reconstruct_full(x_raw, z)          # convert to full features
        z_std = standardize(z_raw.reshape(1, -1))   # standardize
        Z_full.append(z_std.flatten())

    Z_full = np.array(Z_full)

    # Get predictions from both models
    probs_acc, preds_acc   = predict(theta_acc, Z_full)
    probs_fair, preds_fair = predict(theta_fair, Z_full)

    # Print probability ranges 
    print(f"\nAccProb range:  [{probs_acc.min():.4f}, {probs_acc.max():.4f}]")
    print(f"FairProb range: [{probs_fair.min():.4f}, {probs_fair.max():.4f}]")

    # Store everything for Task Z (VERY IMPORTANT)
    taskY_data[idx] = {
        "x_original": x_int.copy(),
        "Z_interpretable": Z_int.copy(),
        "Z_full": Z_full.copy(),
        "probs_acc": probs_acc.copy(),
        "probs_fair": probs_fair.copy()
    }

    # Print table of perturbations
    print("\n#  age bal hous edu mar loan | Acc_Prob Acc_Pred | Fair_Prob Fair_Pred")
    print("-"*75)

    for i in range(N):
        z = Z_int[i]
        print(f"{i+1:2d}  {int(z[0])}   {int(z[1])}   {int(z[2])}   "
              f"{int(z[3])}   {int(z[4])}   {int(z[5])}   | "
              f"{probs_acc[i]:.4f}   {preds_acc[i]}   | "
              f"{probs_fair[i]:.4f}   {preds_fair[i]}")

# save all task Y outputs so task Z can reuse exact same data
np.save("taskY_data.npy", taskY_data, allow_pickle=True)


# In[ ]:




