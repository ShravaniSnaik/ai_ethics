#!/usr/bin/env python
# coding: utf-8

# **dataset preprocessing**

# In[3]:


import pandas as pd
import numpy as np
import zipfile


zip_path = "adult.zip"  
file_train = "adult.data"
file_test = "adult.test"

columns = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race",
    "sex", "capital-gain", "capital-loss", "hours-per-week",
    "native-country", "income"
]

# Read both files from zip and merge
with zipfile.ZipFile(zip_path) as z:
    with z.open(file_train) as f1:
        df_train = pd.read_csv(f1, names=columns, skipinitialspace=True)
    
    with z.open(file_test) as f2:
        df_test = pd.read_csv(f2, names=columns, skiprows=1, skipinitialspace=True)

# Merge 2 data
df = pd.concat([df_train, df_test], ignore_index=True)

# Replace '?' with NaN
df.replace("?", np.nan, inplace=True)

# Fill missing values 
for col in df.columns:
    if df[col].dtype == "object":
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

# Convert income column entries to binary
#where if income >=50k then 1 else 0

df["income"] = df["income"].apply(lambda x: 1 if str(x).strip().replace(".", "") == ">50K" else 0)

# Convert sex column entires to binary female=1 and male=0
df["sex"] = df["sex"].apply(lambda x: 1 if str(x).strip() == "Female" else 0)


print(df.head())
print("\nIncome distribution:\n", df["income"].value_counts())
print("\nSex distribution:\n", df["sex"].value_counts())

# Save the cleaned dataset to CSV
df.to_csv("adult_cleaned.csv", index=False)

print("CSV file 'adult_cleaned.csv' has been created in the current folder.")


# **synthetic data generator task**

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal
import os



# rotation function

def rotate_features(X, phi):
    R = np.array([
        [np.cos(phi), -np.sin(phi)],
        [np.sin(phi),  np.cos(phi)]
    ])
    return X @ R.T


#  manual train-test split

def train_test_split_manual(df, test_size=0.2, seed=42):
    np.random.seed(seed)

    shuffled_indices = np.random.permutation(len(df))
    test_count = int(len(df) * test_size)

    test_idx = shuffled_indices[:test_count]
    train_idx = shuffled_indices[test_count:]

    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    return train_df, test_df


# generate synthetic dataset

def generate_dataset(n, phi):

    y = np.random.choice([-1, 1], size=n)
#as per given in assignment
    mean1 = np.array([1, -3])
    cov1 = np.array([[3, 1],
                     [1, 2]])

    mean2 = np.array([-3, 2])
    cov2 = np.array([[7, 1],
                     [1, 10]])

    X = np.zeros((n, 2))

    for i in range(n):
        if y[i] == 1:
            X[i] = np.random.multivariate_normal(mean1, cov1)
        else:
            X[i] = np.random.multivariate_normal(mean2, cov2)

    X_rot = rotate_features(X, phi)

    pdf1 = multivariate_normal(mean=mean1, cov=cov1)
    pdf2 = multivariate_normal(mean=mean2, cov=cov2)

    p1 = pdf1.pdf(X_rot)
    p2 = pdf2.pdf(X_rot)

# protected group z=1 disadvantaged
    prob_z = p2 / (p1 + p2)
    z = np.random.binomial(1, prob_z)

    return X_rot, z, y



#  main execution

def main():

    np.random.seed(42)
    n = 10000
    phi_values = [np.pi, np.pi/2, np.pi/4, np.pi/6, np.pi/8]

    base_folder = "datasets"

    if not os.path.exists(base_folder):
        os.makedirs(base_folder)

    #  synthetic datasets
    
    synthetic_folder = os.path.join(base_folder, "synthetic")
    if not os.path.exists(synthetic_folder):
        os.makedirs(synthetic_folder)

    for phi in phi_values:

        X, z, y = generate_dataset(n, phi)

        # convert y from {-1,1}->{0,1} to normalize with real datset
        y = np.where(y == -1, 0, 1)

        df = pd.DataFrame({
            "x1": X[:, 0],
            "x2": X[:, 1],
            "z": z,
            "y": y
        })

        train_df, test_df = train_test_split_manual(df, test_size=0.2)

        phi_folder = os.path.join(synthetic_folder, f"phi_{round(phi,2)}")
        if not os.path.exists(phi_folder):
            os.makedirs(phi_folder)

        train_df.to_csv(os.path.join(phi_folder, "train.csv"), index=False)
        test_df.to_csv(os.path.join(phi_folder, "test.csv"), index=False)

        print(f"Synthetic dataset saved for phi={round(phi,2)}")
        print("P(y=1 | z=1):", np.mean(y[z==1] == 1))
        print("P(y=1 | z=0):", np.mean(y[z==0] == 1))
        print("-"*40)


        # real dataset split
    print("Splitting real dataset...")

    real_path = "adult_cleaned.csv"  
    real_df = pd.read_csv(real_path)

   

    train_df, test_df = train_test_split_manual(real_df, test_size=0.2)

    real_folder = os.path.join(base_folder, "real")
    if not os.path.exists(real_folder):
        os.makedirs(real_folder)

    train_df.to_csv(os.path.join(real_folder, "train.csv"), index=False)
    test_df.to_csv(os.path.join(real_folder, "test.csv"), index=False)

    print("Real dataset split and saved.")
    print("All datasets ready for further tasks.")


if __name__ == "__main__":
    main()


# **Observed Trend**
# 
# As phi changes, there is a clear shift in the relationship between the label and the sensitive attribute:
# 
# **For phi ≈ 3.14 (π):**
# The probability of y = 1 given z = 1 is very high (around 0.77), while for z = 0 it is almost zero (around 0.004).
# This shows a very strong positive correlation between the sensitive group z = 1 and the positive outcome.
# 
# **For phi ≈ 1.57 (π/2):**
# Both probabilities are close to 0.5.
# This indicates that the label is almost independent of the sensitive attribute. The dataset is nearly unbiased at this rotation.
# 
# **For smaller phi values (0.79, 0.52, 0.39):**
# The relationship reverses.
# The probability of y = 1 given z = 0 becomes very high (above 0.8), while for z = 1 it becomes very low (below 0.15).
# This means the direction of bias flips, and now z = 0 is strongly associated with the positive class.
# 
# **Interpretation**
# 
# The rotation parameter phi controls both the strength and direction of correlation between the sensitive attribute and the label:
# 
# Around phi ≈ π/2, the dataset is nearly fair.
# 
# As phi moves away from π/2, the dataset becomes increasingly biased.
# 
# The direction of bias depends on whether phi is greater than or less than π/2.
# 
# 

# In[ ]:




