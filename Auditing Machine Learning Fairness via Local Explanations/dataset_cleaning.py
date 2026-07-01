#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import numpy as np



# load the dataset (semicolon separated)
df = pd.read_csv("bank-full.csv", sep=';')

# Print initial shape (rows, columns)
print("Initial Shape:", df.shape)

# Preview first 5 rows
print(df.head())


# Handle "unknown" values

# Replace all "unknown" entries with NaN (missing values)
df.replace("unknown", np.nan, inplace=True)

# Fill missing values:
# - For categorical columns → use most frequent value (mode)
# - For numerical columns → use median
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].median())

# Verify that no missing values remain
print("\nAfter cleaning, missing values:")
print(df.isnull().sum())



# Convert target variable 'y' column into binary target:
# yes → 1 (subscribed), no → 0 (not subscribed)
df['target'] = df['y'].map({'yes': 1, 'no': 0})

# Remove original 'y' column since it's now encoded
df.drop(columns=['y'], inplace=True)



# These are simplified binary features used ONLY for explanation (LIME)

# Sensitive attribute: age ≥ 39 → 1, else 0
df['age_encoded'] = (df['age'] >= 39).astype(int)

# Balance ≥ 448 → 1, else 0
df['balance_encoded'] = (df['balance'] >= 448).astype(int)

# Housing loan: yes → 1, else 0
df['housing_encoded'] = (df['housing'] == 'yes').astype(int)

# Education: primary or secondary → 1, else 0
df['education_encoded'] = (df['education'].isin(['primary', 'secondary'])).astype(int)

# Marital status: married → 1, else 0
df['marital_encoded'] = (df['marital'] == 'married').astype(int)

# Personal loan: yes → 1, else 0
df['loan_encoded'] = (df['loan'] == 'yes').astype(int)

# List of interpretable features used for explanations
interpretable_cols = [
    'age_encoded', 'balance_encoded', 'housing_encoded',
    'education_encoded', 'marital_encoded', 'loan_encoded'
]

# Create a separate dataframe for LIME explanations
interpretable_df = df[interpretable_cols + ['target']].copy()

# verify
print("\nInterpretable Features Sample:")
print(interpretable_df.head())

# Show shape of interpretable dataset
print("Interpretable Features Shape:", interpretable_df.shape)


# make features are used to train the actual ML model

# Remove interpretable features + target from dataset
cols_to_drop = interpretable_cols + ['target']

# Convert categorical variables into one-hot encoding
# drop_first=True avoids multicollinearity (dummy variable trap)
X_embedding = pd.get_dummies(
    df.drop(columns=cols_to_drop),
    drop_first=True
).astype(float)

# Target variable
y = df['target']

# Print shapes of input features and target
print("\nEmbedding Feature Shape:", X_embedding.shape)
print("Target Shape:", y.shape)

# Show sample embedding features
print("\nEmbedding Features Sample:")
print(X_embedding.head())



# Save interpretable features (for LIME)
interpretable_df.to_csv("interpretable_features.csv", index=False)

# Save model training features
X_embedding.to_csv("embedding_features.csv", index=False)

# Save target labels
y.to_csv("target.csv", index=False)

print("\nFiles saved successfully!")

# Print all feature column names
print("\nColumn names in embedding features:")
print(X_embedding.columns.tolist())



# Count number of 0s and 1s in target
counts = y.value_counts()

print("\nTarget Distribution: where Target is Subscribed to a Term Deposit")
print(f"Number of 0 (Not Subscribed):  {counts.get(0, 0)}")
print(f"Number of 1 (Subscribed):     {counts.get(1, 0)}")


# In[ ]:




