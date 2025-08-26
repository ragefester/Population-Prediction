import pandas as pd

# import cleansed csv
df1 = pd.read_csv(r"path\to\data_files\combined.csv")

# Not needed for the model + and what we want to predict
X = df1.drop(columns=['2022'])
# Target on y axis
y = df1['2022']

from sklearn.linear_model import LinearRegression
lr = LinearRegression()

# Fit the model
lr.fit(X, y)

import joblib
#saving model
joblib.dump(lr, r'trained_models\lr_model.joblib')