import pandas as pd

# import cleansed csv
df1 = pd.read_csv(r"path\to\data_files\cleansed_data1.csv")

# Not needed for the model + and what we want to predict
X = df1.drop(columns=['country', '2022'])
# Target on y axis
y = df1['2022']

# split the data into train and test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression
lr = LinearRegression()

# Fit the model
lr.fit(X_train, y_train)
# Predictions
lr_predictions = lr.predict(X_test)

# The average error between prediction and actual score
from sklearn.metrics import mean_absolute_percentage_error, r2_score
# We are going to compare what it predicts on the x axis to what it actually is (the y axis) 
lr_mape = mean_absolute_percentage_error(y_test, lr_predictions)
print(f'mean_absolute_percentage_error: {lr_mape}')

lr_r2 = r2_score(y_test, lr_predictions)
print(f'R squared: {lr_r2}')

import plotly.express as px
fig = px.scatter(x=y_test, y=lr_predictions, labels={'x': 'Actual Population', 'y': 'Predicted Population'}, title='Linear Regression Model Population Prediction')
fig.show()

import joblib
#saving model
joblib.dump(lr, r'trained_models\lr_model.joblib')