import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_percentage_error, r2_score
import random

random.seed(42)
'''Prepare data'''
df2  = pd.read_csv(r"path\to\data_files\cleansed_data2.csv")

X2 = df2.drop(columns=['country', '2022'])
# Target on y axis
y2 = df2['2022']

'''Load Models'''
lr = joblib.load(r'trained_models\lr_model.joblib')
rfr = joblib.load(r'trained_models\rfr_model.joblib')
hyper_rfr = joblib.load(r'trained_models\rfr_hypertuned_model.joblib')

'''Predictions'''
#NOTE No need to train the models or split the data into train and test

lr_predictions = lr.predict(X2)
rfr_predictions = rfr.predict(X2)
hyper_rfr_predictions = hyper_rfr.predict(X2)

'''Error'''
# Linear Regression
lr_mape = mean_absolute_percentage_error(y2, lr_predictions)
print(f'Linear Regression: mean_absolute_percentage_error: {lr_mape}')
lr_r2 = r2_score(y2, lr_predictions)
print(f'Linear Regression: R squared: {lr_r2}')

# Random Forest Regressor
rfr_mape = mean_absolute_percentage_error(y2, rfr_predictions)
print(f'Random Forest Regressor: mean_absolute_percentage_error: {rfr_mape}')
rfr_r2 = r2_score(y2, rfr_predictions)
print(f'Random Forest Regressor: R squared: {rfr_r2}')

# Hyper-Parametred RFR
hyper_rfr_mape = mean_absolute_percentage_error(y2, hyper_rfr_predictions)
print(f'Hyper-Parametred Random Forest Regressor: mean_absolute_percentage_error: {hyper_rfr_mape}')
hyper_rfr_r2 = r2_score(y2, hyper_rfr_predictions)
print(f'Hyper-Parametred Random Forest Regressor: R squared: {hyper_rfr_r2}')