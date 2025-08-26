import pandas as pd
import joblib
import random

#random.seed(42)

#df1  = pd.read_csv(r"path\to\data_files\cleansed_data1.csv")
df2  = pd.read_csv(r"path\to\data_files\cleansed_data1.csv")

# Prepare data
#X1 = df1.drop(columns=['country', '2022'])
X2 = df2.drop(columns=['cca3', 'country', '2022'])
#y1 = df1['2022']
y2 = df2['2022']

# Order the data by cca3
#X1 = X1.sort_values(by='cca3', ascending=False)
#X2 = X2.sort_values(by='cca3', ascending=False)

'''Load Models'''
hyper_rfr = joblib.load(r'path\to\trained_models\rfr_hypertuned_model.joblib')

'''Predictions'''
#NOTE No need to train the models or split the data into train and test

#hyper_rfr_predictions1 = hyper_rfr.predict(X1)
hyper_rfr_predictions2 = hyper_rfr.predict(X2)

from sklearn.metrics import mean_absolute_percentage_error, r2_score

model_mape = mean_absolute_percentage_error(y2, hyper_rfr_predictions2)
print(f'mean_absolute_percentage_error: {model_mape}')

model_r2 = r2_score(y2, hyper_rfr_predictions2)
print(f'R squared: {model_r2}')
