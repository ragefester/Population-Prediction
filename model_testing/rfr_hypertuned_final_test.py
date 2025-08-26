'''Predict the 2023 populations'''
# data_set 1 has a 2023 population as well.
# I didn't use this as I wanted to keep both datasets consistent

import pandas as pd
import joblib
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_percentage_error, r2_score

df1 = pd.read_csv(r'path\to\data_files\world_population_data1.csv')

df1 = df1.drop(['rank', 'continent', 'country', 'cca3', 'area (km²)', 'density (km²)', 'growth rate', 'world percentage'], axis=1)#for dropping column

df1 = df1.rename(columns={'2023 population': '2023','2022 population': '2022', '2020 population': '2020', '2015 population': '2015', '2010 population': '2010', '2000 population': '2000', '1990 population': '1990', '1980 population': '1980', '1970 population': '1970'})

X = df1.drop(columns=['2023'])
# Target on y axis
y = df1['2023']
'''
# split the data into train and test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2) #random_state=42

'''

model = joblib.load(r'trained_models\rfr_hypertuned_model.joblib')

# Fit the model
model.fit(X, y)
# Predictions
predictions = model.predict(X)

# The average error between prediction and actual score
# We are going to compare what it predicts on the x axis to what it actually is (the y axis) 
rfr_mape = mean_absolute_percentage_error(y, predictions)
print(f'mean_absolute_percentage_error: {rfr_mape}')

rfr_r2 = r2_score(y, predictions)
print(f'R squared: {rfr_r2}')


x_values = []
pred_values = []

for i in range(len(y)):
    pred_values.append(abs(int(predictions[i])))
    '''
    print()
    print(f'Iteration: {i+1}')
    print(f'Actual Result: {y_test.iloc[i]}')
    print(f'Prediction: {round(lr_predictions[i], 0)}')
    '''
    x_values.append(i+1)

x = x_values
y1 = pred_values
y2 = y

trace1 = go.Scatter(
    x=x,
    y=y1,
    mode='lines+markers',
    name='Predictions'
)
trace2 = go.Scatter(
    x=x,
    y=y2,
    mode='lines+markers',
    name='Results'
)
# compile figures are traces
fig = go.Figure()
fig.add_trace(trace1)
fig.add_trace(trace2)

# Configure layout
fig.update_layout(
    title='Predictions Vs Results',
    xaxis_title='Different Country',
    yaxis_title='Predictions and Actual Results',
    legend_title='Legend',
    template='plotly_dark'
)
fig.show()