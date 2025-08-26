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
rfr = joblib.load(r'path\to\trained_models\rfr_model.joblib')

'''Predictions'''
#NOTE No need to train the models or split the data into train and test

#rfr_predictions1 = rfr.predict(X1)
rfr_predictions2 = rfr.predict(X2)

from sklearn.metrics import mean_absolute_percentage_error, r2_score

model_mape = mean_absolute_percentage_error(y2, rfr_predictions2)
print(f'mean_absolute_percentage_error: {model_mape}')

model_r2 = r2_score(y2, rfr_predictions2)
print(f'R squared: {model_r2}')

'''
percentage_error_lst1 = []
percentage_error_lst2 = []
x_values = []

count_lst= [] # Counts which dataset has more errors

# len(y1) == len(y2)
for i in range(len(y1)):
    # how far the model was off on the first data set it was trained on
    err1 = round((abs(rfr_predictions1[i]-y1[i])/y1[i])*100, 2)
    percentage_error_lst1.append(err1)
    # how far the model was off on the second data set it hasn't see before
    err2 = round((abs(rfr_predictions2[i]-y2[i])/y2[i])*100, 2)
    percentage_error_lst2.append(err2)
    # See which set has more percentage error
    if err1 > err2:
        count_lst.append(1)
    else:
        count_lst.append(2)
    # The list of x values
    x_values.append(i+1)

print(len(count_lst))
print(count_lst.count(1))

import plotly.graph_objs as go

x = x_values 
y1 = percentage_error_lst1
y2 = percentage_error_lst2

# First trace for the set trained on
trace1 = go.Scatter(
    x=x,
    y=y1,
    mode='lines+markers',
    name='Set trained on'
)
# Second trace for the set not trained on
trace2 = go.Scatter(
    x=x,
    y=y2,
    mode='lines+markers',
    name='Set not trained on'
)
# compile figures are traces
fig = go.Figure()
fig.add_trace(trace1)
fig.add_trace(trace2)
# Configure layout
fig.update_layout(
    title='Plot of Two Y Lists',
    xaxis_title='X Values',
    yaxis_title='Y Values',
    legend_title='Legend',
    template='plotly_dark'
)
fig.show()'''