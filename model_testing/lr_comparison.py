import pandas as pd
import joblib
import random

#random.seed(42)
'''
df1  = pd.read_csv(r"path\to\data_files\cleansed_data1.csv")
X1 = df1.drop(columns=['country', '2022'])
y1 = df1['2022']
# Order the data by cca3
X1 = X1.sort_values(by='cca3', ascending=False)
'''

df2  = pd.read_csv(r"path\to\data_files\cleansed_data2.csv")
X2 = df2.drop(columns=['country', '2022'])
y2 = df2['2022']
# Order the data by cca3
X2 = X2.sort_values(by='cca3', ascending=False)

'''Load Models'''
lr = joblib.load(r'trained_models\lr_model.joblib')

'''Predictions'''
#NOTE No need to train the models or split the data into train and test

#lr_predictions1 = lr.predict(X1)
lr_predictions2 = lr.predict(X2)

percentage_error_lst1 = []
percentage_error_lst2 = []
x_values = []

count_lst= [] # Counts which dataset has more errors

# len(y1) == len(y2)
for i in range(len(y2)):
    # how far the model was off on the first data set it was trained on
    '''
    err1 = round((abs(lr_predictions1[i]-y1[i])/y1[i])*100, 2)
    percentage_error_lst1.append(err1)
    '''
    # how far the model was off on the second data set it hasn't see before
    err2 = round((abs(lr_predictions2[i]-y2[i])/y2[i])*100, 2)
    percentage_error_lst2.append(err2)
    print()
    print(f'Iteration: {i+1}')
    print(f'actual: {y2[i]}')
    print(f'lr_prediction2 : {lr_predictions2[i]}')
    # See which set has more percentage error
    '''
    if err1 > err2:
        count_lst.append(1)
    else:
        count_lst.append(2)
    '''
    # The list of x values
    x_values.append(i+1)

#print(len(count_lst))
#print(count_lst.count(1))

import plotly.graph_objs as go

x = x_values 
y1 = percentage_error_lst1
y2 = percentage_error_lst2

'''# First trace for the set trained on
trace1 = go.Scatter(
    x=x,
    y=y1,
    mode='lines+markers',
    name='Set trained on'
)'''
# Second trace for the set not trained on
trace2 = go.Scatter(
    x=x,
    y=y2,
    mode='lines+markers',
    name='Set not trained on'
)
# compile figures are traces
fig = go.Figure()
#fig.add_trace(trace1)
fig.add_trace(trace2)
# Configure layout
fig.update_layout(
    title='Plot of Two Y Lists',
    xaxis_title='X Values',
    yaxis_title='Y Values',
    legend_title='Legend',
    template='plotly_dark'
)
fig.show()
