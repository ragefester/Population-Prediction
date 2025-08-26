import pandas as pd
import joblib

#import random
#random.seed(42)

df2  = pd.read_csv(r"path\to\data_files\cleansed_data2.csv")
X2 = df2.drop(columns=['cca3', 'country', '2022'])
y2 = df2['2022']

'''Load Models'''
lr = joblib.load(r'trained_models\lr_model.joblib')

'''Predictions'''
#NOTE No need to train the models or split the data into train and test

lr_predictions2 = lr.predict(X2)

percentage_error_lst2 = []
x_values = []



for i in range(len(y2)):
    # The list of x values
    print()
    print(f'Iteration: {i+1}')
    print(f'Actual Result: {y2[i]}')
    print(f'Prediction: {round(lr_predictions2[i], 0)}')
    x_values.append(i+1)


import plotly.graph_objs as go

x = x_values
y1 = lr_predictions2
y2 = y2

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
fig.show()