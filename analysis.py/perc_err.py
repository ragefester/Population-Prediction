import pandas as pd
df = pd.read_csv(r'path\to\data_files\preds_actual.csv')

results = df['Results']
predictions = df['Predictions']

error_lst = []
x_values = []
for i in range(len(results)):
    dif = abs(results[i]-predictions[i])
    error = round((dif/results[i])*100, 2)
    error_lst.append(error)
    
    x_values.append(i+2)
############################################################################
import plotly.graph_objs as go
trace1 = go.Scatter(
    x=x_values,
    y=error_lst,
    mode='markers+lines',
    name='Prediction Error',
)

fig = go.Figure()
fig.add_trace(trace1)
fig.update_layout(
    title='Prediction Error per Country',
    xaxis_title='Countries by index in DataFrame',
    yaxis_title='Prediction Error',
    legend_title='Legend',
    template='plotly_dark',
)
fig.show()
############################################################################
############################################################################
line1 = go.Scatter(
    x=results,
    y=predictions,
    mode='markers',
    name='Predictions'
)
points2 = go.Scatter(
    x=results,
    y=results,
    mode='lines+markers',
    name='Straight Line Graph'
)
fig = go.Figure()
fig.add_trace(line1)
fig.add_trace(points2)
fig.update_layout(
    title='predictions/test',
    xaxis_title='y_test',
    yaxis_title='y_predictions',
    legend_title='Legend',
    template='plotly_dark'
)
fig.show()
############################################################################