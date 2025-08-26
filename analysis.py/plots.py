# Important
# These are extra plots that I tried during the project

'''Plot the feature importances'''
fig, ax = plt.subplots()
ax.bar(range(len(importances)), importances)
ax.set_xticks(range(len(importances)))
ax.set_xticklabels(X.columns)
ax.set_title("Feature importances by permutation")
ax.set_ylabel("Importance score")
plt.show()

'''Plot importances'''
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
# https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)

importances = pd.Series(result.importances_mean)

fig, ax = plt.subplots()
importances.plot.bar(yerr=result.importances_std, ax=ax)
ax.set_title("Feature importances using permutation on full model")
ax.set_ylabel("Mean accuracy decrease")
ax.set_xticks(range(len(importances)))
ax.set_xticklabels(X.columns)
fig.tight_layout()
plt.show()

'''Plotly Express'''
import plotly.express as px
fig = px.scatter(x=y_test, y=model_predictions, labels={'x': 'Actual Pop', 'y': 'Predicted Pop'},  title='Random Forest Regressor Hyper-parametres Population Prediction')
fig.show()

'''Plotly Graph Objects'''
import plotly.graph_objects as go
x = x_values
y1 = lr_predictions
y2 = y_test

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