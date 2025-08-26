#Idea We Lose Accuracy!!!

import joblib
from pprint import pprint
import pandas as pd

loaded_model = joblib.load(r'trained_models\lr_model.joblib')

#print('Parameters currently in use:\n')
#pprint(loaded_model.get_params())

# Change hyper-params 

model = loaded_model

# By setting this hyper parametre, we actually lose accuracy
model.set_params()# positive=True


pprint(loaded_model.get_params())

df = pd.read_csv(r"path\to\data_files\cleansed_data1.csv")
df1 = df.copy()

# Not needed for the model + and what we want to predict
X = df1.drop(columns=['country', '2022'])
# Target on y axis
y = df1['2022']
features_list = df.columns.tolist()

# split the data into train and test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Fit the model
model.fit(X_train, y_train)
# Predictions
model_predictions = model.predict(X_test)

'''
# The average error between prediction and actual score
from sklearn.metrics import mean_absolute_percentage_error, r2_score
# We are going to compare what it predicts on the x axis to what it actually is (the y axis) 
model_mape = mean_absolute_percentage_error(y_test, model_predictions)
print(f'mean_absolute_percentage_error: {model_mape}')

model_r2 = r2_score(y_test, model_predictions)
print(f'R squared: {model_r2}')
'''

'''Find importances'''
# Calculate importance of each number
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
# Compute the feature importances using permutation importance
result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42)

importances = result.importances_mean

# Plot the feature importances
fig, ax = plt.subplots()
ax.bar(range(len(importances)), importances)
ax.set_xticks(range(len(importances)))
ax.set_xticklabels(X.columns)
ax.set_title("Feature importances by permutation")
ax.set_ylabel("Importance score")
plt.show()