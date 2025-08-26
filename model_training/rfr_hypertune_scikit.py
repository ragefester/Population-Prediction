import joblib
import pandas as pd

#loaded_model = joblib.load(r'trained_models\rfr_model.joblib')
#from pprint import pprint
#print('Parameters currently in use:\n')
#pprint(loaded_model.get_params())

#model = loaded_model

'''
# Default params
ccp_alpha= 0.0,
 criterion= 'squared_error',
 max_depth= None,
 max_features= 1.0,
 max_leaf_nodes= None,
 max_samples= None,
 min_impurity_decrease= 0.0,
 min_samples_leaf= 1,
 min_samples_split= 2,
 min_weight_fraction_leaf= 0.0,
 monotonic_cst= None,
 n_estimators= 100,
 n_jobs= None,
 oob_score= False,
 random_state= None,
 verbose= 0,
 warm_start= False
'''

from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()

model.set_params(bootstrap= False, ###
 ccp_alpha= 0.0, ###
 criterion= 'squared_error', ###
 max_depth= 10, ###
 max_features= 1.0, ###
 max_leaf_nodes= None, ###
 max_samples= None, ###
 min_impurity_decrease= 0.0, ###
 min_samples_leaf= 1, ###
 min_samples_split= 2, ###
 min_weight_fraction_leaf= 0.0, ###
 #monotonic_cst= None, #Didn't like it for some reason
 n_estimators= 150, ###
 n_jobs= None, ###
 oob_score= False, ###
 random_state= 42, ### Reproducibility 
 verbose= 0, ### No effect on model, just for cmd communication
 warm_start= True) ###

df1 = pd.read_csv(r"path\to\data_files\cleansed_data2.csv")


# Not needed for the model + and what we want to predict
X = df1.drop(columns=['cca3', '2022', 'country'])
# Target on y axis
y = df1['2022']

# split the data into train and test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit the model
model.fit(X,y) #X_train, y_train

# Predictions
model_predictions = model.predict(X_test)

from sklearn.metrics import mean_absolute_percentage_error, r2_score

model_mape = mean_absolute_percentage_error(y_test, model_predictions)
print(f'mean_absolute_percentage_error: {model_mape}')

model_r2 = r2_score(y_test, model_predictions)
print(f'R squared: {model_r2}')


'''
import plotly.express as px
fig = px.scatter(x=y_test, y=model_predictions, labels={'x': 'Actual Pop', 'y': 'Predicted Pop'},  title='Random Forest Regressor Hyper-parametres Population Prediction')
fig.show()
'''


import joblib
#saving model
joblib.dump(model, r'path\to\trained_models\rfr_hypertuned_model.joblib')
