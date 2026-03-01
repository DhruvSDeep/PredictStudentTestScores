# %%
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns
import os
import numpy
import sklearn
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
import sklearn.model_selection as skms

import xgboost as xgb
from xgboost import XGBRegressor

import lightgbm
from lightgbm import LGBMRegressor

import warnings
warnings.filterwarnings('ignore')


# %%
pd.set_option('display.max_columns', None)
dfTrain = pd.read_csv("./train.csv")
dfTrain.head()


# %%
def preProc (d):
    if "id" in list(d):
        d = d.drop("id",axis = 1)
    mapping = {'yes':1,'no':0}
    d["internet_access"] = d["internet_access"].map(mapping)
    return(d)



xTrain = preProc(dfTrain).drop("exam_score", axis = 1)
yTrain = dfTrain["exam_score"]

xTrain, xTrainTest, yTrain, yTrainTest = skms.train_test_split(xTrain, yTrain, test_size = 0.05, train_size = 0.95, random_state = 4000)
dfTest = pd.read_csv("./test.csv")
xTest = preProc(dfTest)

# %%

categorical_cols = ['gender', 'course', 'sleep_quality', 'study_method', 'facility_rating', 'exam_difficulty']
numeric_cols = ['age', 'study_hours', 'class_attendance', 'sleep_hours']


preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numeric_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
], remainder='passthrough', force_int_remainder_cols=False)  

# %%
from sklearn.pipeline import Pipeline
#from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor


model = Pipeline([
    ('preprocess', preprocessor),
    ('regressor', XGBRegressor(
        n_estimators=200,
        max_depth=100,
        random_state=4000,
        n_jobs=-1
    ))
])  


# %%
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_distributions = {
    'regressor__n_estimators': randint(500, 800),
    'regressor__max_depth': randint(3, 15),
    'regressor__learning_rate': uniform(0.01, 0.2),
    'regressor__subsample': uniform(0.6, 0.4),
    'regressor__colsample_bytree': uniform(0.6, 0.4)
}

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_distributions,
    n_iter=125,
    cv=5 ,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    random_state=4000,
    verbose=1
)

random_search.fit(xTrain, yTrain)
best_model = random_search.best_estimator_
print(random_search.best_params_)

# %%
model.fit(xTrain, yTrain)
model = best_model
yTrainTestPred = best_model.predict(xTrainTest)



from sklearn.metrics import mean_squared_error
mse = mean_squared_error(yTrainTest, yTrainTestPred)
rmse = np.sqrt(mse)

print("Mean Squared Error:", mse)
print("Root Mean Squared Error:", rmse)

# %%
yTest = model.predict(xTest)
a = yTest.reshape(len(yTest), 1)
b = numpy.asarray(dfTest['id']).reshape(len(yTest), 1)
numpy.savetxt("yTest.csv", numpy.concatenate((b,a),axis = 1),header = 'id,exam_score', delimiter=",", comments='', fmt='%.0f')

yTestCsv = pd.read_csv("./yTest.csv")



