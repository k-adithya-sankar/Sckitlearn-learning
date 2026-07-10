import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score 
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
import numpy as np
diabetes=load_diabetes()
x=diabetes.data[:,[2]]
y=diabetes.target
x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.2,random_state=42
)
model=LinearRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mean_squared_error(y_test,y_pred))
r2=r2_score(y_test,y_pred)
print(mae)
print(mse)
print(rmse)
print(r2)
print(model.coef_)
print(model.intercept_)