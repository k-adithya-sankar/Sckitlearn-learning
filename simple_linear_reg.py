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
# random_state is just a tool that clones how the computer picks numbers from that spreadsheet.
#=================================================================================================
# Here is exactly what happens to your data step-by-step:
# Step 1: Picking a random sample
# The computer needs to grab 10 random rows from your spreadsheet to build a mini-test. It closes its eyes, reaches in, and pulls out 10 rows.
# Without random_state: It grabs rows [3, 15, 22, 44, 51, 68, 72, 80, 91, 99].

# If you run the code again, it grabs rows [1, 8, 14, 33, 45, 50, 61, 79, 88, 92].

# Because it grabbed completely different data rows the second time, your results change.

# Step 2: Enter random_state=42
# Now you add random_state=42 to your code.

# The computer closes its eyes, reaches in, and pulls out 10 random rows: [5, 12, 19, 31, 47, 55, 62, 77, 83, 95].

# If you run the code tomorrow, it pulls out: [5, 12, 19, 31, 47, 55, 62, 77, 83, 95].

# If you send the code to a friend, their computer pulls out: [5, 12, 19, 31, 47, 55, 62, 77, 83, 95].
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