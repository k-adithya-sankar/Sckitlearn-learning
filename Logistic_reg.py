from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import(accuracy_score,confusion_matrix,classification_report,precision_score,recall_score,f1_score,roc_auc_score)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
cancer=load_breast_cancer()
x=cancer.data
y=cancer.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
x_trains=scaler.fit_transform(x_train)
x_tests=scaler.transform(x_test)
model=LogisticRegression()
model.fit(x_trains,y_train)
y_pred=model.predict(x_tests)
y_prob=model.predict_proba(x_tests)[:,1]
# predict_proba()

# Returns the probability of each class.

# model.predict_proba(X_test)

# Example Output:

# [
#  [0.02, 0.98],
#  [0.85, 0.15],
#  [0.30, 0.70]
# ]

# Meaning:

# Probability of Class 0	Probability of Class 1
# 0.02	0.98
# 0.85	0.15
# 0.30	0.70
# Each row represents one sample.
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
print(accuracy_score(y_test,y_pred))
print(precision_score(y_test,y_pred))
print(recall_score(y_test,y_pred))
print(f1_score(y_test,y_pred))
print(roc_auc_score(y_test,y_pred))
print(model.coef_)
print(model.intercept_)