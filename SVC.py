from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.svm import SVC
from sklearn.metrics import *
from sklearn.preprocessing import StandardScaler
cancer=load_breast_cancer()
x=cancer.data
y=cancer.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
scale=StandardScaler()
x_trains=scale.fit_transform(x_train)
x_tests=scale.transform(x_test)
model=SVC(kernel='rbf',probability=True,random_state=42)
model.fit(x_trains,y_test)
y_pred=model.predict(x_tests)
y_prob=model.predict_proba(x_tests)[:,1]
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision :", precision_score(y_test, y_pred))
print("Recall :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("ROC AUC :", roc_auc_score(y_test, y_prob))