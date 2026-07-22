from sklearn.datasets import load_breast_cancer
from sklearn.metrics import *
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
cancer=load_breast_cancer()
x=cancer.data
y=cancer.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=GradientBoostingClassifier(n_estimator=100,random_state=42,learning_rate=0.1,max_depth=3)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))