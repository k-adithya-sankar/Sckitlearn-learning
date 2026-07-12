from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import *
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
data=load_iris()
x=data.data
y=data.target
x=(x > x.mean(axis=0)).astype(int)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=BernoulliNB()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))