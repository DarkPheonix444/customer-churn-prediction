from sklearn.preprocessing import LabelEncoder
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


df=pd.read_csv("customer.csv")
print("dataset loaded")


cat=df.select_dtypes(include=['object']).columns

encoder={}

for col in cat:
    le=LabelEncoder()
    df[col]=le.fit_transform(df[col])
    encoder[col]=le

x=df.drop('Exited',axis=1)
y=df['Exited']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

model=RandomForestClassifier(n_estimators=300,random_state=42)
model.fit(x_train,y_train)
predict=model.predict(x_test)

accuracy=accuracy_score(y_test,predict)

pickle.dump(model,open('churn.pkl',"wb"))

pickle.dump(encoder,open("encoder.pkl","wb"))

print("model savved ")