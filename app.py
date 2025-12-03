from flask import Flask,render_template,request
from sklearn.preprocessing import LabelEncoder
import pickle
from db import create
import pandas as pd
import numpy as np
app=Flask(__name__)


model=pickle.load(open('churn.pkl','rb'))

encoder=pickle.load(open('encoder.pkl','rb'))

df=pd.read_csv("customer.csv")




@app.route('/')
def hello():
    return render_template("index.html")

@app.route("/predict",methods=['POST'])
def func():
    name=request.form.get('name')
    id=request.form.get('id')

    data={
        "name":name,
        "id":id
    }
    create(data)

    input_data=[]
    for col in df.drop('Exited',axis=1).columns:
         value=request.form.get(col)

         if col in encoder:
            enc = encoder[col]
            value = enc.transform([value])[0]

         else:
             value=float(value)
         input_data.append(value)

    final_input=np.array(input_data).reshape(1,-1)
    prediction=model.predict(final_input)[0]


    result = "Customer Will Churn" if prediction == 1 else "Customer Will Stay"
    return render_template('index.html',result=result)
    
if __name__=="__main__":
    app.run(debug=True)