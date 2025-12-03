from pymongo import MongoClient

client=MongoClient("mongodb://localhost:27017/")

db=client['customer']
customer=db['customer']

def create(data):
    customer.insert_one(data)

