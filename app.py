from fastapi import FastAPI
main=FastAPI()
@main.get("/")
def get_data():
    return{"Hello World"}