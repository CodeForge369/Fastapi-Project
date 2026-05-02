from fastapi import FastAPI, File, UploadFile, HTTPException
import tensorflow as tf
import numpy as np
import shutil
from pathlib import Path
from tensorflow.keras.utils import load_img, img_to_array

app=FastAPI()
model=tf.keras.models.load_model("Monkey_Species2.keras")

UPLOAD_DIR=Path("uploads")
UPLOAD_DIR.mkdir(parents=True,exist_ok=True)

MONKEY_CLASSES = [
    "Mantled Howler",           
    "Patas Monkey",             
    "Bald Uakari",              
    "Japanese Macaque",         
    "Pygmy Marmoset",           
    "White Headed Capuchin",    
    "Silvery Marmoset",         
    "Common Squirrel Monkey",   
    "Black Headed Night Monkey",
    "Nilgiri Langur"            
]

@app.post("/predict_monkey/")
async def predict_monkey(file: UploadFile=File(...)):
    if file.content_type not in ['image.png', 'image/jpeg','image/webp']:
        raise HTTPException(status_code=400,detail="Only image files allowed")
    
    destination=UPLOAD_DIR/file.filename
    
    try:
        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        test_image = load_img(destination, target_size=(224, 224))
        test_image = img_to_array(test_image)
        test_image = test_image / 255.0
        test_image = np.expand_dims(test_image, axis=0)
        
        prediction=model.predict(test_image)
        predicted_class_index=np.argmax(prediction[0])
        predict_class=MONKEY_CLASSES[predicted_class_index]
        confidence=np.max(prediction[0])*100
        
        return{
            "Prediction": predict_class,
            "Confidence": f"{confidence:.2f}%"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
            
        
            
    