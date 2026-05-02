from fastapi import FastAPI, File, UploadFile, HTTPException
import tensorflow as tf
import numpy as np
import shutil
from pathlib import Path
from tensorflow.keras.utils import load_img, img_to_array

app = FastAPI()
model = tf.keras.models.load_model('cat_dog.keras')

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

@app.post("/save-image/")
async def save_image(file: UploadFile = File(...)):
    # Validate file type
    if file.content_type not in ["image/png", "image/jpeg", "image/webp"]:
        raise HTTPException(status_code=400, detail="Only image files allowed")

    destination = UPLOAD_DIR / file.filename

    try:
        # 1. Save file FIRST, then close the buffer
        with destination.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        # ✅ File is fully written here, safe to read

        # 2. Preprocess
        test_image = load_img(destination, target_size=(64, 64))
        test_image = img_to_array(test_image)
        test_image = test_image / 255.0
        test_image = np.expand_dims(test_image, axis=0)

        # 3. Predict
        result = model.predict(test_image)
        output = "Cat" if result[0][0] < 0.5 else "Dog"

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return {"info": f"File saved to {destination}", "output": output}