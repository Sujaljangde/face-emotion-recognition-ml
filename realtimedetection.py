import cv2
import numpy as np
from tensorflow.keras.models import model_from_json, load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Try to load full model from .h5 first (common when model was saved with model.save())
model = None
try:
    model = load_model("facialemotionmodel.h5")
    print("Model loaded successfully from facialemotionmodel.h5")
except Exception:
    # Fallback: load architecture from JSON and weights from .h5
    try:
        with open("facialemotionmodel.json", "r") as json_file:
            loaded_model_json = json_file.read()
        model = model_from_json(loaded_model_json)
        model.load_weights("facialemotionmodel.h5")
        print("Model loaded successfully from JSON + weights")
    except Exception as e:
        # Re-raise after printing to make debugging in-terminal easier
        print("Failed to load model from .h5 or JSON + weights:\n", str(e))
        raise

# Define emotion labels (update according to your training)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Start video capture
cap = cv2.VideoCapture(0)

# Load Haarcascade for face detection
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)
        roi = roi_gray.astype('float') / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)
        
        prediction = model.predict(roi)[0]
        label = emotion_labels[prediction.argmax()]
        
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    cv2.imshow('Emotion Detector', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
