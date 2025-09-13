from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import lightgbm as lgb
import pickle

app = Flask(__name__)
CORS(app)

# Load your trained model
model = lgb.LGBMClassifier()
df = pd.read_csv("Crop_recommendation_cleaned.csv")
X = df.drop('label', axis=1)
y = df['label']
model.fit(X, y)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    # Extract features from request
    features = [data['N'], data['P'], data['K'], data['temperature'], data['humidity'], data['ph'], data['rainfall']]
    sample = pd.DataFrame([features], columns=['N','P','K','temperature','humidity','ph','rainfall'])
    prediction = model.predict(sample)
    return jsonify({'crop': prediction[0]})

if __name__ == '__main__':
    app.run(debug=True)