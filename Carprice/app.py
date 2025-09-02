
from flask import Flask, request, jsonify
import joblib
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load your saved model
model = joblib.load("ridge_model.pkl")


@app.route('/')
def home():
    return "Flask model API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    # get JSON data from request
    data = request.get_json()
    
    # convert JSON into DataFrame (1 row of input)
    df = pd.DataFrame([data])
    
    # make prediction
    prediction = model.predict(df)[0]
    
    # return result
    return jsonify({'prediction': float(prediction)})

if __name__ == '__main__':
    app.run(debug=True)

