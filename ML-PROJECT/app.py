from flask import Flask, render_template, request
import pickle
import numpy as np

from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load models
linear_model = pickle.load(open('linear_model.pkl', 'rb'))
rf_model = pickle.load(open('rf_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
lstm_model = load_model('lstm_model.h5', compile=False)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        hour = int(request.form['hour'])
        day = int(request.form['day'])
        month = int(request.form['month'])
        temp = float(request.form['temp'])
        clouds = int(request.form['clouds'])
        weather = int(request.form['weather'])
        algorithm = request.form.get('algorithm', 'random_forest')

        features = np.array([[hour, day, month, temp, clouds, weather]])
        if algorithm == 'linear':
            prediction = linear_model.predict(features)
            algorithm_name = 'Linear Regression'
        elif algorithm == 'lstm':
            scaled = scaler.transform(features)
            scaled = scaled.reshape((scaled.shape[0], 1, scaled.shape[1]))
            prediction = lstm_model.predict(scaled)
            algorithm_name = 'LSTM'
        else:
            prediction = rf_model.predict(features)
            algorithm_name = 'Random Forest'

        return render_template('index.html',
                               prediction_text=f"{algorithm_name} predicted traffic volume: {int(float(prediction[0]))}")
    except Exception as e:
        return render_template('index.html',
                               prediction_text=f"Error in input: {e}")

if __name__ == "__main__":
    app.run(debug=True)