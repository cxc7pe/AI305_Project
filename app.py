from flask import Flask
from flask import request
from flask import jsonify
import joblib
import pandas as pd

app = Flask(__name__)

price_model = joblib.load('models/price_model.joblib')

class_model = joblib.load('models/classification_model.pkl')
class_encoder = joblib.load('models/classification_encoder.pkl')
class_scaler = joblib.load('models/classification_scaler.pkl')
class_median = joblib.load('models/classification_engine_median.pkl')

numerical = ['Year', 'Engine_Size', 'Mileage']
price_categorical = ['Make', 'Type', 'Origin', 'Color', 'Options', 'Fuel_Type', 'Gear_Type', 'Region']
class_categorical = ['Make', 'Type', 'Origin', 'Color', 'Fuel_Type', 'Options', 'Region', 'Negotiable']

@app.route('/predict_price', methods = ['POST'])
def predict_price():
    car = pd.DataFrame([request.get_json()])
    prediction = price_model.predict(car[numerical + price_categorical])
    return jsonify({'Price': round(float(prediction[0]))})

@app.route('/predict_class', methods = ['POST'])
def predict_class():
    car = pd.DataFrame([request.get_json()])
    car['Engine_Size'] = car['Engine_Size'].fillna(class_median)
    encoded = class_encoder.transform(car[class_categorical])
    X = pd.concat([car[numerical], pd.DataFrame(encoded, columns = class_encoder.get_feature_names_out())], axis = 1)
    X[numerical] = class_scaler.transform(X[numerical])
    prediction = class_model.predict(X)
    return jsonify({'Gear_Type': str(prediction[0])})

if __name__ == '__main__':
    app.run(host = '0.0.0.0', port = 5000)