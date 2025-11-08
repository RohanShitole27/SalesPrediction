# app.py - Flask Backend with scikit-learn Linear Regression
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os
import numpy as np

app = Flask(__name__)
CORS(app)

# Global variables
model = None
feature_names = []
target_name = ''
model_metrics = {}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'model_trained': model is not None})

@app.route('/train', methods=['POST'])
def train_model():
    global model, feature_names, target_name, model_metrics
    try:
        data = request.get_json()
        if 'csv_data' not in data:
            return jsonify({'error': 'No CSV data provided'}), 400

        from io import StringIO
        df = pd.read_csv(StringIO(data['csv_data']))

        if len(df) < 5:
            return jsonify({'error': 'Need at least 5 rows for training'}), 400

        # Extract features and target
        feature_names = df.columns[:-1].tolist()
        target_name = df.columns[-1]
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values

        # Train model
        model = LinearRegression()
        model.fit(X, y)

        # Metrics
        y_pred = model.predict(X)
        model_metrics = {
            'r2_score': float(r2_score(y, y_pred)),
            'mae': float(mean_absolute_error(y, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y, y_pred))),
            'samples': len(y)
        }

        # Save model
        joblib.dump(model, 'trained_model.pkl')

        return jsonify({
            'success': True,
            'features': feature_names,
            'target': target_name,
            'metrics': model_metrics
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict', methods=['POST'])
def predict():
    global model, feature_names, target_name
    try:
        data = request.get_json()
        if model is None:
            if os.path.exists('trained_model.pkl'):
                model = joblib.load('trained_model.pkl')
            else:
                return jsonify({'error': 'Model not trained yet'}), 400

        features = data.get('features')
        X_input = [[features[name] for name in feature_names]]
        prediction = model.predict(X_input)[0]

        return jsonify({
            'success': True,
            'prediction': float(prediction),
            'target': target_name
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model-info')
def model_info():
    if model is None:
        if os.path.exists('trained_model.pkl'):
            loaded_model = joblib.load('trained_model.pkl')
        else:
            return jsonify({'error': 'No trained model found'}), 400
    else:
        loaded_model = model

    return jsonify({
        'features': feature_names,
        'target': target_name,
        'coefficients': {
            'coefficients': dict(zip(feature_names, loaded_model.coef_)),
            'intercept': float(loaded_model.intercept_)
        },
        'metrics': model_metrics
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
