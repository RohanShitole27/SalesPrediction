from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)
CORS(app)  # Allows frontend requests

# Load dataset
df = pd.read_csv("company.csv")

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    x_col = data.get('x_column')
    y_col = data.get('y_column')
    input_value = data.get('input_value')

    if not x_col or not y_col or input_value is None:
        return jsonify({'error': 'Missing input data'}), 400

    X = df[[x_col]]
    y = df[y_col]

    model = LinearRegression()
    model.fit(X, y)

    prediction = model.predict([[float(input_value)]])[0]
    return jsonify({'prediction': round(float(prediction), 2)})

if __name__ == '__main__':
    app.run(debug=True)
