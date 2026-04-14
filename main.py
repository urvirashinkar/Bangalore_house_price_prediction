from flask import Flask, render_template, request
import pandas as pd
import pickle
import numpy as np


app = Flask(__name__)
data = pd.read_csv('Cleaned_data.csv')
pipe = pickle.load(open('RidgeModel.pkl', 'rb'))

@app.route('/')
def index():
    location = sorted(data['location'].unique())
    return render_template('index.html', location=location, prediction_text=None)

@app.route('/predict', methods=['POST'])
def predict():
    location = request.form.get('location')
    sqft = float(request.form.get('sqft'))
    bath = int(request.form.get('bath'))
    bhk = int(request.form.get('bhk'))

    input = pd.DataFrame(
        [[location, sqft, bath, bhk]],
        columns=['location', 'total_sqft', 'bath', 'bhk']
    )

    prediction = pipe.predict(input)[0] * 100000

    # format nicely
    output = f"Estimated Price: ₹ {round(prediction, 2):,}"

    # send back to same page
    locations = sorted(data['location'].unique())

    return render_template(
        'index.html',
        location=locations,
        prediction_text=output
    )

if __name__ == '__main__':
    app.run(debug=True)
