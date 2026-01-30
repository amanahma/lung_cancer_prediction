from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model ONCE
model = pickle.load(open('model (1).pkl', 'rb'))

def get_int(name):
    value = request.form.get(name)
    if value is None or value == "":
        return 0
    return int(value)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict_lung_cancer():

    try:
        data = np.array([
            get_int('GENDER'),
            get_int('AGE'),
            get_int('SMOKING'),
            get_int('ANXYELFIN'),
            get_int('PEER_PRESSURE'),
            get_int('CHRONIC_DISEASE'),
            get_int('FATIGUE'),
            get_int('ALLERGY'),
            get_int('WHEEZING'),
            get_int('ALCOHOL_CONSUMING'),
            get_int('COUGHING'),
            get_int('SHORTNESS_OF_BREATH'),
            get_int('SWALLOWING_DIFFICULTY'),
            get_int('CHEST_PAIN')
        ]).reshape(1, -1)

        prediction = model.predict(data)[0]
        result = "YES" if prediction == 1 else "NO"

        return render_template(
            'index.html',
            prediction_text=f"Lung Cancer Prediction: {result}"
        )

    except Exception as e:
        # Show error instead of crashing backend
        return render_template(
            'index.html',
            prediction_text=f"Backend Error: {str(e)}"
        )

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080, debug=True)
