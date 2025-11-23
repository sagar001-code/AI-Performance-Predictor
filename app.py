from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = [
            int(request.form['Student_Age']),
            int(request.form['Sex']),
            int(request.form['Graduated_Highschool_Type']),
            int(request.form['Scholarship_Type']),
            int(request.form['Additional_Work']),
            int(request.form['Regular_Study_Hours']),
            int(request.form['Discussion']),
            int(request.form['Lab_Practical']),
            int(request.form['Attendance']),
            int(request.form['Weekly_Study_Hours'])
        ]

        final_input = np.array(features).reshape(1, -1)
        prediction = model.predict(final_input)[0]

        grade_map = {
            1: "Fail",
            2: "Average",
            3: "Good",
            4: "Very Good",
            5: "Excellent"
        }

        predicted_text = grade_map.get(prediction, "Unknown")

        return render_template(
            "index.html",
            prediction_text=f"Predicted Student Performance: {predicted_text}"
        )

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)
