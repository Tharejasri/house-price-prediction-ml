from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        area = float(request.form["area"])
        bedrooms = int(request.form["bedrooms"])

        if area <= 0 or bedrooms <= 0:
            raise ValueError

        prediction = model.predict([[area, bedrooms]])

        return render_template(
            "index.html",
            result=f"₹ {int(prediction[0]):,}"
        )
    except:
        return render_template(
            "index.html",
            error="Please enter valid positive numbers."
        )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
