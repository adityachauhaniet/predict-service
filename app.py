from flask import Flask, request, jsonify
import pickle
import json
import numpy as np

# Create Flask app
app = Flask(__name__)


# -------------------------LOAD TRAINED ML MODELS---------------------------------

# Load Random Forest model
with open("./models/rf_model.pkl", "rb") as f:
    rf_model = pickle.load(f)

# Load Naive Bayes model
with open("./models/nb_model.pkl", "rb") as f:
    nb_model = pickle.load(f)

# Load Support Vector Machine model
with open("./models/svm_model.pkl", "rb") as f:
    svm_model = pickle.load(f)


# ---------------------------LOAD UTILITY FILES-------------------------------

# Load encoded disease names (index → disease)
with open("./utils/encoder_classes.json", "r") as f:
    encoder_classes = json.load(f)

# Load symptom index mapping (symptom → index number)
with open("./utils/symptom_index.json", "r") as f:
    symptom_index = json.load(f)

# List of all symptoms (fixed order)
symptom_list = list(symptom_index.keys())

# Total number of symptoms
input_size = len(symptom_list)


# --------------------------PREDICTION API ENDPOINT--------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    # Receive JSON data from user
    data = request.json

    # Fetch symptoms list sent by user
    user_symptoms = data.get("symptoms", [])

    # Create zero vector for all symptoms (initially all 0)
    input_vector = [0] * input_size

    # Mark user's symptoms as 1 in the vector
    for symptom in user_symptoms:
        if symptom in symptom_index:     # Ensure symptom is valid
            idx = symptom_index[symptom] # index of symptom
            input_vector[idx] = 1        # Mark as present

    # Convert to NumPy array (ML models need 2D array)
    input_vector = np.array(input_vector).reshape(1, -1)

    # Predict disease using all three models
    rf_pred = encoder_classes[rf_model.predict(input_vector)[0]]
    nb_pred = encoder_classes[nb_model.predict(input_vector)[0]]
    svm_pred = encoder_classes[svm_model.predict(input_vector)[0]]

    # Majority voting — find final output
    preds = [rf_pred, nb_pred, svm_pred]
    final_pred = max(set(preds), key=preds.count)

    # Return JSON response
    return jsonify({
        "Random Forest": rf_pred,
        "Naive Bayes": nb_pred,
        "SVM": svm_pred,
        "Final Prediction": final_pred
    })

# Run Flask server
if __name__ == "__main__":
    app.run(debug=True)
