# HeartPredict AI — Heart Disease Prediction (Streamlit + VS Code)

A ready-to-run VS Code project folder converted from `Heart_Disease_Prediction.ipynb` into an interactive **Streamlit** web application powered by **Scikit-learn Logistic Regression**.

---

## Project Structure

```text
heart_disease_prediction/
├── .streamlit/
│   └── config.toml                    # Light theme matching HeartPredict AI colors
├── .vscode/
│   └── launch.json                    # One-click F5 launch in VS Code
├── data/
│   └── heart_simple.csv               # Heart disease dataset (303 rows, 6 columns)
├── models/
│   ├── logistic_regression.pkl        # Trained Logistic Regression classifier
│   ├── scaler.pkl                     # Fitted StandardScaler
│   └── metrics.json                   # Saved evaluation metrics & report
├── notebook/
│   └── Heart_Disease_Prediction.ipynb # Original Colab notebook
├── outputs/
│   ├── heart_disease_distribution.png
│   ├── age_distribution.png
│   ├── cholesterol_vs_heart_disease.png
│   └── confusion_matrix.png
├── app.py                             # HeartPredict AI Streamlit web app
├── train_model.py                     # Local training & EDA chart generator
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## How to Run in VS Code

### 1. Open the Folder in VS Code
Open **VS Code** → **File → Open Folder...** → select:
```text
C:\Users\DELL\.gemini\antigravity\scratch\heart_disease_prediction
```

### 2. Select Python Interpreter (if prompted)
Press `Ctrl + Shift + P` → type **Python: Select Interpreter** → choose Python 3.13 (or your virtual environment).

### 3. Install Dependencies (first time only)
Open the VS Code integrated terminal (`Ctrl + ~`) and run:
```powershell
py -m pip install -r requirements.txt
```
*(Use `pip install -r requirements.txt` if `python`/`pip` is already in your PATH.)*

### 4. (Optional) Re-train the Model & Regenerate Plots
The trained model is already included in `models/`, and `app.py` also auto-trains if `models/` is empty. To re-run training manually:
```powershell
py train_model.py
```

### 5. Run the Streamlit App
In the VS Code terminal, run:
```powershell
py -m streamlit run app.py
```
*(Or press **F5** in VS Code and select **Run Streamlit App (HeartPredict AI)**.)*

Streamlit will automatically open the dashboard in your browser at **http://localhost:8501**.

---

## Features Included

- **Heart Disease Prediction Tab:** Interactive patient form (`Age`, `Sex`, `Blood Pressure`, `Cholesterol`, `Maximum Heart Rate`), **Analyse & Predict** and **Reset** buttons, classification card, and Positive/Negative probability distribution bars.
- **Data Analytics & EDA Tab:** Dataset overview, target distribution, age distribution, cholesterol vs. heart disease boxplot, statistical summary, and raw dataset viewer.
- **Model Evaluation Tab:** Test-set confusion matrix (`68.85%` accuracy, `69.57%` precision, `57.14%` recall, `62.75%` F1 score), classification report, and Logistic Regression feature impact chart.

---

> **Disclaimer:** This project is an educational machine learning demonstration and is not a medical diagnosis or validated clinical risk assessment.
