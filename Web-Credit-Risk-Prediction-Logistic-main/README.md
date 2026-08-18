# Credit Risk Classifier

This project predicts whether a loan applicant falls under **Low Credit Risk** or **High Credit Risk** using a **Logistic Regression** model. It comes with an interactive **Streamlit** app where you can plug in applicant details and instantly get a risk prediction with probability scores.

## 📌 Overview

Assessing credit risk is essentially a binary classification task — helping figure out how risky it is to approve a loan for someone based on their financial profile.

This project relies on three applicant-level features:

* **Income**
* **Credit Score**
* **Loan Amount**

Based on these, the model outputs:

* `0` → **Low Credit Risk**
* `1` → **High Credit Risk**

A Streamlit-based UI ties everything together, letting users input applicant data and view predictions, probabilities, model performance stats, and dataset details.

---

## ⚙️ Working Mechanism

The pipeline starts by reading `credit_risk_dataset.csv` and separating features from the target label. The dataset is split 80:20 for training and testing using stratified sampling. Since income, credit score, and loan amount are on very different numeric scales, **StandardScaler** is applied to normalize them before training.

A **Logistic Regression** model is then fit on the scaled training data. Both the trained model and the scaler are saved with Joblib. The Streamlit app loads these saved artifacts, scales any new applicant input the same way, and generates a prediction — showing probabilities for both Low and High risk categories.

---

## 🛠️ Stack Used

* **Python**
* **Pandas**
* **Scikit-learn**
* **Joblib**
* **Streamlit**
* **Logistic Regression**
* **StandardScaler**

---

## 🔍 Capabilities

### ML Side

* Logistic Regression based binary classifier
* Trained on a 500-record dataset
* 80/20 stratified train-test split
* StandardScaler for feature normalization
* Model persistence via Joblib
* Evaluation using Accuracy, Precision, Recall, F1
* Confusion Matrix generation

### App Side

* Clean, centered input form
* Fields for Income, Credit Score, Loan Amount
* One-click sample applicant data
* Reset form option
* Displays predicted risk class
* Shows Low Risk and High Risk probabilities
* Applicant info summary
* Model info and performance section
* Confusion matrix view
* Dataset preview and stats
* Wide, responsive layout

---

## 📊 About the Dataset

A synthetic dataset with **500 records** is used for this project.

| Column        | Meaning                  |
| ------------- | ------------------------- |
| `Income`      | Applicant's income        |
| `CreditScore` | Applicant's credit score  |
| `LoanAmount`  | Requested loan amount     |
| `Risk`        | Target label               |

### Label Mapping

| Value | Meaning          |
| ----: | ----------------- |
|   `0` | Low Credit Risk    |
|   `1` | High Credit Risk   |

---

## 🤖 Why Logistic Regression

Since this is a binary classification problem (Low vs High risk), Logistic Regression fits naturally — it estimates the probability of an applicant belonging to either risk class.

### Handling Feature Scale Differences

Income, credit score, and loan amount don't share the same numeric range, so scaling is essential before training:

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

The exact same scaler object is reused in the Streamlit app when processing new applicant inputs, keeping everything consistent.

---

## 📁 File Structure

```text
Web-Credit-Risk-Prediction-Logistic/
│
├── app.py
├── train_model.py
├── credit_risk_dataset.csv
├── credit_risk_model.pkl
├── credit_risk_scaler.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

### What Each File Contains

| File                       | Description                         |
| --------------------------- | ------------------------------------ |
| `app.py`                    | The Streamlit web app                |
| `train_model.py`            | Handles training and evaluation      |
| `credit_risk_dataset.csv`   | The 500-record dataset               |
| `credit_risk_model.pkl`     | Saved Logistic Regression model      |
| `credit_risk_scaler.pkl`    | Saved StandardScaler object          |
| `requirements.txt`          | Python package requirements          |
| `README.md`                 | This file                            |
| `.gitignore`                | Excluded files from Git tracking     |

---

## 🚀 Getting Set Up

### Step 1: Move into the project directory

```bash
cd Web-Credit-Risk-Prediction-Logistic
```

### Step 2: Install the required packages

```bash
python -m pip install -r requirements.txt
```

---

## ▶️ Launching the App

Start the Streamlit application with:

```bash
python -m streamlit run app.py
```

It should open automatically in your default browser.

---

## 🧪 Try These Sample Values

### Example: Low Risk Applicant

```text
Income: 85000
Credit Score: 800
Loan Amount: 70000
```

Expected output:

```text
Low Credit Risk
```

### Example: High Risk Applicant

```text
Income: 30000
Credit Score: 550
Loan Amount: 220000
```

Expected output:

```text
High Credit Risk
```

> Actual prediction and probability depend on the trained model at runtime.

---

## 📈 Evaluating the Model

The app shows the following performance metrics:

* **Accuracy**
* **Precision**
* **Recall**
* **F1 Score**
* **Confusion Matrix**

Together, these give a fuller picture of model performance than accuracy alone would.

---

## 🌐 What the App Looks Like

```text
💳 Credit Risk Prediction

        Applicant Information

Income
[________________________]

Credit Score
[________________________]

Loan Amount
[________________________]

      🔍 Predict Credit Risk

          🔄 Reset Form
```

Once predicted, the app shows the risk class along with probability scores for both **Low Risk** and **High Risk**.

---

## 📚 Things I Learned Building This

This project gave me practical experience with:

* Binary classification concepts
* Logistic Regression fundamentals
* Splitting data into train/test sets
* Feature scaling and why it matters
* Using StandardScaler correctly
* Evaluating models with multiple metrics
* Accuracy, precision, recall, F1 score interpretation
* Reading confusion matrices
* Working with prediction probabilities
* Saving/loading models using Joblib
* Building ML-powered apps with Streamlit
* Connecting a backend model to a frontend interface
* Designing interactive input forms
* Structuring a complete ML project

---

## 🔮 Possible Improvements

Some ideas for extending this project further:

* Use a larger, real-world credit dataset
* Add more applicant-level features
* Compare against Random Forest or XGBoost
* Add data visualization for exploratory analysis
* Include feature importance / interpretability tools
* Strengthen input validation
* Deploy the app online for public access

---

## 👨‍💻 Author

**Kalam Khan**

Machine Learning & Python Internship Project

---

