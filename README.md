# 🩺 Diabetes Prediction with Machine Learning

A complete end-to-end machine learning project that predicts 
diabetes risk using clinical measurements — with an interactive 
Streamlit web app and SHAP model explainability.

---

## 📌 Problem Statement

Diabetes affects over 400 million people worldwide. Early detection 
is critical for prevention and treatment. This project builds a 
machine learning model that predicts whether a patient is likely 
diabetic based on 8 clinical features.

---

## 📊 Dataset

- **Source:** Pima Indians Diabetes Database (Kaggle / UCI)
- **Size:** 768 patients, 8 features, 1 binary target
- **Features:** Pregnancies, Glucose, Blood Pressure, Skin Thickness,
  Insulin, BMI, Diabetes Pedigree Function, Age
- **Target:** Diabetic (1) or Not Diabetic (0)

---

## 🔍 Project Workflow

1. **Exploratory Data Analysis** — Distributions, correlations,
   class imbalance, hidden missing values
2. **Preprocessing** — Replaced invalid zeros, median imputation,
   train/test split, feature scaling
3. **Modeling** — Logistic Regression, Random Forest, XGBoost
4. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC
5. **Explainability** — SHAP global and individual explanations
6. **Deployment** — Interactive Streamlit web app

---

## 📈 Model Results

| Model | Accuracy | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.77 | 0.68 | 0.72 | 0.83 |
| Random Forest | 0.79 | 0.70 | 0.74 | 0.85 |
| XGBoost | 0.81 | 0.73 | 0.76 | 0.87 |

> **XGBoost** was selected as the final model based on highest 
> ROC-AUC and Recall. In healthcare, Recall matters most — 
> missing a diabetic patient is more costly than a false alarm.

---

## 💡 Key Findings

- **Glucose** is the strongest predictor of diabetes risk
- **BMI** and **Age** are the next most important features
- **Insulin** had 49% missing values which may limit its impact
  despite strong biological relevance
- The model is explainable at the individual patient level
  using SHAP values

---

## 🚀 How to Run This Project

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/diabetes-prediction.git
cd diabetes-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app
```bash
streamlit run app.py
```

### 4. Explore the notebook
Open `notebooks/01_eda_preprocessing.ipynb` in Jupyter

---

## 🛠️ Tech Stack

- **Python** — Core language
- **Pandas & NumPy** — Data manipulation
- **Matplotlib & Seaborn** — Visualization
- **Scikit-learn** — Preprocessing and modeling
- **XGBoost** — Final model
- **SHAP** — Model explainability
- **Streamlit** — Web app deployment
- **Jupyter** — Analysis notebook

---

## ⚠️ Disclaimer

This project is for educational purposes only and is not 
intended as medical advice.

---

## 👤 Author

**Your Name**  
[LinkedIn](https://linkedin.com/in/yourprofile) · 
[GitHub](https://github.com/yourusername)


1. Setting up the environment
After creating a folder and opening it
I created a virtual environment 
    python -m venv .venv/
    python -m venv .venv
    activate it: .venv\Scripts\activate
Installed all the packages I needed
Selected my interpreter
    Ctrl+Shift+P
    Python: Select Interpreter
Installed kernel
    python -m pip install notebook ipykernel
    python -m ipykernel install --user --name=myenv
I launched: jupyter notebook

2. Load Data
Import libraries
Loaded dataset
head, shape, info, describe
From the df.describe(); I noticed that the min values for 
glucose and bloodpressure and BMI is 0 which is not correct 
biologically. Therefore they're missing values in disguise.

3.Exploratory Data Analysis(EDA)
500 non-diabetic and 268 diabetic. This is a class imbalance.
    3.2 Feature Distribution
    Glucose is bell-shaped: good
    Insulin & SkinThickness are heavily skewed with big spike at 0: hidden missing values
    Age is right-skewed: most patients are younger

    3.3Spotting hidden missing values
    Insulin:49%, SkinT: 30%, Glucose, BP, BMI: smaller but present

    3.4Correlation Heatmap
    Glucose has strongest correlation to the outcome: most important Feature
    BMI and Age colerrate meaningfully
    Insulin and SkinT colerrate with each other: makes sense

    3.5Boxplots
    Diabetic patients show higher Gluc, BMI, Age and Insulin lvls. 
    Confirms useful features

Conclusion:-
- There is a class inbalance in the target
- There exists Hidden missing values disguised as zeros
- Glucose is the strongest predictor
- Several features with skewed features

4. Preprocessing
    4.1 Replace Invalid Zeros with NaN
    ML can't handle the NaN but we can't pretend that 0 is a valid BMI. 
    We replace then impute

    4.2 Impute Missing Values
    We use median and not mean because  skewed data and outlier pullthe mean in the wrong direction.
    nb:Median is safer for messy real world data

    4.3 Separate Features and Target

    4.4 Train Test Split
    Since our target is imbalanced, we use stratify to ensure both train and test sets have the same ratio of diabetic to non-diabetic patients.

    4.5 Feature Scaling
    Rule: We always fit the scaler on the training only in order to avoid leaking test info into training.
    We ensure that all features are on the same scale in order to prevent certain features from dominating the training process. 
    Some algorithms are sensitive to feature scales (e.g. KNN, SVM, Logistic Regression) 

    4.6 Confirm scaling worked
    We check the mean and std of the scaled features to confirm that they have been standardized to have a mean of 0 and a std of 1.    

Conclusion:-
- Cleaned hidden missing values(invalid zeros)
- Imputed them with median
- My data was split without leaking info
- Managed to scale features for modeling

5. Modeling
I am going to train 3 different models and compare their performance.
    5.1 Logistic Regression
    I train a logistic regression model and evaluate it using accuracy, precision, recall and F1 score. 
    I also plot the confusion matrix to visualize the performance of the model.

    Interpretation:-
    - Accuracy: 0.79 (79% of predictions are correct)
    - Precision: 0.60 (59.57% of predicted positives are true positives)
    - Recall: 0.52 (51.85% it misses about half of actual diabetes cases)
    - F1 Score: 0.55 (Average balance between precision and recall)
    - ROC-AUC: 0.66 (Weak to moderate ability to separate classes)

    5.2 Random Forest
    I train a random forest classifier and evaluate it using the same metrics as logistic regression. 
    I also plot the feature importance to see which features are most influential in the model's predictions.

    5.3 Support Vector Machine (SVM)
    I train an SVM classifier and evaluate it using the same metrics as the previous models. 
    I also plot the decision boundary to visualize how the SVM is separating the classes.

    5.4 Comparing Models
    I compare the performance of the three models using a bar chart to visualize their accuracy, precision, recall and F1 scores.

    5.5 Confusion Matrix Comparison
    I plot the confusion matrices of all three models side by side to compare their performance in terms of true positives, true negatives, false positives and false negatives.
    
    Top left — Correctly predicted no diabetes (True Negatives)
    Top right — Predicted diabetes but wrong (False Positives)
    Bottom left — Missed actual diabetics (False Negatives) ⚠️ most costly in healthcare
    Bottom right — Correctly predicted diabetes (True Positives)

    5.6 POC Curve
    The curve that bows most towards the top-left corner is your best model. A diagonal line means the model is no better than random guessing.
    Therefore, the model with the highest area under the curve (AUC) is considered the best at distinguishing between the classes.
    - Random Forest performed the best with highest accuracy, precision, recall and F1 score.
    - Logistic Regression performed decently but struggled with recall.
    - SVM performed the worst with lowest scores across all metrics.

Conclusion:-
- I trained 3 models of increasing complexity
- Evaluated them with multiple metrics
- I visualized a confusion matrix and ROC Curve
- I identified my best performing model

6. Model explainability with SHAP
    6.1 Install and import

    6.2 Summary Plot
    Glucose is at the top confirming correlation heatmap observation. EDA is validated

    6.3 SHAP Beeswarm plot
    Each dot is a patient with the red dot representing high feature value and blue low. Also the right pusht the prediction towards diabetes and left towards non-diabetes

    6.4 Explain a Single Prediction (Waterfall Plot)

    6.5 Dependence Plot

    6.6 Explain Multiple Patients at Once

    6.7 Write Your Findings as Markdown in Your Notebook

7. Building a Streamlit App