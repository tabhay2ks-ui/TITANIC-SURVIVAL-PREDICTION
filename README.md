# 🚢 Titanic Survival Prediction

A Machine Learning web application that predicts whether a passenger would have survived the Titanic disaster based on passenger information. The application is built using **Python, Scikit-learn, Pandas, and Streamlit**.

## 📌 Project Overview

The Titanic Survival Prediction project uses supervised Machine Learning to predict passenger survival.

A Random Forest Classifier is trained using the Titanic dataset. The trained model is integrated into a Streamlit web application where users can enter passenger details and receive a survival prediction.

## 🎯 Objectives

- Analyze and understand the Titanic dataset.
- Perform data cleaning and preprocessing.
- Handle missing values.
- Apply categorical feature encoding.
- Train and evaluate Machine Learning models.
- Build an interactive prediction application.
- Deploy the application using Streamlit Community Cloud.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | Data visualization |
| Scikit-learn | Machine Learning and preprocessing |
| Joblib | Saving and loading the trained model |
| Streamlit | Web application development |
| GitHub | Version control and project hosting |

## 📂 Project Structure

```text
TITANIC-SURVIVAL-PREDICTION/
│
├── app.py
├── requirements.txt
├── README.md
│
├── models/
│   └── titanic_model.pkl
│
├── Titanic-Dataset.csv
│
├── pipelining.ipynb
├── Analyzing_data.ipynb
├── Handling_Missing_Value.ipynb
└── Feature_Encoding_and_training_model.ipynb
```

## 📊 Dataset Features

The model uses the following seven input features:

| Feature | Description |
|---|---|
| Pclass | Passenger ticket class (1, 2, or 3) |
| Age | Passenger's age |
| SibSp | Number of siblings or spouses aboard |
| Parch | Number of parents or children aboard |
| Fare | Passenger ticket fare |
| Sex | Passenger's gender |
| Embarked | Port of embarkation |

**Target variable:** `Survived`

- `0` – Did not survive
- `1` – Survived

## ⚙️ Machine Learning Workflow

1. **Data Collection:** Load the Titanic dataset.
2. **Exploratory Data Analysis:** Analyze passenger information and survival patterns.
3. **Data Cleaning:** Remove unnecessary columns and handle missing values.
4. **Feature Engineering:** Select relevant numerical and categorical features.
5. **Preprocessing:**
   - Numerical missing values are filled using the median.
   - Categorical missing values are filled using the most frequent value.
   - One-Hot Encoding is applied to categorical features.
6. **Model Training:** Train Logistic Regression and Random Forest models.
7. **Hyperparameter Tuning:** Apply GridSearchCV to optimize the Random Forest model using F1-score.
8. **Model Saving:** Save the best Random Forest pipeline using Joblib.
9. **Deployment:** Integrate the trained model into a Streamlit web application.

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/tabhay2ks-ui/TITANIC-SURVIVAL-PREDICTION
```

### 2. Navigate to the project directory

```bash
cd titanic-survival-prediction
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

### 5. Open the application

Visit:

```text
http://localhost:8501
```

## 💻 Application Features

- Interactive passenger information form.
- Passenger class selection.
- Gender and age inputs.
- Family information inputs.
- Ticket fare input.
- Embarkation port selection.
- Real-time survival prediction.
- Survival probability display.

## 🧠 Model Information

**Selected Model:** Random Forest Classifier

The Random Forest model is trained within a Scikit-learn Pipeline that combines preprocessing and classification.

Hyperparameter tuning is performed using GridSearchCV with five-fold cross-validation and F1-score as the evaluation metric.

The complete trained pipeline is saved as:

```text
models/titanic_model.pkl
```

This allows the application to apply the same preprocessing steps automatically when making predictions.

## 🌐 Deployment

The application can be deployed using **Streamlit Community Cloud**.

1. Upload the project files to GitHub.
2. Visit https://titanic-survival-prediction-6.streamlit.app/
3. Connect your GitHub account.
4. Select your Titanic project repository.
5. Set the main file path to `app.py`.
6. Deploy the application.

## 📦 Dependencies

The main dependencies are:

```text
streamlit
pandas
numpy
scikit-learn==1.6.1
joblib
```

## 🔮 Future Improvements

- Improve model performance through additional feature engineering.
- Compare additional classification algorithms.
- Add interactive data visualizations.
- Improve the application's user interface.
- Add model evaluation metrics and confusion matrix.
- Expand the application with more detailed passenger insights.

## 👨‍💻 Author

**Abhay Tiwari**

Machine Learning Project – Titanic Survival Prediction

## 📄 License

This project is developed for educational and learning purposes.
