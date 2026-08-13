# 📩 SMS Spam Detection using Machine Learning

## Project Overview

This project detects whether an SMS message is Spam or Ham using Natural Language Processing and Machine Learning.

The project follows an end-to-end machine learning workflow:

Dataset
→ Data Cleaning
→ EDA
→ Outlier Detection
→ Text Preprocessing
→ TF-IDF
→ Feature Selection
→ Model Training
→ Evaluation
→ Model Serialization
→ Streamlit Application
→ Heroku Deployment

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- NLTK
- Scikit-learn
- TF-IDF
- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM
- Streamlit
- PyCharm
- Git
- GitHub
- Heroku

---

## Dataset

SMS Spam Collection Dataset:

https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

The dataset contains SMS messages classified into:

- Ham
- Spam

---

## Machine Learning Workflow

### 1. Data Loading

The SMS dataset is loaded into Pandas.

### 2. Data Cleaning

The following operations are performed:

- Remove missing values
- Remove duplicate records
- Remove unnecessary columns
- Encode target labels

### 3. Exploratory Data Analysis

The project analyzes:

- Class distribution
- Word count
- Character count
- Sentence count
- Most frequent words
- Spam/Ham percentage

### 4. Outlier Detection

Outliers are detected using:

- Boxplots
- IQR method

The numerical text statistics are handled using IQR capping.

SMS rows are not deleted simply because they are long because a long SMS can be a valid message.

### 5. Text Preprocessing

Text preprocessing includes:

- Lowercase conversion
- HTML removal
- URL removal
- Number removal
- Punctuation removal
- Tokenization
- Stopword removal
- Porter stemming

### 6. TF-IDF

TF-IDF converts text into numerical features.

Unigrams and bigrams are used.

### 7. Feature Selection

Chi-Square feature selection is used to select the most useful TF-IDF features.

### 8. Model Training

The following models are evaluated:

- Logistic Regression
- Multinomial Naive Bayes
- Linear SVM

### 9. Evaluation

The following metrics are calculated:

- Accuracy
- Precision
- Recall
- F1 Score
- Train Accuracy
- Test Accuracy
- Train-Test Gap

The train-test gap is used to identify potential overfitting.

### 10. Model Serialization

Python pickle is used to save:

- model.pkl
- tfidf.pkl

joblib is not used.

---

## Project Structure

spam-detection-ml/

    app.py
    model.pkl
    tfidf.pkl
    requirements.txt
    Procfile
    setup.sh
    runtime.txt
    .gitignore
    README.md

---

## Running Locally

Create a virtual environment:

python -m venv venv

Activate it on Windows:

venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Run the Streamlit application:

streamlit run app.py

The application will open in the browser.

---

## Git Setup

Initialize Git:

git init

Add files:

git add .

Commit:

git commit -m "Initial spam detection ML project"

Connect your GitHub repository:

git remote add origin YOUR_GITHUB_REPOSITORY_URL

Push:

git branch -M main

git push -u origin main

---

## Heroku Deployment

Login:

heroku login

Create a Heroku application:

heroku create YOUR-APP-NAME

Add Heroku remote if required:

heroku git:remote -a YOUR-APP-NAME

Check Git status:

git status

Add all files:

git add .

Commit:

git commit -m "Prepare application for Heroku deployment"

Push:

git push heroku main

Open application:

heroku open

---

## Heroku Debugging

View logs:

heroku logs --tail

Check running processes:

heroku ps

Restart application:

heroku restart

---

## Prediction Flow

User enters SMS

↓

Streamlit receives text

↓

Text preprocessing

↓

TF-IDF transformation

↓

Feature selection

↓

Machine learning model

↓

Spam / Ham prediction

---

## Example

Input:

Congratulations! You have won a free prize. Click now to claim your reward.

Output:

SPAM MESSAGE

---

## Model Deployment

The trained model is exported from Google Colab and copied into the PyCharm project.

model.pkl contains:

- trained model
- feature selector
- label encoder

tfidf.pkl contains:

- TF-IDF vectorizer

---

## Important Design Decision

StandardScaler is not directly applied to the sparse TF-IDF matrix because mean-centering sparse matrices destroys their sparsity.

TF-IDF already provides normalized numerical representations suitable for the selected text classification models.

---

## Author

Samyak Lalan

AI/ML Project