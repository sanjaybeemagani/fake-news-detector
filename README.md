# Fake News Detector

A Streamlit application that detects whether a news article or headline is real or fake using machine learning.

The app preprocesses the entered text and compares predictions from three trained models:

- Naive Bayes
- Support Vector Machine (SVM)
- Logistic Regression

## Features

- Interactive Streamlit interface
- Text cleaning and stop-word removal
- TF-IDF feature extraction
- Model selection at prediction time
- Prediction label and confidence score

## Project Structure

- `app.py` - Streamlit web application
- `fake_news_detection_notebook.ipynb` - Data preparation, model training, evaluation, and model serialization
- `prepare_data.py` - Combines `True.csv` and `Fake.csv` into one labeled dataset
- `Steps.txt` - Basic instructions for launching the app
- `news.txt` - Sample news text

## Requirements

- Python 3.9 or newer
- Jupyter Notebook
- The following Python packages:
  - streamlit
  - pandas
  - nltk
  - scikit-learn
  - joblib

Install the dependencies:

```bash
pip install streamlit pandas nltk scikit-learn joblib jupyter
```

## Prepare the Data and Train the Models

The application expects serialized model and vectorizer files that are intentionally excluded from Git.

1. Obtain the source `True.csv` and `Fake.csv` datasets and place them in the project root.
2. Combine them into a labeled dataset:

   ```bash
   python prepare_data.py
   ```

   This creates `fake_or_real_news.csv`, with label `0` for real news and label `1` for fake news.

3. Open `fake_news_detection_notebook.ipynb` in Jupyter Notebook or JupyterLab.
4. Run all cells. The notebook trains the models and creates:
   - `vectorizer.pkl`
   - `naive_bayes_model.pkl`
   - `svm_model.pkl`
   - `logistic_model.pkl`

## Run the App

Start Streamlit from the project directory:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, enter a news headline or article, choose a model, and select **Detect**.
