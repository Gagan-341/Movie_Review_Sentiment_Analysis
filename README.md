# Movie Review Sentiment Analysis

A machine learning project for analyzing sentiment in IMDB movie reviews using NLP and deep learning techniques.

## Project Overview

This project builds a sentiment analysis model trained on the IMDB dataset to classify movie reviews as positive or negative. The model is deployed as a web application for real-time sentiment prediction.

## Features

- **Sentiment Classification**: Classify movie reviews as positive or negative
- **Machine Learning**: Uses AdaBoost with TF-IDF for text classification
- **Web Interface**: Streamlit web application for easy interaction
- **Model Persistence**: Pre-trained model saved as joblib file for quick loading

## Dataset

- **IMDB Dataset**: 50,000 movie reviews with binary sentiment labels (positive/negative)
- **Train-Test Split**: 80-20 split for model validation

## Project Structure

```
├── train_model.py              # Model training script
├── app.py                      # Main Flask web application
├── app2.py                     # Alternative web interface
├── MRSA.ipynb                  # Jupyter notebook - Initial analysis
├── MRSA_with_results.ipynb     # Jupyter notebook - Final results
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── ada_sentiment_model.joblib  # Pre-trained model
└── IMDB Dataset.csv           # Dataset file
```

## Dependencies

Install required packages:

```bash
pip install -r requirements.txt
```

Key libraries:
- scikit-learn (AdaBoost, TF-IDF, pipeline)
- pandas
- numpy
- Streamlit
- joblib
- wordcloud
- matplotlib

## Usage

### 1. Train the Model

```bash
python train_model.py
```

### 2. Run Web Application

```bash
streamlit run app.py
```

The app will open in your browser automatically. Streamlit defaults to `http://localhost:8501`.

Or use the alternative interface:

```bash
streamlit run app2.py
```

## Model Training

The model was trained on processed IMDB reviews with:
- Text preprocessing (tokenization, lowercase conversion, URL/HTML removal)
- TF-IDF feature extraction (unigrams + bigrams)
- AdaBoost ensemble classifier
- Decision tree base estimators
- Stratified train-test split (80-20)

## Results

- Model accuracy and performance metrics are documented in `MRSA_with_results.ipynb`
- Visualizations: sentiment distribution, word count analysis

## How to Use the Web App

1. Run the Streamlit application (streamlit run app.py)
2. Enter or paste a movie review text
3. Click "Predict Sentiment" button
4. View prediction (Positive/Negative) with confidence score and probability breakdown

## Model & Data Files

- `ada_sentiment_model.joblib` - Pre-trained AdaBoost model (included)
- `IMDB Dataset.csv` - Full 50k review dataset (optional for training with app2.py)

## License

This project is open source and available under the MIT License.

## Author

Gagan T Kottary