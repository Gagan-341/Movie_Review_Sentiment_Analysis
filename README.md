# Movie Review Sentiment Analysis

A machine learning project for analyzing sentiment in IMDB movie reviews using NLP and deep learning techniques.

## Project Overview

This project builds a sentiment analysis model trained on the IMDB dataset to classify movie reviews as positive or negative. The model is deployed as a web application for real-time sentiment prediction.

## Features

- **Sentiment Classification**: Classify movie reviews as positive or negative
- **Deep Learning**: Uses neural networks for text classification
- **Web Interface**: Flask-based web application for easy interaction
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
- TensorFlow/Keras
- scikit-learn
- pandas
- numpy
- Flask
- nltk

## Usage

### 1. Train the Model

```bash
python train_model.py
```

### 2. Run Web Application

```bash
python app.py
```

Then open `http://localhost:5000` in your browser to access the sentiment analysis interface.

Or use the alternative interface:

```bash
python app2.py
```

## Model Training

The model was trained on processed IMDB reviews with:
- Text preprocessing (tokenization, lowercase conversion)
- Word embeddings
- Neural network architecture with dropout regularization
- Binary cross-entropy loss function
- Adam optimizer

## Results

- Model accuracy and performance metrics are documented in `MRSA_with_results.ipynb`
- Visualizations: sentiment distribution, word count analysis

## How to Use the Web App

1. Run the Flask application
2. Enter a movie review text
3. Click "Analyze Sentiment" button
4. View prediction (Positive/Negative) with confidence score

## Files Not Included

The following large files are excluded from the repository (see `.gitignore`):
- `ada_sentiment_model.joblib` - Download from repository releases
- `IMDB Dataset.csv` - Large dataset file

## License

This project is open source and available under the MIT License.

## Author

Gagan T Kottary