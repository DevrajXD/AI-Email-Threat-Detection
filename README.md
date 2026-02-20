# AI-Based Email Threat Detection System

## Overview
This project uses Machine Learning to detect spam (malicious) emails using a real-world dataset of over 5,000 messages.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes

## Dataset
SMS Spam Collection Dataset (5,500+ labeled messages)

## Methodology
1. Text messages converted to numerical features using TF-IDF.
2. Dataset split into training and testing sets.
3. Multinomial Naive Bayes model trained.
4. Model evaluated using Accuracy and Confusion Matrix.

## Results
- Accuracy: 96.6%
- Strong spam detection capability

## Future Improvements
- Use deep learning (LSTM/Transformer models)
- Deploy as web application
- Integrate with real email systems