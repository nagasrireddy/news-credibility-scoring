# News Credibility Scoring System

This project is an NLP-based machine learning system that estimates the credibility of news articles instead of simply classifying them as fake or real. The goal is to provide a credibility score between 0 and 100, representing how trustworthy a news headline appears based on its linguistic patterns.

The system uses classical Natural Language Processing techniques such as text preprocessing and TF-IDF feature extraction, followed by a Logistic Regression model. During training, the model learns patterns commonly found in real and fake news headlines. During inference, the model predicts the probability that a given news headline resembles real news, which is then converted into a credibility score for better interpretability.

This project focuses on explainability and practical ML design rather than complex deep learning models. It demonstrates a complete machine learning pipeline including data preprocessing, feature extraction, model training, probability-based scoring, and result interpretation, while clearly acknowledging that the credibility score reflects linguistic patterns and not factual verification.
