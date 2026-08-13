# Automated Text Classification System

An end-to-end NLP project that classifies news and research text into four categories using DistilBERT.

## Categories

- World
- Sports
- Business
- Sci/Tech

## Project Overview

This project uses the AG News dataset to train and evaluate a DistilBERT-based text classification model.

The complete workflow includes:

- Dataset loading
- Data preprocessing
- Apache Spark preprocessing
- DistilBERT model training using PyTorch
- Model evaluation
- Prediction API using FastAPI
- Workflow orchestration using Apache Airflow
- Interactive web interface using Streamlit

## Model Performance

The trained DistilBERT model achieved approximately:

**Accuracy: 87.8%**

The model can classify new text and return both the predicted category and confidence score.

## Architecture

```text
AG News Dataset
      |
      v
Data Preprocessing
      |
      v
Apache Spark
      |
      v
Data Validation
      |
      v
DistilBERT Training
      |
      v
Saved Model
   /       \
  v         v
FastAPI   Streamlit
      ^
      |
   Airflow