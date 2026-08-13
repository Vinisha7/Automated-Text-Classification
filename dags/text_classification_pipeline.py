from datetime import datetime
import subprocess

from airflow import DAG
from airflow.operators.python import PythonOperator


PROJECT_ROOT = "/opt/airflow/project"


def run_command(command):
    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )

    print(result.stdout)

    if result.stderr:
        print(result.stderr)


def load_dataset():
    run_command("python src/save_dataset.py")


def spark_preprocessing():
    run_command("python src/data/spark_preprocessing.py")


def validate_data():
    run_command("python src/explore_data.py")


def train_model():
    print("Using already trained DistilBERT model from models/bert_text_classifier")


def evaluate_model():
    run_command("python src/prediction/predict.py")


with DAG(
    dag_id="automated_text_classification_pipeline",
    description="Automated NLP text classification workflow",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["nlp", "pytorch", "spark"],
) as dag:

    task_load_dataset = PythonOperator(
        task_id="load_dataset",
        python_callable=load_dataset,
    )

    task_spark_preprocessing = PythonOperator(
        task_id="spark_preprocessing",
        python_callable=spark_preprocessing,
    )

    task_validate_data = PythonOperator(
        task_id="validate_data",
        python_callable=validate_data,
    )

    task_train_model = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
    )

    task_evaluate_model = PythonOperator(
        task_id="evaluate_model",
        python_callable=evaluate_model,
    )

    (
        task_load_dataset
        >> task_spark_preprocessing
        >> task_validate_data
        >> task_train_model
        >> task_evaluate_model
    )