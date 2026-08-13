import os

BASE_DIR = os.getcwd()

TRAIN_FILE = os.path.join(BASE_DIR, "data", "processed", "train_clean.csv")
TEST_FILE = os.path.join(BASE_DIR, "data", "processed", "test_clean.csv")

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5

NUM_CLASSES = 4

MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "bert_text_classifier")