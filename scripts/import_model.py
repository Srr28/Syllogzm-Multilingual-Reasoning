"""Script to import and download pretrained multilingual model."""

import argparse
import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def import_model(model_name: str, save_path: str = "models/pretrained/"):
    """Download and save pretrained model."""
    logger.info(f"Importing model: {model_name}")
    os.makedirs(save_path, exist_ok=True)
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        
        tokenizer.save_pretrained(save_path)
        model.save_pretrained(save_path)
        
        logger.info(f"Model saved to {save_path}")
        return True
    except Exception as e:
        logger.error(f"Error importing model: {e}")
        return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import pretrained model")
    parser.add_argument("--model", default="google/mt5-large", help="Model name from HuggingFace")
    parser.add_argument("--save_path", default="models/pretrained/", help="Path to save model")
    
    args = parser.parse_args()
    import_model(args.model, args.save_path)
