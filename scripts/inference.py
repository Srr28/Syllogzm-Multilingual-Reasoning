"""Inference script for generating predictions."""

import argparse
import logging
import json
import os

import sys
sys.path.insert(0, '.')

from src_data_loader import load_json, save_jsonl
from src_data_preprocessor import prepare_inputs
from src_models_multilingual_model import MultilingualModel
from src_evaluation_evaluator import Evaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(model_path: str, data_path: str, output_path: str = "outputs/predictions/"):
    """Generate predictions on data."""
    
    os.makedirs(output_path, exist_ok=True)
    
    # Load data
    logger.info(f"Loading data from {data_path}")
    data = load_json(data_path)
    
    # Prepare inputs
    logger.info("Preparing inputs...")
    inputs, _, premise_labels = prepare_inputs(data)
    
    # Load model
    logger.info(f"Loading model from {model_path}")
    model = MultilingualModel(model_name=model_path, num_labels=2)
    
    # Generate predictions
    logger.info("Generating predictions...")
    evaluator = Evaluator(model)
    predictions = evaluator.predict(inputs, batch_size=32)
    
    # Create output with predictions and relevant premises
    output_data = []
    for i, (example, pred, relevant_prems) in enumerate(zip(data, predictions, premise_labels)):
        output_entry = {
            "id": example.get("id", str(i)),
            "predicted_validity": bool(pred),
            "predicted_premises": relevant_prems,
            "confidence": float(np.max(outputs.logits[i].softmax(dim=0).cpu().numpy()))  # Placeholder
        }
        output_data.append(output_entry)
    
    # Save predictions
    output_file = os.path.join(output_path, "predictions.jsonl")
    save_jsonl(output_data, output_file)
    logger.info(f"Predictions saved to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate predictions for SemEval Task 11")
    parser.add_argument("--model_path", default="models/final/model_v1", help="Path to model")
    parser.add_argument("--data_path", default="data/raw/test_data.json", help="Path to data")
    parser.add_argument("--output_path", default="outputs/predictions/", help="Path to save predictions")
    
    args = parser.parse_args()
    main(args.model_path, args.data_path, args.output_path)
