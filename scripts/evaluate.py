"""Evaluation script for SemEval Task 11."""

import argparse
import logging
import json
import os

import sys
sys.path.insert(0, '.')

from src_data_loader import load_json
from src_data_preprocessor import prepare_inputs
from src_models_multilingual_model import MultilingualModel
from src_evaluation_evaluator import Evaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(model_path: str, data_path: str, output_path: str = "outputs/metrics/"):
    """Evaluate model on data."""
    
    os.makedirs(output_path, exist_ok=True)
    
    # Load data
    logger.info(f"Loading data from {data_path}")
    data = load_json(data_path)
    
    # Prepare inputs
    logger.info("Preparing inputs...")
    inputs, labels, premise_labels = prepare_inputs(data)
    
    # Load model
    logger.info(f"Loading model from {model_path}")
    model = MultilingualModel(model_name=model_path, num_labels=2)
    
    # Evaluate
    logger.info("Evaluating...")
    evaluator = Evaluator(model)
    
    # Get plausibility labels if available
    plausibility_labels = None
    if data and "plausibility" in data[0]:
        plausibility_labels = [ex.get("plausibility", 0) for ex in data]
    
    results = evaluator.evaluate(inputs, labels, plausibility_labels)
    
    # Save results
    output_file = os.path.join(output_path, "evaluation_results.json")
    with open(output_file, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = {
            k: v.tolist() if hasattr(v, 'tolist') else v
            for k, v in results.items()
        }
        json.dump(results_serializable, f, indent=2)
    
    logger.info(f"Results saved to {output_file}")
    logger.info(f"Results: {results}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model on SemEval Task 11")
    parser.add_argument("--model_path", default="models/final/model_v1", help="Path to model")
    parser.add_argument("--data_path", default="data/raw/train_data.json", help="Path to data")
    parser.add_argument("--output_path", default="outputs/metrics/", help="Path to save results")
    
    args = parser.parse_args()
    main(args.model_path, args.data_path, args.output_path)
