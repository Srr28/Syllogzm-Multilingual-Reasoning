"""Main fine-tuning script for SemEval Task 11."""

import argparse
import logging
import yaml
import numpy as np
from sklearn.model_selection import train_test_split
import os

# Import custom modules (adjust paths as needed)
import sys
sys.path.insert(0, '.')

from src_data_loader import load_json
from src_data_preprocessor import prepare_inputs
from src_models_multilingual_model import MultilingualModel
from src_training_trainer import Trainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(config_path: str):
    """Main fine-tuning pipeline."""
    
    # Load configuration
    logger.info(f"Loading config from {config_path}")
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create output directories
    os.makedirs(config["logging"]["checkpoint_dir"], exist_ok=True)
    os.makedirs(config["logging"]["log_file"].rsplit('/', 1)[0], exist_ok=True)
    
    # Load data
    logger.info(f"Loading training data from {config['data']['train_file']}")
    data = load_json(config["data"]["train_file"])
    
    # Prepare inputs
    logger.info("Preparing inputs...")
    inputs, labels, premise_labels = prepare_inputs(data)
    
    # Split data
    train_size = int(len(inputs) * (1 - config["data"]["val_split"]))
    train_inputs, val_inputs, train_labels, val_labels = train_test_split(
        inputs, labels,
        train_size=train_size,
        random_state=config["training"]["seed"]
    )
    
    logger.info(f"Training samples: {len(train_inputs)}, Validation samples: {len(val_inputs)}")
    
    # Initialize model
    logger.info(f"Initializing model: {config['model']['name']}")
    model = MultilingualModel(
        model_name=config["model"]["name"],
        num_labels=config["model"]["num_labels"]
    )
    
    # Initialize trainer
    trainer = Trainer(model, config)
    
    # Train
    logger.info("Starting training...")
    trainer.train(train_inputs, train_labels, val_inputs, val_labels)
    
    # Save final model
    final_path = "models/final/model_v1"
    os.makedirs(final_path, exist_ok=True)
    model.save(final_path)
    logger.info(f"Model saved to {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune multilingual model for SemEval Task 11")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    
    args = parser.parse_args()
    main(args.config)
