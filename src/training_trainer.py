"""Training utilities for SemEval Task 11."""

import logging
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from tqdm import tqdm
import numpy as np
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)


class Trainer:
    """Trainer class for fine-tuning models."""
    
    def __init__(self, model, config: Dict[str, Any]):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            config: Configuration dictionary
        """
        self.model = model
        self.config = config
        self.device = torch.device("cuda" if config.get("device", {}).get("use_cuda", True) else "cpu")
        self.model.model.to(self.device)
    
    def create_dataloader(self, texts: list, labels: list, batch_size: int = 16, shuffle: bool = True):
        """Create DataLoader from texts and labels."""
        encodings = self.model.tokenize(
            texts,
            max_length=self.config.get("data", {}).get("max_length", 512)
        )
        
        dataset = TensorDataset(
            encodings["input_ids"],
            encodings["attention_mask"],
            torch.tensor(labels, dtype=torch.long)
        )
        
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    
    def train_epoch(self, train_loader: DataLoader, optimizer) -> float:
        """Train for one epoch."""
        self.model.model.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc="Training"):
            input_ids, attention_mask, labels = [x.to(self.device) for x in batch]
            
            optimizer.zero_grad()
            outputs = self.model.forward(input_ids, attention_mask, labels)
            loss = outputs.loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.model.parameters(),
                self.config["training"].get("max_grad_norm", 1.0)
            )
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, eval_loader: DataLoader) -> Tuple[float, np.ndarray]:
        """Evaluate model."""
        self.model.model.eval()
        total_loss = 0
        predictions = []
        
        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="Evaluating"):
                input_ids, attention_mask, labels = [x.to(self.device) for x in batch]
                
                outputs = self.model.forward(input_ids, attention_mask, labels)
                loss = outputs.loss
                total_loss += loss.item()
                
                logits = outputs.logits
                batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
                predictions.extend(batch_preds)
        
        return total_loss / len(eval_loader), np.array(predictions)
    
    def train(self, train_texts: list, train_labels: list, 
              val_texts: list = None, val_labels: list = None) -> None:
        """
        Full training loop.
        
        Args:
            train_texts: Training input texts
            train_labels: Training labels
            val_texts: Validation input texts
            val_labels: Validation labels
        """
        train_config = self.config["training"]
        
        # Create data loaders
        train_loader = self.create_dataloader(
            train_texts,
            train_labels,
            batch_size=train_config.get("batch_size", 16),
            shuffle=True
        )
        
        val_loader = None
        if val_texts and val_labels:
            val_loader = self.create_dataloader(
                val_texts,
                val_labels,
                batch_size=train_config.get("batch_size", 16),
                shuffle=False
            )
        
        # Setup optimizer
        optimizer = AdamW(
            self.model.model.parameters(),
            lr=train_config.get("learning_rate", 2e-5),
            weight_decay=train_config.get("weight_decay", 0.01)
        )
        
        num_epochs = train_config.get("num_epochs", 3)
        best_loss = float('inf')
        patience_counter = 0
        patience = train_config.get("early_stopping_patience", 3)
        
        logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(num_epochs):
            train_loss = self.train_epoch(train_loader, optimizer)
            logger.info(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}")
            
            if val_loader:
                val_loss, _ = self.evaluate(val_loader)
                logger.info(f"Epoch {epoch+1}/{num_epochs} - Val Loss: {val_loss:.4f}")
                
                if val_loss < best_loss:
                    best_loss = val_loss
                    patience_counter = 0
                    self.model.save(self.config["logging"].get("checkpoint_dir", "models/checkpoints"))
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                        break
        
        logger.info("Training completed")
