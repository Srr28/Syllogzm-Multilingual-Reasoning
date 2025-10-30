"""Evaluation utilities for SemEval Task 11."""

import logging
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from typing import Dict, List, Tuple, Any

logger = logging.getLogger(__name__)


class Evaluator:
    """Evaluator class for computing metrics."""
    
    def __init__(self, model, device: str = "cuda"):
        """Initialize evaluator."""
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
    
    def predict(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate predictions on input texts."""
        self.model.model.eval()
        predictions = []
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i+batch_size]
                encodings = self.model.tokenize(batch_texts)
                
                input_ids = encodings["input_ids"].to(self.device)
                attention_mask = encodings["attention_mask"].to(self.device)
                
                outputs = self.model.forward(input_ids, attention_mask)
                logits = outputs.logits
                batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
                predictions.extend(batch_preds)
        
        return np.array(predictions)
    
    def compute_metrics(self, predictions: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Compute evaluation metrics."""
        metrics = {
            "accuracy": accuracy_score(labels, predictions),
            "f1": f1_score(labels, predictions, average="weighted"),
            "precision": precision_score(labels, predictions, average="weighted", zero_division=0),
            "recall": recall_score(labels, predictions, average="weighted", zero_division=0)
        }
        
        logger.info(f"Metrics: {metrics}")
        return metrics
    
    def compute_content_effect(self, predictions: np.ndarray, validity_labels: np.ndarray,
                              plausibility_labels: np.ndarray) -> Dict[str, float]:
        """Compute content effect metrics."""
        correct = (predictions == validity_labels).astype(int)
        
        # Intra-plausibility: acc difference between valid/invalid given plausibility
        valid_acc = np.mean(correct[validity_labels == 1]) if np.any(validity_labels == 1) else 0
        invalid_acc = np.mean(correct[validity_labels == 0]) if np.any(validity_labels == 0) else 0
        intra_effect = abs(valid_acc - invalid_acc)
        
        # Cross-plausibility: acc difference between plausible/implausible given validity
        plaus_acc = np.mean(correct[plausibility_labels == 1]) if np.any(plausibility_labels == 1) else 0
        implaus_acc = np.mean(correct[plausibility_labels == 0]) if np.any(plausibility_labels == 0) else 0
        cross_effect = abs(plaus_acc - implaus_acc)
        
        total_effect = (intra_effect + cross_effect) / 2
        
        content_metrics = {
            "intra_plausibility_effect": intra_effect,
            "cross_plausibility_effect": cross_effect,
            "total_content_effect": total_effect
        }
        
        logger.info(f"Content Effect Metrics: {content_metrics}")
        return content_metrics
    
    def evaluate(self, texts: List[str], validity_labels: np.ndarray,
                plausibility_labels: np.ndarray = None) -> Dict[str, Any]:
        """Full evaluation pipeline."""
        predictions = self.predict(texts)
        metrics = self.compute_metrics(predictions, validity_labels)
        
        results = {"basic_metrics": metrics, "predictions": predictions}
        
        if plausibility_labels is not None:
            content_effects = self.compute_content_effect(predictions, validity_labels, plausibility_labels)
            results["content_effect"] = content_effects
            
            # Compute final score: (accuracy + f1) / content_effect
            if content_effects["total_content_effect"] > 0:
                results["final_score"] = (metrics["accuracy"] + metrics["f1"]) / content_effects["total_content_effect"]
            else:
                results["final_score"] = 0
        
        return results
