"""Multilingual model wrapper for SemEval Task 11."""

import logging
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, MT5ForSequenceClassification

logger = logging.getLogger(__name__)


class MultilingualModel:
    """Wrapper for multilingual transformer models."""
    
    def __init__(self, model_name: str = "google/mt5-large", num_labels: int = 2, device: str = None):
        """
        Initialize multilingual model.
        
        Args:
            model_name: HuggingFace model identifier
            num_labels: Number of labels for classification
            device: Device to load model on (cuda/cpu)
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading model: {model_name} on device: {self.device}")
        
        # Load tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        if "mt5" in model_name.lower():
            self.model = MT5ForSequenceClassification.from_pretrained(
                model_name, 
                num_labels=num_labels
            )
        else:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                num_labels=num_labels
            )
        
        self.model.to(self.device)
        logger.info(f"Model loaded successfully")
    
    def tokenize(self, texts: list, max_length: int = 512, padding: str = "max_length"):
        """
        Tokenize input texts.
        
        Args:
            texts: List of input texts
            max_length: Maximum sequence length
            padding: Padding strategy
            
        Returns:
            Tokenized inputs
        """
        return self.tokenizer(
            texts,
            padding=padding,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
    
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor = None):
        """
        Forward pass through the model.
        
        Args:
            input_ids: Tokenized input IDs
            attention_mask: Attention mask
            labels: Labels for loss computation
            
        Returns:
            Model outputs
        """
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
    
    def save(self, path: str) -> None:
        """Save model and tokenizer."""
        logger.info(f"Saving model to {path}")
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
    
    def load(self, path: str) -> None:
        """Load model and tokenizer."""
        logger.info(f"Loading model from {path}")
        self.model = AutoModelForSequenceClassification.from_pretrained(path, num_labels=self.num_labels)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model.to(self.device)
