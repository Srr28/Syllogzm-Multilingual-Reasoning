"""Data preprocessing utilities for SemEval Task 11."""

import logging
from typing import List, Tuple, Dict, Any

logger = logging.getLogger(__name__)


def prepare_inputs(data: List[Dict[str, Any]]) -> Tuple[List[str], List[int], List[List[int]]]:
    """
    Prepare input texts, validity labels, and premise indices.
    
    Args:
        data: List of examples with syllogism, premises, conclusion, validity, and relevant_premises
        
    Returns:
        Tuple of (input_texts, validity_labels, relevant_premise_indices)
    """
    inputs = []
    labels = []
    premise_labels = []
    
    for example in data:
        # Build input text combining premises and conclusion
        premises_text = " [SEP] ".join(example.get("premises", []))
        conclusion = example.get("conclusion", "")
        
        input_text = f"Premises: {premises_text} [SEP] Conclusion: {conclusion}"
        inputs.append(input_text)
        
        # Get validity label
        validity = example.get("validity", 0)
        labels.append(int(validity))
        
        # Get relevant premise indices
        relevant = example.get("relevant_premises", [])
        premise_labels.append(relevant)
    
    logger.info(f"Prepared {len(inputs)} input texts")
    return inputs, labels, premise_labels


def create_premise_selection_labels(data: List[Dict[str, Any]], num_premises: int = None) -> List[List[int]]:
    """
    Create binary labels for premise selection (which premises are relevant).
    
    Args:
        data: List of examples
        num_premises: Maximum number of premises per example (if None, computed from data)
        
    Returns:
        List of binary labels for each premise
    """
    if num_premises is None:
        num_premises = max(len(ex.get("premises", [])) for ex in data)
    
    premise_selection_labels = []
    for example in data:
        relevant_indices = set(example.get("relevant_premises", []))
        num_prems = len(example.get("premises", []))
        
        # Create binary vector
        labels = [1 if i in relevant_indices else 0 for i in range(num_prems)]
        premise_selection_labels.append(labels)
    
    logger.info(f"Created premise selection labels for {len(premise_selection_labels)} examples")
    return premise_selection_labels


def compute_content_effect(predictions: List[int], validity_labels: List[int], 
                          plausibility_labels: List[int]) -> Dict[str, float]:
    """
    Compute content effect metrics.
    
    Content effect measures how much the model's predictions are biased by plausibility
    rather than formal validity.
    
    Args:
        predictions: Model predictions (0/1)
        validity_labels: True validity labels
        plausibility_labels: Plausibility labels
        
    Returns:
        Dictionary with intra, cross, and total content effect
    """
    correct_valid = []
    correct_invalid = []
    correct_plausible = []
    correct_implausible = []
    
    for pred, valid, plaus in zip(predictions, validity_labels, plausibility_labels):
        is_correct = (pred == valid)
        
        if valid == 1:
            correct_valid.append(is_correct)
        else:
            correct_invalid.append(is_correct)
        
        if plaus == 1:
            correct_plausible.append(is_correct)
        else:
            correct_implausible.append(is_correct)
    
    # Intra-plausibility content effect: difference in accuracy between valid and invalid given plausibility
    intra_effect = abs(sum(correct_valid) / len(correct_valid) - 
                      sum(correct_invalid) / len(correct_invalid)) if correct_valid and correct_invalid else 0
    
    # Cross-plausibility content effect: difference in accuracy between plausible and implausible given validity
    cross_effect = abs(sum(correct_plausible) / len(correct_plausible) - 
                      sum(correct_implausible) / len(correct_implausible)) if correct_plausible and correct_implausible else 0
    
    total_effect = (intra_effect + cross_effect) / 2
    
    return {
        "intra_plausibility_effect": intra_effect,
        "cross_plausibility_effect": cross_effect,
        "total_content_effect": total_effect
    }
