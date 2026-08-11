from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(y_true, y_pred):
    """
    Computes classification metrics on the given true and predicted labels.
    
    Args:
        y_true (list/array): Ground truth labels.
        y_pred (list/array): Predicted labels.
        
    Returns:
        dict: Dictionary containing accuracy, precision, recall, and f1_score.
    """
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
