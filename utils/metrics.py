import jiwer

def cer(clean_text, noisy_text):
    """
    Compute the Character Error Rate (CER) between two strings.
    
    CER is defined as the Levenshtein distance between the two strings
    divided by the number of characters in the reference string (clean_text).
    
    Args:
        clean_text (str): The reference text (ground truth).
        noisy_text (str): The text to compare against the reference.
    
    Returns:
        float: The Character Error Rate (CER) as a percentage.
    """
    return jiwer.cer(clean_text, noisy_text) * 100