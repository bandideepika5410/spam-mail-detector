"""
Text Preprocessing Module for Spam Mail Detector
Handles all NLP preprocessing without external NLP library dependencies.
"""

import re
import string

# Common English stopwords (built-in, no NLTK required)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "yourselves", "he", "him", "his", "himself", "she", "her",
    "hers", "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these", "those",
    "am", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "having", "do", "does", "did", "doing", "a", "an", "the", "and", "but", "if",
    "or", "because", "as", "until", "while", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o",
    "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn", "wasn",
    "weren", "won", "wouldn"
}


class TextPreprocessor:
    """
    A comprehensive text preprocessor for spam detection.
    Extracts both cleaned text features and meta-features.
    """

    def __init__(self, remove_stopwords=True, min_word_length=2):
        self.remove_stopwords = remove_stopwords
        self.min_word_length = min_word_length

    def clean_text(self, text: str) -> str:
        """Full preprocessing pipeline for a single text."""
        if not isinstance(text, str):
            return ""

        # 1. Lowercase
        text = text.lower()

        # 2. Remove URLs
        text = re.sub(r'http\S+|www\.\S+|bit\.ly\S+', ' url ', text)

        # 3. Replace phone numbers
        text = re.sub(r'\b\d{4,}\b', ' phonenumber ', text)

        # 4. Replace currency amounts
        text = re.sub(r'[\$£€]\s*\d+[\d,]*', ' moneysymbol ', text)

        # 5. Replace percentages
        text = re.sub(r'\d+\s*%', ' percentagesymbol ', text)

        # 6. Remove punctuation (keep spaces)
        text = text.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))

        # 7. Tokenize (split on whitespace)
        tokens = text.split()

        # 8. Remove stopwords and short words
        if self.remove_stopwords:
            tokens = [
                t for t in tokens
                if t not in STOPWORDS and len(t) >= self.min_word_length
            ]
        else:
            tokens = [t for t in tokens if len(t) >= self.min_word_length]

        return " ".join(tokens)

    def extract_meta_features(self, text: str) -> dict:
        """Extract handcrafted features useful for spam detection."""
        if not isinstance(text, str):
            text = ""

        features = {
            "char_count": len(text),
            "word_count": len(text.split()),
            "uppercase_ratio": sum(1 for c in text if c.isupper()) / max(len(text), 1),
            "digit_ratio": sum(1 for c in text if c.isdigit()) / max(len(text), 1),
            "exclamation_count": text.count("!"),
            "question_count": text.count("?"),
            "has_url": int(bool(re.search(r'http\S+|www\.\S+|bit\.ly', text, re.IGNORECASE))),
            "has_phone": int(bool(re.search(r'\b\d{7,}\b', text))),
            "has_currency": int(bool(re.search(r'[\$£€]\s*\d+', text))),
            "has_free": int("free" in text.lower()),
            "has_winner": int(bool(re.search(r'\bwin(ner|ning)?\b', text, re.IGNORECASE))),
            "has_urgent": int(bool(re.search(r'\burgent|call now|act now|limited time\b', text, re.IGNORECASE))),
            "has_claim": int(bool(re.search(r'\bclaim|collect|reward\b', text, re.IGNORECASE))),
            "has_guaranteed": int(bool(re.search(r'\bguaranteed|guarantee\b', text, re.IGNORECASE))),
            "has_offer": int(bool(re.search(r'\boffer|deal|discount\b', text, re.IGNORECASE))),
        }
        return features

    def fit_transform(self, texts):
        """Apply clean_text to a list/series of texts."""
        return [self.clean_text(t) for t in texts]

    def transform(self, texts):
        """Same as fit_transform (stateless)."""
        return self.fit_transform(texts)


if __name__ == "__main__":
    preprocessor = TextPreprocessor()
    samples = [
        "WINNER!! You have been selected to receive a $1000 gift card. Call NOW 0800-123-4567",
        "Hey, are you free tonight for dinner? Let me know!",
        "Congratulations! Click http://spam.com to claim your FREE prize worth £500",
    ]
    print("=== Text Preprocessing Demo ===\n")
    for msg in samples:
        cleaned = preprocessor.clean_text(msg)
        meta = preprocessor.extract_meta_features(msg)
        print(f"Original : {msg}")
        print(f"Cleaned  : {cleaned}")
        print(f"Meta     : {meta}")
        print("-" * 60)
