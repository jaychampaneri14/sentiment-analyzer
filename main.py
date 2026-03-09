"""
Sentiment Analyzer — VADER + HuggingFace transformers with aspect extraction
"""
import re
import json
from collections import defaultdict

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER = True
except ImportError:
    VADER = False
    print("Install vaderSentiment for faster analysis: pip install vaderSentiment")

try:
    from transformers import pipeline as hf_pipeline
    HF = True
except ImportError:
    HF = False
    print("Install transformers for deep learning analysis: pip install transformers")

ASPECT_KEYWORDS = {
    "service": ["service", "staff", "support", "help", "team", "employee"],
    "quality": ["quality", "material", "build", "durable", "sturdy", "cheap"],
    "price": ["price", "cost", "expensive", "cheap", "worth", "value", "affordable"],
    "delivery": ["delivery", "shipping", "arrived", "package", "fast", "slow", "late"],
    "experience": ["experience", "easy", "difficult", "interface", "usable", "confusing"],
}

class SentimentAnalyzer:
    def __init__(self):
        self.vader = SentimentIntensityAnalyzer() if VADER else None
        self.transformer = None
        if HF:
            try:
                self.transformer = hf_pipeline("sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english")
                print("Using DistilBERT sentiment model")
            except:
                pass

    def analyze(self, text):
        result = {
            "text": text,
            "vader": None,
            "transformer": None,
            "aspects": {},
            "overall": "NEUTRAL"
        }

        # VADER analysis
        if self.vader:
            scores = self.vader.polarity_scores(text)
            compound = scores["compound"]
            result["vader"] = {
                "compound": compound,
                "positive": scores["pos"],
                "negative": scores["neg"],
                "neutral": scores["neu"],
                "label": "POSITIVE" if compound > 0.05 else "NEGATIVE" if compound < -0.05 else "NEUTRAL"
            }

        # Transformer analysis
        if self.transformer:
            try:
                out = self.transformer(text[:512])[0]
                result["transformer"] = {"label": out["label"], "confidence": out["score"]}
            except:
                pass

        # Aspect-based sentiment
        text_lower = text.lower()
        sentences = re.split(r"[.!?]", text)
        for aspect, keywords in ASPECT_KEYWORDS.items():
            for sent in sentences:
                if any(kw in sent.lower() for kw in keywords):
                    if self.vader:
                        sc = self.vader.polarity_scores(sent)["compound"]
                        result["aspects"][aspect] = "positive" if sc > 0.05 else "negative" if sc < -0.05 else "neutral"

        # Overall label
        if result["transformer"]:
            result["overall"] = result["transformer"]["label"]
        elif result["vader"]:
            result["overall"] = result["vader"]["label"]

        return result

def main():
    print("=" * 60)
    print("  Sentiment Analyzer")
    print("=" * 60)

    analyzer = SentimentAnalyzer()

    reviews = [
        "This product is absolutely amazing! The quality is superb and delivery was super fast. Great value for money!",
        "Terrible experience. The service was awful, staff was rude, and the product broke after 2 days. Complete waste of money.",
        "It's okay. Not great, not terrible. The price is fair but the quality could be better. Delivery was on time.",
        "The product quality is excellent but the customer service needs improvement. They took 3 days to respond.",
        "Love the design and features! Easy to use interface. A bit expensive but worth every penny.",
    ]

    for review in reviews:
        print(f"\nText: {review[:80]}...")
        result = analyzer.analyze(review)
        print(f"  Overall: {result['overall']}")
        if result["vader"]:
            print(f"  VADER compound: {result['vader']['compound']:.3f}")
        if result["aspects"]:
            print(f"  Aspects: {result['aspects']}")

    # Interactive mode
    print("\n" + "="*60)
    print("Enter text for analysis (or 'quit' to exit):")
    while True:
        try:
            text = input("> ").strip()
            if text.lower() in ("quit", "exit", "q", ""):
                break
            result = analyzer.analyze(text)
            print(json.dumps(result, indent=2, default=str))
        except (KeyboardInterrupt, EOFError):
            break

if __name__ == "__main__":
    main()
