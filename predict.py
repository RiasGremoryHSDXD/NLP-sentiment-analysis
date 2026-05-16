import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the trained model and tokenizer
model_path = "./serbisure_sentiment_model/final"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

# Label mapping: must match the training order
labels = {0: "Negative", 1: "Neutral", 2: "Positive"}

def predict_sentiment(text):
    """Predict sentiment of a given text. Returns label and confidence scores."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    
    probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(probabilities, dim=-1).item()
    confidence = probabilities[0][predicted_class].item()
    
    return {
        "text": text,
        "sentiment": labels[predicted_class],
        "confidence": f"{confidence:.2%}",
        "scores": {
            "Negative": f"{probabilities[0][0].item():.2%}",
            "Neutral": f"{probabilities[0][1].item():.2%}",
            "Positive": f"{probabilities[0][2].item():.2%}",
        }
    }

# ============================================
# EXAMPLE USAGE
# ============================================
if __name__ == "__main__":
    # Taglish examples
    sample_texts = [
        "Ang ganda ng product na to! Super worth it!",
        "Okay lang naman, nothing special.",
        "Ang pangit ng quality, nasira agad!",
        "Maganda ang serbisyo nila, very accommodating!",
        "Hindi ko gusto, waste of money.",
        "Pwede na, average lang.",
    ]

    print("=" * 60)
    print("  SERBISURE SENTIMENT ANALYZER")
    print("=" * 60)

    for text in sample_texts:
        result = predict_sentiment(text)
        print(f"\n📝 Text: {result['text']}")
        print(f"   Sentiment: {result['sentiment']} ({result['confidence']})")
        print(f"   Scores: {result['scores']}")

    # Interactive mode
    print("\n" + "=" * 60)
    print("  INTERACTIVE MODE (type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        user_input = input("\nEnter text: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if not user_input:
            continue
        
        result = predict_sentiment(user_input)
        print(f"   Sentiment: {result['sentiment']} ({result['confidence']})")
        print(f"   Scores: {result['scores']}")
