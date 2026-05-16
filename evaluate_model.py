import numpy as np
import evaluate
import datasets
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)

# 1. LOAD THE SAVED MODEL AND TOKENIZER
model_path = "./serbisure_sentiment_model/final"
print(f"Loading model from {model_path}...")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)

# 2. LOAD AND PREPARE THE TEST DATASET
print("Loading test dataset...")
taglish_ds = load_dataset("ccosme/FiReCS")
test_set = taglish_ds['test'].shuffle(seed=42)

def preprocess_function(examples):
    return tokenizer(examples["review"], truncation=True, max_length=128)

tokenized_test = test_set.map(preprocess_function, batched=True)
tokenized_test = tokenized_test.cast_column("label", datasets.ClassLabel(names=["Negative", "Neutral", "Positive"]))

# 3. METRIC ENGINE
from sklearn.metrics import classification_report, confusion_matrix

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    # Standard metrics
    acc = evaluate.load("accuracy").compute(predictions=predictions, references=labels)["accuracy"]
    f1 = evaluate.load("f1").compute(predictions=predictions, references=labels, average="macro")["f1"]
    prec = evaluate.load("precision").compute(predictions=predictions, references=labels, average="macro")["precision"]
    rec = evaluate.load("recall").compute(predictions=predictions, references=labels, average="macro")["recall"]
    
    # Per-class report (includes precision, recall, f1 per label)
    report = classification_report(labels, predictions, target_names=["Negative", "Neutral", "Positive"], output_dict=True)
    
    # Calculate Specificity (True Negative Rate) per class
    cm = confusion_matrix(labels, predictions)
    specificity = []
    for i in range(3):
        tn = np.sum(cm) - (np.sum(cm[i, :]) + np.sum(cm[:, i]) - cm[i, i])
        fp = np.sum(cm[:, i]) - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity.append(spec)
    
    return {
        "accuracy": acc,
        "f1": f1,
        "precision": prec,
        "recall": rec,
        "specificity_macro": np.mean(specificity),
        "neg_f1": report["Negative"]["f1-score"],
        "neu_f1": report["Neutral"]["f1-score"],
        "pos_f1": report["Positive"]["f1-score"],
        "neg_spec": specificity[0],
        "neu_spec": specificity[1],
        "pos_spec": specificity[2]
    }

# 4. INITIALIZE TRAINER FOR EVALUATION ONLY
training_args = TrainingArguments(
    output_dir="./temp_eval",
    per_device_eval_batch_size=8,
    use_cpu=True,
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    eval_dataset=tokenized_test,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

# 5. RUN EVALUATION
print("\nRunning detailed evaluation...")
eval_results = trainer.evaluate()

print("\n" + "="*50)
print("             OVERALL PERFORMANCE")
print("="*50)
print(f"Accuracy        : {eval_results['eval_accuracy']:.4f}")
print(f"Macro F1-Score  : {eval_results['eval_f1']:.4f}")
print(f"Macro Precision : {eval_results['eval_precision']:.4f}")
print(f"Macro Recall    : {eval_results['eval_recall']:.4f}")
print(f"Macro Specificity: {eval_results['eval_specificity_macro']:.4f}")

print("\n" + "="*50)
print("             PER-CLASS METRICS")
print("="*50)
print(f"Sentiment  |  F1-Score  |  Specificity")
print(f"-----------|------------|-------------")
print(f"Negative   |   {eval_results['eval_neg_f1']:.4f}   |   {eval_results['eval_neg_spec']:.4f}")
print(f"Neutral    |   {eval_results['eval_neu_f1']:.4f}   |   {eval_results['eval_neu_spec']:.4f}")
print(f"Positive   |   {eval_results['eval_pos_f1']:.4f}   |   {eval_results['eval_pos_spec']:.4f}")
print("="*50)
