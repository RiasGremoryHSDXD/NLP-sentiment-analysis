import numpy as np
import evaluate
import datasets
from datasets import load_dataset, concatenate_datasets
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)

# 1. ARCHITECTURAL DATA INGESTION
# Target Mapping: 0 = Negative, 1 = Neutral, 2 = Positive
taglish_ds = load_dataset("ccosme/FiReCS")
# The "dost-asti/Embeddings" repo only contains FastText word embeddings, not a "ceb_sentiment" dataset.
# bisaya_ds = load_dataset("dost-asti/Embeddings", name="ceb_sentiment")

# 2. TRILINGUAL CONCATENATION & ALIGNMENT
# Aligning splits and shuffling to prevent dialect bias during training epochs
# train_set = concatenate_datasets([taglish_ds['train'], bisaya_ds['train']]).shuffle(seed=42)
# test_set = concatenate_datasets([taglish_ds['test'], bisaya_ds['test']]).shuffle(seed=42)
train_set = taglish_ds['train'].shuffle(seed=42)
test_set = taglish_ds['test'].shuffle(seed=42)

# 3. TOKENIZATION STRATEGY
model_checkpoint = "xlm-roberta-base"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

def preprocess_function(examples):
    # The ccosme/FiReCS dataset uses the column name 'review', not 'text'
    return tokenizer(examples["review"], truncation=True, max_length=128)

tokenized_train = train_set.map(preprocess_function, batched=True)
tokenized_test = test_set.map(preprocess_function, batched=True)

# Cast labels to int — the dataset stores them as floats, which causes
# transformers to pick BCEWithLogitsLoss (multi-label) instead of CrossEntropyLoss
tokenized_train = tokenized_train.cast_column("label", datasets.ClassLabel(names=["Negative", "Neutral", "Positive"]))
tokenized_test = tokenized_test.cast_column("label", datasets.ClassLabel(names=["Negative", "Neutral", "Positive"]))

# 4. METRIC ENGINE (Accuracy, Precision, Recall, F1-Score)
# Utilizing macro-averaging to ensure minority class performance is prioritized
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")
precision_metric = evaluate.load("precision")
recall_metric = evaluate.load("recall")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    results = {}
    results.update(accuracy_metric.compute(predictions=predictions, references=labels))
    results.update(f1_metric.compute(predictions=predictions, references=labels, average="macro"))
    results.update(precision_metric.compute(predictions=predictions, references=labels, average="macro"))
    results.update(recall_metric.compute(predictions=predictions, references=labels, average="macro"))
    return results

# 5. MODEL & TRAINER CONFIGURATION
model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=3)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

training_args = TrainingArguments(
    output_dir="./serbisure_sentiment_model",
    eval_strategy="epoch",
    save_strategy="steps",
    save_steps=100,
    save_total_limit=2,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_steps=10,
    push_to_hub=False,
    use_cpu=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_test,
    processing_class=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

# 6. EXECUTION & EVALUATION
# resume_from_checkpoint=True will auto-resume from the last saved checkpoint if one exists
try:
    trainer.train(resume_from_checkpoint=True)
except ValueError:
    # No checkpoint found, start fresh
    trainer.train()
eval_results = trainer.evaluate()

print("\n--- TRILINGUAL MODEL PERFORMANCE METRICS ---")
for key, value in eval_results.items():
    print(f"{key}: {value:.4f}")

# 7. SAVE FINAL MODEL
model.save_pretrained("./serbisure_sentiment_model/final")
tokenizer.save_pretrained("./serbisure_sentiment_model/final")
print("\nModel saved to ./serbisure_sentiment_model/final")