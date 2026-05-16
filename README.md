# Serbisure Sentiment Analysis

A trilingual sentiment analysis model (Tagalog, English, and Taglish) built using XLM-RoBERTa. This project aims to classify customer reviews into **Positive**, **Neutral**, or **Negative** categories.

## 📊 Dataset Summary

The model is trained on the **FiReCS (Filipino Review Corpus for Sentiment)** dataset.

*   **Source:** [ccosme/FiReCS](https://huggingface.co/datasets/ccosme/FiReCS) (Hugging Face Datasets)
*   **Total Samples:** ~10,487 reviews.
*   **Split:** 70% Training (~7,340) / 30% Testing (~3,147).
*   **Target:** Sentiment classification of service/product reviews in Filipino (Tagalog/Taglish).

## ⚠️ The Problem: The "Bisaya Gap"

Current datasets for Filipino sentiment analysis are heavily biased toward Tagalog and Taglish. While the model uses **XLM-RoBERTa-base** (which has cross-lingual capabilities), the lack of native **Binisaya (Cebuano)** labeled data limits the model's accuracy for Southern Philippine dialects.

### 💡 Proposed Solution: LLM-Driven Data Augmentation
To solve this, the next phase of this project involves an **LLM-driven synthetic Binisaya data augmentation strategy**. This involves using Large Language Models (like GPT-4 or Llama-3) to:
1.  Translate existing Taglish reviews into Binisaya.
2.  Generate synthetic Binisaya reviews based on specific sentiment prompts.
3.  Cross-verify labels using LLM-as-a-judge to ensure high-quality training data.

---

## 🚀 Getting Started

This repository contains the code for training and inference. **Note:** The trained model weights are not included in this repo; you must train the model locally.

### 1. Prerequisites
Install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Training the Model
Run the training script. By default, this script is configured for **CPU** usage and includes a checkpoint system to prevent progress loss during crashes.

```bash
python testing.py
```

#### ⚡ Using a GPU (Optional)
If you have an NVIDIA GPU, you can significantly speed up training by making these changes in `testing.py`:
1.  Install the GPU version of Torch: `pip install torch --index-url https://download.pytorch.org/whl/cu121`
2.  Change `use_cpu=True` to `use_cpu=False` in the `TrainingArguments`.
3.  You can increase the `per_device_train_batch_size` from `8` to `16` or `32` if you have enough VRAM.

### 3. Evaluation
After training, check the detailed performance metrics (Accuracy, F1, Specificity per class):
```bash
python evaluate_model.py
```

### 4. Running Predictions
Use the interactive prediction script to test your own sentences:
```bash
python predict.py
```

---

## 🛠 Project Structure
*   `testing.py`: The main training script with checkpoint/resume support.
*   `evaluate_model.py`: Detailed evaluation script (standard metrics + per-class specificity).
*   `predict.py`: Interactive inference script for real-time sentiment analysis.
*   `requirements.txt`: List of necessary Python libraries.

## ⚖️ License
This project is for educational and research purposes.
