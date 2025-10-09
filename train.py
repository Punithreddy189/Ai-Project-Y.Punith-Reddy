import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer
)

def main():
    # --- 1. Setup: Model, Tokenizer, and Device ---
    model_checkpoint = "facebook/bart-large-xsum"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint).to(device)

    # --- 2. Load and Preprocess NEW Dataset ---
    print("Loading CNN/Daily Mail dataset...")
    raw_datasets = load_dataset("cnn_dailymail", "3.0.0")

    prefix = "summarize: "

    def preprocess_function(examples):
        inputs = [prefix + doc for doc in examples["article"]]
        model_inputs = tokenizer(inputs, max_length=1024, truncation=True)
        
        labels = tokenizer(text_target=examples["highlights"], max_length=128, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("Tokenizing datasets...")
    tokenized_datasets = raw_datasets.map(preprocess_function, batched=True)

    # --- ADD THESE LINES TO REDUCE THE DATASET SIZE ---
    tokenized_datasets["train"] = tokenized_datasets["train"].shuffle(seed=42).select(range(200))
    tokenized_datasets["validation"] = tokenized_datasets["validation"].shuffle(seed=42).select(range(50))
    # ----------------------------------------------------

    # --- 3. Fine-Tuning ---
    batch_size = 8
    model_name = "bart-cnn-finetuned"
    
    training_args = Seq2SeqTrainingArguments(
        output_dir=model_name,
        learning_rate=2e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=1,
        predict_with_generate=True,
        fp16=True if device == "cuda" else False,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print("Starting model fine-tuning... (This will take a long time)")
    trainer.train()

    # --- 4. Save the Model ---
    final_model_path = f"./{model_name}-final"
    trainer.save_model(final_model_path)
    print(f"Model saved successfully to {final_model_path}")

if __name__ == "__main__":
    main()