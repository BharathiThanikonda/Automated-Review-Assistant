
pip install -r requirements.txt


### Key Packages Required

- `tensorflow>=2.4.0,<2.11.0` - Deep learning framework
- `transformers>=4.0.0` - Hugging Face transformers
- `datasets` - Dataset loading and processing
- `evaluate` - Evaluation metrics library
- `rouge-score>=0.1.2` - ROUGE evaluation metrics
- `pandas>=1.5.0` - Data manipulation
- `numpy>=1.21.0` - Numerical computing
- `torch` - PyTorch (auto-installed with transformers)

## Dataset Structure



### 1. Data Enhancement


python dataset_enhancement.py


**What it does:**

- Cleans and augments training data
- Creates balanced datasets
- Generates enhanced datasets in `datasets/enhanced_raw_data/`

### 2. Basic T5 Model Training


python contributor.py


**What it does:**

- Trains T5-small model on single encoder data
- Saves model checkpoints to `./results/`
- Evaluates with ROUGE metrics

### 3. Advanced T5 Model (Dual Input)


python reviewer_model.py


**What it does:**

- Trains T5 model with dual encoder inputs (before + after code)
- Evaluates on test set
- Generates predictions CSV file

## Key Files

- `contributor.py` - Basic T5 training and evaluation
- `reviewer_model.py` - Advanced dual-input T5 model
- `dataset_enhancement.py` - Data preprocessing and augmentation
- `requirements.txt` - All dependencies

## Expected Outputs

- `./results/` - Model checkpoints from contributor.py
- `./t5-comment-model/` - Saved model from reviewer_model.py
- `t5_test_predictions_with_two_inputs.csv` - Test predictions
- `eval_results.csv` - Evaluation metrics

## Evaluation Metrics

The models are evaluated using **ROUGE scores** which measure the quality of generated text:

### ROUGE Metrics Explained

- **ROUGE-1**: Overlap of unigrams (single words) between generated and reference text
- **ROUGE-2**: Overlap of bigrams (two consecutive words)
- **ROUGE-L**: Longest Common Subsequence based statistics
- **ROUGE-Lsum**: ROUGE-L applied at summary level

### Expected Score Ranges

- **Good performance**: ROUGE-1 > 0.3, ROUGE-2 > 0.15, ROUGE-L > 0.25
- **Excellent performance**: ROUGE-1 > 0.5, ROUGE-2 > 0.3, ROUGE-L > 0.4

### Viewing Results


# Results are automatically displayed during training
# And saved to eval_results.csv for detailed analysis
import pandas as pd
results = pd.read_csv("eval_results.csv")
print(results)




After training, test the model:


from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# Load trained model
tokenizer = AutoTokenizer.from_pretrained("./t5-comment-model")
model = AutoModelForSeq2SeqLM.from_pretrained("./t5-comment-model")

# Generate comment
code_input = "before_code </s> after_code"
inputs = tokenizer(code_input, return_tensors="pt")
outputs = model.generate(**inputs, max_length=50)
comment = tokenizer.decode(outputs[0], skip_special_tokens=True)
print("Generated comment:", comment)


## Troubleshooting

- **Memory issues**: Reduce batch_size in training arguments
- **CUDA errors**: Models will automatically use CPU if GPU unavailable
- **File not found**: Ensure you're in the project root directory
- **Package conflicts**: Install in fresh virtual environment if needed
- **ROUGE score errors**: Run `pip install rouge-score evaluate` separately if needed
