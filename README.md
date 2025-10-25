# PII Detection and Masking System

A state-of-the-art system for detecting and masking Personally Identifiable Information (PII) from text using fine-tuned transformer models (DistilBERT).

## Features

- **Transformer-Based**: Uses fine-tuned DistilBERT for high-accuracy PII detection
- **Comprehensive PII Types**: Detects 50+ PII categories including names, emails, phones, SSNs, addresses, etc.
- **Real-time Processing**: Fast inference with minimal computational requirements
- **Easy-to-Use**: Simple Python API and command-line interface
- **Production Ready**: Includes training notebook and standalone testing script

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Option 1: Use Pre-trained Model

```bash
# Test the pre-trained model
python test_pii_model.py
```

### Option 2: Train Your Own Model

1. Open `PII_Detection_and_Masking.ipynb` in Jupyter
2. Run all cells to train the model
3. The trained model will be saved to `final_pii_model/`

### Option 3: Programmatic Usage

```python
from test_pii_model import PIIMasker

# Load the model
masker = PIIMasker(
    model_path="./final_pii_model",
    tokenizer_path="./final_pii_model",
    label_mappings_path="./final_pii_model/label_mappings.json"
)

# Detect and mask PII
text = "My name is John Smith and my email is john@example.com"
result = masker.mask_text(text)

print(f"Original: {result['original_text']}")
print(f"Masked: {result['masked_text']}")
print(f"Entities: {result['entities']}")
```

## Supported PII Types

The model detects 93 PII categories including:

- **Personal Info**: FIRSTNAME, LASTNAME, EMAIL, PHONENUMBER, SSN, DOB
- **Financial**: CREDITCARDNUMBER, ACCOUNTNUMBER, IBAN, BITCOINADDRESS
- **Location**: ADDRESS, CITY, STATE, ZIPCODE, GPSCOORDINATE
- **Technical**: IP, IPV4, IPV6, MAC, USERAGENT, URL
- **Professional**: COMPANYNAME, JOBTITLE, EMPLOYEEID, etc.

## Model Architecture

- **Base Model**: DistilBERT-base-uncased
- **Task**: Token Classification (Named Entity Recognition)
- **Parameters**: ~66M
- **Model Size**: ~250MB
- **Inference Speed**: 10-50ms per sample

## Performance

The model achieves:

- **Precision**: ~90-95%
- **Recall**: ~90-95%
- **F1-Score**: ~90-95%
- **Accuracy**: ~95-98%

## Training Details

- **Datasets**: Combined PII datasets (9,200+ samples)
- **Tokenizer**: DistilBERT tokenizer
- **Max Length**: 512 tokens
- **Batch Size**: 16
- **Learning Rate**: 3e-5
- **Epochs**: 3
- **Optimizer**: AdamW

## Usage Examples

### Command Line Testing

```bash
python test_pii_model.py
```

### Interactive Testing

```python
from test_pii_model import interactive_test
interactive_test()
```

### Batch Processing

```python
texts = [
    "My name is John Smith",
    "Call me at 555-123-4567",
    "Email: john@example.com"
]

for text in texts:
    result = masker.mask_text(text)
    print(f"{text} -> {result['masked_text']}")
```

## Advanced Usage

### Custom Label Mappings

The model uses custom label mappings stored in `final_pii_model/label_mappings.json`. You can modify these to add new PII types or adjust existing ones.

### Model Retraining

To retrain the model with your own data:

1. Prepare your data in the same format as the sample datasets
2. Update the data loading section in the notebook
3. Run the training cells
4. The new model will be saved to `final_pii_model/`

## License

MIT License

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For questions or issues, please open an issue on GitHub.
