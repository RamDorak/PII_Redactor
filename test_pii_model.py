#!/usr/bin/env python3
"""
Standalone script to test the trained PII detection and masking model.
This script loads the saved model and tests it with various sample data.
"""

import json
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from typing import List, Dict, Any

class PIIMasker:
    """Class for PII detection and masking."""
    
    def __init__(self, model_path: str, tokenizer_path: str, label_mappings_path: str):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        
        # Load label mappings
        with open(label_mappings_path, 'r') as f:
            mappings = json.load(f)
            self.id2label = mappings['id2label']
            self.label2id = mappings['label2id']
        
        use_mps = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        self.device = torch.device("mps" if use_mps else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded on device: {self.device}")
    
    def detect_pii(self, text: str) -> List[Dict[str, Any]]:
        """Detect PII entities in text."""
        # Tokenize with offset mapping to get character positions
        encoding = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
            return_offsets_mapping=True
        )
        
        offset_mapping = encoding.pop("offset_mapping").squeeze().tolist()
        encoding = encoding.to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**encoding)
        
        predictions = outputs.logits.argmax(dim=-1).squeeze().tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(encoding["input_ids"].squeeze())
        
        # Ensure predictions is a list
        if not isinstance(predictions, list):
            predictions = [predictions]
        
        # Extract entities with character offsets
        entities = []
        current_entity = None
        
        for i, (token, pred_id, offset) in enumerate(zip(tokens, predictions, offset_mapping)):
            # Normalize offset to (start, end)
            if isinstance(offset, list):
                start, end = offset[0], offset[1]
            else:
                start, end = offset
            # Skip special tokens or empty spans
            if token in ['[CLS]', '[SEP]', '[PAD]'] or start == end:
                continue
                
            label = self.id2label[str(pred_id)]
            
            # Skip non-entity tokens
            if label == 'O':
                if current_entity:
                    entities.append(current_entity)
                    current_entity = None
                continue
            
            if label.startswith('B-'):
                # Start of new entity
                if current_entity:
                    entities.append(current_entity)
                    
                entity_type = label[2:]  # Remove 'B-' prefix
                current_entity = {
                    'text': text[start:end],
                    'label': entity_type,
                    'start': start,
                    'end': end
                }
            elif label.startswith('I-') and current_entity:
                # Continue current entity - check if label matches
                entity_type = label[2:]  # Remove 'I-' prefix
                if entity_type == current_entity['label']:
                    # Extend the entity to include this token
                    current_entity['end'] = end
                    current_entity['text'] = text[current_entity['start']:current_entity['end']]
                else:
                    # Different entity type, save current and start new
                    entities.append(current_entity)
                    current_entity = {
                        'text': text[start:end],
                        'label': entity_type,
                        'start': start,
                        'end': end
                    }
        
        # Add last entity if exists
        if current_entity:
            entities.append(current_entity)
        
        return entities
    
    def mask_text(self, text: str) -> Dict[str, Any]:
        """Mask PII entities in text."""
        entities = self.detect_pii(text)
        
        # Sort entities by start position (reverse order for replacement)
        sorted_entities = sorted(entities, key=lambda x: x['start'], reverse=True)
        
        # Create masked text by replacing entities with labels
        masked_text = text
        replacements = {}
        
        # Replace from end to start to maintain correct positions
        for i, entity in enumerate(sorted_entities):
            mask_label = f"[{entity['label']}_{len(sorted_entities) - i}]"
            masked_text = masked_text[:entity['start']] + mask_label + masked_text[entity['end']:]
            replacements[mask_label] = entity['text']
        
        return {
            'original_text': text,
            'masked_text': masked_text,
            'entities': entities,
            'replacements': replacements
        }

def test_pii_model():
    """Test the PII model with various sample data."""
    print("🔍 PII Detection and Masking Model Test")
    print("=" * 60)
    
    # Load the model
    try:
        masker = PIIMasker(
            model_path="./pii_model_final",
            tokenizer_path="./pii_model_final", 
            label_mappings_path="./pii_model_final/label_mappings.json"
        )
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Test cases
    test_samples = [
        {
            "description": "Personal Information",
            "text": "Hi, my name is John Smith and I live at 123 Main Street, New York, NY 10001. You can reach me at john.smith@email.com or call me at (555) 123-4567."
        },
        {
            "description": "Financial Information", 
            "text": "My credit card number is 4532-1234-5678-9012 and the CVV is 123. My SSN is 123-45-6789 and my bank account is 987654321."
        },
        {
            "description": "Professional Information",
            "text": "Dr. Sarah Johnson works at Microsoft Corporation. Her employee ID is EMP-789456 and her work email is sarah.johnson@microsoft.com. She can be reached at +1-425-555-0123."
        },
        {
            "description": "Mixed PII Types",
            "text": "The meeting is scheduled for March 15, 2024 at 2:00 PM EST. Please contact Alice Brown at alice.brown@company.com or call 212-555-0199. The address is 456 Business Ave, Suite 200, Los Angeles, CA 90210."
        },
        {
            "description": "Minimal PII",
            "text": "This is a regular sentence without any personal information. It contains no names, addresses, or contact details."
        },
        {
            "description": "Complex Address",
            "text": "Please send the package to 789 Oak Street, Apartment 4B, San Francisco, CA 94102. The recipient is Maria Garcia."
        },
        {
            "description": "Multiple Emails and Phones",
            "text": "Contact us at support@company.com or sales@company.com. Call our main line at 1-800-555-0199 or our direct line at 555-987-6543."
        }
    ]
    
    # Test each sample
    for i, sample in enumerate(test_samples, 1):
        print(f"\n--- Test Case {i}: {sample['description']} ---")
        print(f"Original: {sample['text']}")
        
        try:
            # Detect and mask PII
            result = masker.mask_text(sample['text'])
            
            print(f"Masked:   {result['masked_text']}")
            print(f"Entities found: {len(result['entities'])}")
            
            if result['entities']:
                print("Detected PII:")
                for entity in result['entities']:
                    print(f"  • '{entity['text']}' → {entity['label']}")
            else:
                print("  No PII detected.")
                
            print("-" * 50)
            
        except Exception as e:
            print(f"Error processing sample: {e}")
            print("-" * 50)

def interactive_test():
    """Interactive testing function."""
    print("\nInteractive PII Testing")
    print("=" * 40)
    
    # Load the model
    try:
        masker = PIIMasker(
            model_path="./pii_model_final",
            tokenizer_path="./pii_model_final",
            label_mappings_path="./pii_model_final/label_mappings.json"
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    print("Enter your text to test PII detection (or 'quit' to exit):")
    
    while True:
        try:
            user_text = input("\nYour text: ").strip()
            
            if user_text.lower() in ['quit', 'exit', 'q', '']:
                print("Exiting...")
                break
            
            # Detect and mask PII
            result = masker.mask_text(user_text)
            
            print(f"\nOriginal: {result['original_text']}")
            print(f"Masked:   {result['masked_text']}")
            print(f"Entities found: {len(result['entities'])}")
            
            if result['entities']:
                print("\nDetected PII:")
                for entity in result['entities']:
                    print(f"  • '{entity['text']}' → {entity['label']}")
            else:
                print("  No PII detected.")
                
            print("-" * 40)
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            print("-" * 40)

if __name__ == "__main__":
    import sys
    
    print("Starting PII Model Testing...")
    
    # Run pre-defined tests
    test_pii_model()
    
    # Ask if user wants interactive testing (only if terminal is interactive)
    if sys.stdin.isatty():
        print("\n" + "=" * 60)
        try:
            response = input("Would you like to run interactive testing? (y/n): ").strip().lower()
            
            if response in ['y', 'yes']:
                interactive_test()
        except (EOFError, KeyboardInterrupt):
            pass
    
    print("\nTesting complete!")
