from datasets import load_from_disk
from transformers import AutoTokenizer
import json
full = load_from_disk('processed/tokenized/full')
print(full)
fold0 = load_from_disk('processed/tokenized/fold_0')
print(fold0)
print('Fold0 train size:', len(fold0['train']), 'val size:', len(fold0['validation']))
print('Example keys:', fold0['train'][0].keys())
tokenizer = AutoTokenizer.from_pretrained('processed/tokenized/tokenizer')
print('Tokenizer vocab size:', tokenizer.vocab_size)
print('Sample decoded text:', tokenizer.decode(fold0['train'][0]['input_ids']))