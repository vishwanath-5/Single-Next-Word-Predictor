import pickle
import torch
from nltk.tokenize import word_tokenize
import nltk
nltk.download('punkt_tab')
from torch import nn


def text_to_indices(sentence, vocab):
  numerical_sentence = []
  for token in sentence:
    if token in vocab:
      numerical_sentence.append(vocab[token])
    else:
      numerical_sentence.append(vocab['<unk>'])
  return numerical_sentence

def prediction(model, vocab, text):
  device = next(model.parameters()).device
  tokenized_text = word_tokenize(text.lower())
  numerical_text = text_to_indices(tokenized_text, vocab)
  padded_text = torch.tensor([0]*(171 - len(numerical_text)) + numerical_text, dtype=torch.long, device=device).unsqueeze(0)
  output = model(padded_text)
  value, index = torch.max(output, dim=1)
  return text + ' ' + list(vocab.keys())[index]
