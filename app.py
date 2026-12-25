import streamlit as st 
from helper import prediction
import pickle
import sys
from model import LSTMModel
sys.modules['__main__'].LSTMModel = LSTMModel

model = pickle.load(open('model.pkl', 'rb'))

vocab = pickle.load(open('vocab.pkl', 'rb'))

st.title("Single Next Word Predictor")

text = st.text_input('Enter the text for next Word: ')
if st.button('Predict'):
    predicted_word = prediction(model, vocab, text)
    st.header(f'Next Word would be: {predicted_word.split()[-1]}')
