import tensorflow as tf
import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

### load the model
model = load_model('next_word_lstm.h5')

### Load the tokenizer
with open('tokenizer.pickle', 'rb') as handle:
    tokenizer = pickle.load(handle)

### Function to predict the next word
def predict_next_word(model,tokenizer,text,max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-[max_sequence_len-1]:]
    token_list = pad_sequences([token_list], maxlen = max_sequence_len, padding = 'pre')
    prediction = model.predict(token_list, verbose=0)
    predict_word_index = np.argmax(prediction, axis=1)
    for word, index in tokenizer.word_index.items():
        if index == predict_word_index:
            return word
    return None

### Streamlit App
st.title("Next Word prediction with LSTM and Early Stopping")
input_text = st.text_input("enter the sequnence of words")
if st.button("Predict the next word"):
    max_sequence_len = model.input_shape[1]+1
    next_word = predict_next_word(model, tokenizer,input_text, max_sequence_len)
    st.write(f"Next Word: {next_word}")