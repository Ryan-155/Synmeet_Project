import streamlit as st
from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained("t5-small")
model = T5ForConditionalGeneration.from_pretrained("t5-small")

def summarize(text):
    inputs = tokenizer("summarize: " + text, return_tensors="pt", truncation=True)
    output = model.generate(inputs["input_ids"], max_length=80)
    return tokenizer.decode(output[0], skip_special_tokens=True)

st.title("SynMeet Summarizer")

text = st.text_area("Enter Meeting Text")

if st.button("Summarize"):
    st.write(summarize(text))