
# 📖 INSANE FULL REVISION MAP (Day-1 → Day-25)

---
## 📑 Table of Contents
1. [Supervised vs Unsupervised Learning](#1-supervised-vs-unsupervised-learning)
2. [Feature Engineering & Embeddings](#2-feature-engineering--embeddings)
3. [Classification Algorithms](#3-classification-algorithms)
4. [Neural Networks & CNNs](#4-neural-networks--cnns)
5. [NLP & Sequence Models](#5-nlp--sequence-models)
6. [Retrieval-Augmented Generation (RAG)](#6-retrieval-augmented-generation-rag)
7. [Pretraining Objectives](#7-pretraining-objectives-mlm-clm-seq2seq)
8. [Finetuning (Full vs LoRA)](#8-finetuning-full-vs-lora)
9. [Instruction Tuning (SFT)](#9-instruction-tuning-sft)
10. [RLHF](#10-rlhf-reinforcement-learning-with-human-feedback)

---

## 1. Supervised vs Unsupervised Learning
**Sub-Days Covered:** Day-1

### Core Idea
- Supervised = learn from labels (`X → Y`).
- Unsupervised = no labels, discover structure.

### 🔹 Project: House Price Predictor (Supervised Regression)
```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```
**Heart:** `.fit()` = learning, `.predict()` = inference.

**Knobs:** Polynomial features, scaling.  
**Interview Q:** Why R² for regression?  
**Refinement:** Add Ridge/Lasso.

---

### 🔹 Project: Customer Segmentation (Unsupervised Clustering)
```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X)
labels = kmeans.labels_
```
**Heart:** `n_clusters`, `.labels_`.  
**Knobs:** Change cluster size.  
**Interview Q:** How to choose k? Elbow method.  
**Refinement:** Try DBSCAN.

---

## 2. Feature Engineering & Embeddings
**Sub-Days Covered:** Day-2 → Day-4

### 🔹 Project: Movie Recommender (TF-IDF + Cosine)
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(movies['description'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
```
**Heart:** `fit_transform()`, `cosine_similarity()`.  
**Knobs:** n-grams, vocab size.  
**Refinement:** Replace TF-IDF with embeddings.

---

### 🔹 Project: Fake News Detector (PassiveAggressiveClassifier)
```python
from sklearn.linear_model import PassiveAggressiveClassifier

vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(news['text'])
y = news['label']

model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```
**Heart:** PA for streaming.  
**Knobs:** `max_iter`, `C`.  
**Refinement:** Use sentence embeddings.

---

## 3. Classification Algorithms
**Sub-Days Covered:** Day-5 → Day-7

### 🔹 Project: Sentiment Analysis
```python
from sklearn.linear_model import LogisticRegression

X = vectorizer.fit_transform(reviews)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
```
**Heart:** Logistic → probability.  
**Knobs:** Regularization, iterations.  
**Refinement:** Neural sentiment model.

---

## 4. Neural Networks & CNNs
**Sub-Days Covered:** Day-8 → Day-10

### 🔹 Project: Image Classifier (CNN)
```python
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(64,64,3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
```
**Heart:** Conv → Pool → Dense → Softmax.  
**Knobs:** Filters, epochs.  
**Refinement:** Try ResNet transfer learning.

---

### 🔹 Project: Drone Image Detector (YOLO)
```python
model = YOLO("yolov5s.pt")
results = model.predict(source="drone_images/")
```
**Knobs:** Confidence, NMS.  
**Refinement:** Train on custom dataset.

---

## 5. NLP & Sequence Models
**Sub-Days Covered:** Day-11 → Day-13

### 🔹 Project: Image Caption Generator (ViT + GPT-2)
```python
from transformers import VisionEncoderDecoderModel

model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
caption = model.generate(pixel_values, max_length=50, num_beams=4)
```
**Heart:** Encoder (image) → Decoder (text).  
**Knobs:** max_length, beams.  
**Refinement:** Add temperature control.

---

### 🔹 Project: Rule-Based Chatbot
```python
responses = {"hello": "Hi!", "bye": "Goodbye!"}
```
**Refinement:** Upgrade to neural chatbot.

---

## 6. Retrieval-Augmented Generation (RAG)
**Sub-Days Covered:** Day-14 → Day-18

### 🔹 Project: RAG QA Bot (FAISS + LLM)
```python
from langchain.vectorstores import FAISS
from langchain.embeddings import OpenAIEmbeddings
from langchain.chains import RetrievalQA

embeddings = OpenAIEmbeddings()
docsearch = FAISS.from_texts(docs, embeddings)
retriever = docsearch.as_retriever(search_kwargs={"k":3})

qa = RetrievalQA.from_chain_type(llm, retriever=retriever)
answer = qa.run("What is RAG?")
```
**Heart:** `retriever.get_relevant_documents()`.  
**Knobs:** top-k, chunk size.  
**Refinement:** Add hybrid retrieval.

---

### 🔹 Project: Audio Transcriber + Summarizer (RAG-powered)
```python
import whisper
model = whisper.load_model("base")
result = model.transcribe("meeting.mp3")

from langchain.text_splitter import RecursiveCharacterTextSplitter
splitter = RecursiveCharacterTextSplitter(chunk_size=500)
chunks = splitter.split_text(result["text"])

docsearch = FAISS.from_texts(chunks, embeddings)
qa = RetrievalQA.from_chain_type(llm, retriever=docsearch.as_retriever())
summary = qa.run("Summarize meeting in 5 bullet points")
```
**Heart:** `whisper.transcribe()`, `splitter.split_text()`.  
**Knobs:** chunk_size, summarization style.  
**Refinement:** Add speaker diarization.

---

## 7. Pretraining Objectives (MLM, CLM, Seq2Seq)
**Sub-Day:** Day-22

```python
inputs = tokenizer("AI is the future", return_tensors="pt")
labels = inputs.input_ids.detach().clone()

mask = torch.bernoulli(torch.full(labels.shape, 0.15)).bool()
inputs.input_ids[mask] = tokenizer.mask_token_id
labels[~mask] = -100

outputs = model(**inputs, labels=labels)
loss = outputs.loss
```
**Heart:** `labels[~mask] = -100`.  
**Knobs:** mask ratio.  
**Refinement:** Build toy Seq2Seq.

---

## 8. Finetuning (Full vs LoRA)
**Sub-Day:** Day-23

```python
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"]
)
model = get_peft_model(base_model, lora_config)
```
**Heart:** LoRA adapters.  
**Knobs:** r, alpha, dropout.  
**Refinement:** Try prefix-tuning.

---

## 9. Instruction Tuning (SFT)
**Sub-Day:** Day-24

```python
prompt = f"Instruction: {row['instruction']}

Response: {row['output']}"
dataset = [{"input": prompt, "output": row['output']} for row in data]
```
**Heart:** Consistent instruction-response pairs.  
**Knobs:** dataset size, format.  
**Refinement:** Use Alpaca/Dolly data.

---

## 10. RLHF (Reinforcement Learning with Human Feedback)
**Sub-Day:** Day-25

```python
logits = policy_model(input_ids)
rewards = reward_model(logits, reference_outputs)

loss = -torch.mean(log_probs * rewards) + kl_penalty * kl_divergence
```
**Heart:** Reward model + PPO loss.  
**Knobs:** KL penalty, learning rate.  
**Refinement:** Explore DPO/RLAIF.

---
