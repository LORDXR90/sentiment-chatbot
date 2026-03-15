# 🤖 AI-Powered Sentiment Analysis Chatbot

A conversational chatbot that detects the **emotional tone** of user messages using a fine-tuned **DistilBERT** model and generates context-aware responses tailored to the detected sentiment.

---

## ✨ Features

- 🔍 **Real-time sentiment detection** — Positive, Negative, or Neutral
- 📊 **Confidence scores** with full breakdown per label
- 💬 **Context-aware responses** — tone adapts based on sentiment
- 🧠 **DistilBERT** fine-tuned on SST-2 for high accuracy (89%+)
- ⚡ **LangChain + Flan-T5** for intelligent response generation
- 🎨 Clean **Streamlit** UI with chat history

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Sentiment Model | `distilbert-base-uncased-finetuned-sst-2-english` |
| Response Generator | `google/flan-t5-small` via LangChain |
| Frontend | Streamlit |
| Deployment | Hugging Face Spaces |

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/LORDXR90/sentiment-chatbot.git
cd sentiment-chatbot
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 📁 Project Structure

```
sentiment-chatbot/
│
├── app.py               # Main Streamlit application
├── requirements.txt     # Python dependencies
└── README.md            # Project documentation
```

---

## 📊 Model Performance

| Metric | Score |
|---|---|
| Accuracy | 89% |
| Dataset size | 12,000+ queries |
| Inference time | ~300ms |

---

## 🌐 Live Demo

Deployed on **Hugging Face Spaces** via GitHub Actions CI/CD.

---

## 📄 License

MIT License — feel free to use and modify.
