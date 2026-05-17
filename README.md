# Qollabb AI — Customer Support Chatbot

**AI-Driven Customer Support Chatbot** developed as part of an MBA project by Sista Sai Arun (ERP ID: 241114775) at Dr. D. Y. Patil Vidyapeeth, Centre for Online Learning, Pune — 2024–2026.

## Project Overview

This repository contains the prototype source code for an AI-powered customer support chatbot built for **Qollabb.com**, a conversational AI SaaS company based in Bengaluru, India. The chatbot handles customer queries across e-commerce, BFSI, telecom, and healthcare sectors.

**Achieved intent recognition accuracy: ~88.1% (F1: 0.879) on a 4,200-query dataset.**

---

## Repository Structure

```
qollabb-chatbot/
├── intent_classifier/
│   └── intent_classifier.py      # Fine-tunes multilingual BERT for intent classification
├── rasa_config/
│   ├── domain.yml                # Rasa domain — intents, entities, slots, responses
│   └── stories.yml               # Rasa dialogue stories (conversation flows)
├── actions/
│   └── actions.py                # Custom Rasa action: CRM lookup + sentiment check
├── frontend/
│   └── index.html                # Chat UI widget (web frontend)
├── requirements.txt
└── README.md
```

---

## Modules

### A3.1 — Intent Classifier (`intent_classifier/intent_classifier.py`)
- Fine-tunes `bert-base-multilingual-cased` on a labelled CSV of customer queries
- Classifies into 7 intents: `order_status`, `refund_request`, `product_info`, `complaint`, `greet`, `goodbye`, `escalate`
- Uses Hugging Face `Trainer` API with 4 epochs, batch size 16, learning rate 2e-5

### A3.2 — Rasa Dialogue Config (`rasa_config/`)
- `domain.yml`: defines intents, entities (order_id), slots, utterances, and custom actions
- `stories.yml`: defines the "check order status" conversation story

### A3.3 — Custom Action: CRM Fetch (`actions/actions.py`)
- Invoked by Rasa when order_status intent is triggered
- Runs **sentiment analysis** via TextBlob; escalates if polarity < -0.4
- Calls Qollabb Order Management API; returns status + ETA or prompts for correction

### Frontend (`frontend/index.html`)
- Standalone chat widget — HTML + CSS + JS (no build step needed)
- Simulates the Qollabb AI Suite chat interface

---

## System Architecture

```
USER INTERFACE LAYER
Web Chat │ Mobile App │ WhatsApp Business │ Facebook Messenger │ Voice (IVR)
                              ↓
NLP / NLU PIPELINE
Tokenization → Intent Classification → Entity Recognition → Sentiment Analysis
                              ↓
DIALOGUE MANAGEMENT LAYER
Context Tracker │ Policy Engine │ Fallback Handler │ Human Handoff
                              ↓
INTEGRATION LAYER (APIs)
CRM (Salesforce / Zoho) │ Order Management │ Knowledge Base │ Payment Gateway
                              ↓
ANALYTICS & MONITORING LAYER
Conversation Logs │ Performance Dashboards (Power BI) │ Continuous Learning Loop
```

---

## Setup & Run

```bash
# 1. Clone & install dependencies
git clone https://github.com/qollabb/ai-chatbot.git
cd qollabb-chatbot
pip install -r requirements.txt

# 2. Train the intent classifier
cd intent_classifier
python intent_classifier.py

# 3. Train and run Rasa
cd ../rasa_config
rasa train
rasa run --enable-api

# 4. Run custom actions server (in a separate terminal)
cd ../actions
rasa run actions

# 5. Open the frontend
open ../frontend/index.html
```

---

## Key Performance Metrics (Post-Deployment)

| Metric | Pre-Deployment | Post-Deployment |
|---|---|---|
| Average Response Time | 4–6 minutes | < 5 seconds |
| First Contact Resolution | 62% | 82% |
| Customer Satisfaction (CSAT) | 3.8 / 5 | 4.4 / 5 |
| Cost per Query | ₹35–₹50 | ₹4–₹8 |
| Intent Recognition Accuracy | N/A | ~88% |

---

## Technologies Used

- Python 3.10, Rasa 3.6, Hugging Face Transformers, BERT
- spaCy, NLTK, TextBlob, scikit-learn, TensorFlow
- FastAPI, Postman (API testing)
- Salesforce / Zoho CRM Integration

## Author

**Sista Sai Arun** — MBA (AI & ML), Sem IV  
Dr. D. Y. Patil Vidyapeeth, Centre for Online Learning, Pune  
ERP ID: 241114775 | PRN: 2405020015664  
Supervisor: Vikas Kumar Atray
