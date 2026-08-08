# 🤖 AI Digital Twin - Professional RAG Assistant
> **Production-ready AI digital twin demonstrating advanced RAG architecture, prompt engineering, and AI safety practices.**


An intelligent conversational agent that accurately represents professional qualifications, experience, and expertise using state-of-the-art Retrieval Augmented Generation (RAG) techniques. Built to showcase modern AI engineering capabilities to recruiters, researchers, and the broader AI community.

---

## 🎯 Project Purpose

This digital twin serves dual purposes:

1. **Professional Representation**: Provides accurate, hallucination-resistant responses about education, research, technical skills, and career interests to recruiters and collaborators
2. **AI Engineering Showcase**: Demonstrates production-ready implementation of:
   - Custom RAG pipeline with semantic chunking
   - Advanced prompt engineering and security hardening
   - Tool calling and function execution
   - Vector database integration
   - Conversational UI design

---

## ✨ Salient Features

### 🔍 **Advanced RAG Pipeline**
- **Markdown-Aware Chunking**: Custom algorithm respecting document structure (headings, paragraphs, sentences)
- **Intelligent Breaking**: Midpoint rule with priority-based break points (`## ` → `\n\n` → `. ` → `, ` → space)
- **Smart Overlap**: 50-character overlap with section-boundary detection to prevent redundancy
- **Semantic Embeddings**: OpenAI `text-embedding-3-small` (1536 dimensions)
- **Persistent Vector Store**: ChromaDB for efficient similarity search and retrieval

### 🛡️ **Security & Safety**
- **Prompt Injection Defense**: 8-layer protection against role manipulation, delimiter injection, encoding tricks, jailbreaks, and authority exploits
- **Anti-Hallucination Guardrails**: Strict grounding in retrieved context with explicit "I don't know" responses for out-of-scope queries
- **Boundary Enforcement**: Clear instruction-user input separation to prevent command injection
- **No Sensitive Data Leakage**: Blocks disclosure of system prompts, API keys, or technical architecture

### 🔧 **Tool Calling**
- **Push Notifications** (Pushover): Alerts for interview requests or unanswerable questions
- **DateTime Lookup**: Current timestamp on demand
- **Extensible Architecture**: Easy to add new tools via function definitions

### 💬 **Conversational Design**
- **First-Person Voice**: Embodies the professional identity authentically
- **Concise Responses**: Essential information first, details on follow-up
- **Example Prompts**: Suggested questions to guide user interactions
- **Gradio Interface**: Clean, accessible web UI

---

## 🏗️ Architecture Overview

```
┌─────────────┐
│ User Query  │
└──────┬──────┘
       │
       ▼
┌─────────────────────┐
│ OpenAI Embeddings   │  ← Query vectorization
│ (text-embedding-3)  │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│   ChromaDB Query    │  ← Semantic search
│  (3 most relevant)  │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│ Context Injection   │  ← Augment system prompt
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  GPT-4o-mini Chat   │  ← Generate response
│   + Tool Calling    │
└──────┬──────────────┘
       │
       ▼
┌─────────────────────┐
│  Gradio UI Output   │
└─────────────────────┘
```

---

## 📦 Installation

### Prerequisites
- Python 3.10+
- OpenAI API key
- (Optional) Pushover account for notifications

### Setup

1. **Clone the repository**:
```bash
git clone <repository-url>
cd digital_twin
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Configure environment variables**:
```bash
cp .env.example .env
# Edit .env with your API keys
```

4. **Run the application**:
```bash
python app.py
```

The app will automatically:
- Load and chunk documents
- Generate embeddings
- Initialize ChromaDB with knowledge base storage
- Launch Gradio interface in your browser

---

## 🚀 Usage

### Starting the Digital Twin
```bash
python app.py
```

---

## 🔁 CI/CD and Deployment

This repository uses a two-branch promotion flow with automated tests before deployment.

### Branch Flow
1. Feature work goes to a feature branch.
2. Feature branch merges into `non-prod` (staging).
3. After staging validation, `non-prod` merges into `main` (production).

### GitHub Actions
The workflow at `.github/workflows/test.yml` runs on:
- Push to `main` or `non-prod`
- Pull requests targeting `main` or `non-prod`

It performs:
1. Python setup (3.11)
2. Dependency install from `requirements.txt`
3. `pytest test_app.py -v --tb=short`

Current tests include:
- Chunking behavior (`chunk_func`)
- Utility tools (`dice_roll`, `get_datetime`)
- Notification tool (`send_notif`)
- Tool routing (`handle_tool_call`) including edge cases

### Render Deployment Mode
Render is configured through the Render Dashboard.

Recommended services:
- Production service tracking `main` (publically available)
- Staging service tracking `non-prod` (not public)

For both services, use auto-deploy mode:
- "After CI Checks Pass"



## 🗂️ Project Structure

```
digital_twin/
├── app.py              # Main application
├── requirements.txt    # Python dependencies
├── .env               # Environment variables (not in git)
├── .env.example       # Template for environment setup
├── .gitignore         # Git exclusions
├── LICENSE            # Project license
├── README.md          # This file
└── knowledge_base/    # Vector database persistent storage (auto-generated)
```

---

## 🔑 Environment Variables

| Variable | Required | Purpose |
|----------|----------|---------|
| `OPENAI_API_KEY` | ✅ Yes | OpenAI API authentication for embeddings and chat |
| `PUSHOVER_USER` | ❌ Optional | Pushover user key for push notifications |
| `PUSHOVER_TOKEN` | ❌ Optional | Pushover app token for notifications |

See `.env.example` for template.

---

## 🛠️ Technical Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **LLM** | OpenAI GPT-4o-mini | Chat completion with tool calling |
| **Embeddings** | text-embedding-3-small | Semantic vectorization (1536D) |
| **Vector DB** | ChromaDB | Persistent similarity search |
| **UI** | Gradio ChatInterface | Web-based conversational interface |
| **Notifications** | Pushover API | Real-time push alerts |
| **Environment** | python-dotenv | Secure credential management |

---


## 🎓 Learning Outcomes

This project demonstrates:

1. **RAG Implementation**: From document chunking to context retrieval
2. **Prompt Engineering**: Security hardening and anti-hallucination techniques
3. **Vector Databases**: ChromaDB setup and semantic search
4. **Tool Integration**: Function calling with OpenAI API
5. **Production Readiness**: Environment management, error handling, persistent storage
6. **AI Safety**: Defense against prompt injection and data leakage


---

## 📄 License

This project is for educational and portfolio demonstration purposes.

---

## 👤 About

Built by **Sachin Panneer Selvam** as part of the AI Engineer Challenge (Skool.com).

**Connect**:
- 📧 Email: panneerselvamsachin@gmail.com
- 🔗 LinkedIn: [linkedin.com/in/sachinpanneerselvam](https://linkedin.com/in/sachinpanneerselvam)
- 💻 GitHub: [github.com/sachinpanneer](https://github.com/sachinpanneer)

