# ⚖️ Belgian Labour Law RAG Chatbot

An AI-powered legal assistant that answers questions regarding Belgian labour law. This system uses Retrieval-Augmented Generation (RAG) to provide accurate, English-language answers based strictly on original Dutch legal texts.

## 🌟 Key Features
Article-Aware Splitting: Custom regex logic ensures that legal articles (e.g., Artikel 7) are kept intact during processing.

Multilingual Intelligence: Queries are asked in English, but the system retrieves and reasons over original Dutch sources.

Metadata Citations: Every answer includes the specific Law Title and Article Number used as a source.

Strict Grounding: The model is constrained to answer only from the provided documents, preventing hallucinations.

## 📂 Project Structure
```
GENAI-LEGAL-RAG-SYSTEM/
├── rag_corpus/
│   └── belgian-labour-law/
│       ├── 01_arbeidswet_1971.txt        # Labour Act of 1971
│       ├── 02_arbeidscontracten.txt      # Employment Contracts Act
│       ├── 03_welzijn_op_werk.txt        # Well-being at Work Act
│       └── 04_feestdagenwet.txt          # Public Holidays Act
├── vectorstore/
│   └── db_faiss/                         # Local FAISS index files
├── .env                                  # API Keys (Git ignored)
├── .gitignore                            # Prevents uploading .env/indexes
├── ingest.py                             # Document processing script
├── bot.py                                # Chat interface script
└── requirements.txt                      # Project dependencies
````

## 🛠️ Technical Workflow
### 1. Ingestion (ingest.py)

This script builds the "Knowledge Base" by performing the following steps:

Loading: Scans the rag_corpus for .txt files.

Metadata Extraction: Captures the ## Title header from each file for future citations.

Article-Aware Splitting: Uses regex to identify headers like "Artikel 1" or "Art. 3bis." It creates overlapping chunks to ensure the context of the previous article is preserved.

Embedding: Converts text into high-dimensional vectors using Google's text-embedding-004 model.

Vector Storage: Saves the mathematical "index" locally using FAISS for fast retrieval.

### 2. Retrieval & Generation (bot.py)

This script acts as the user interface:

Retrieval: When a user asks a question, the system finds the top 3 most relevant Dutch legal snippets using semantic search.

Augmentation: The snippets are combined with their metadata (Title/Article) and injected into a strict system prompt.

Generation: Gemini 2.5 Flash translates the concepts on-the-fly and generates a factual English response based solely on the retrieved Dutch context.

## 🚀 Getting Started
### Prerequisites

* Python 3.10+

* A Google AI Studio API Key (Gemini)

### Installation

1. Clone the repository and navigate to the folder.

2. Create a virtual environment and install dependencies:  

    ````pip install -r requirements.txt````

3. Create a .env file in the root directory and add your key:
   
   ````GOOGLE_API_KEY=your_api_key_here````

### Usage

**Step 1: Build the Vector Database** Run the ingestion script. You will see a progress bar indicating the status of the embedding process.

````python ingest.py````

**Step 2: Start the Chatbot** Interact with the legal documents via the terminal.


````python bot.py````

## ⚖️ Disclaimer
This tool is for educational purposes only and provides information based on a limited dataset. It does not constitute legal advice.
