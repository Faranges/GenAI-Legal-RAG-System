import os
from dotenv import load_dotenv
import time
import re
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load the GEMINI_API_KEY from .env file
load_dotenv()

# --- 1. Paths ---
DOCS_PATH = "./rag_corpus/belgian-labour-law"
VECTOR_DB_PATH = "vectorstore/db_faiss"

print(f"🔄 Loading documents from: {DOCS_PATH}")

loader = DirectoryLoader(DOCS_PATH, glob="**/*.txt", loader_cls=TextLoader)
docs = loader.load()

# --- 2. Extract "Title" metadata ---
for d in docs:
    lines = d.page_content.splitlines()

    # Extract title
    title_line = next((l for l in lines if l.startswith("## Title:")), None)
    
    # Cleaning the title: removes '## Title: ' to leave just the name of the law
    clean_title = title_line.replace("## Title:", "").strip() if title_line else "Unknown"

    # Store it in metadata so the AI can cite it later
    d.metadata["doc_title"] = clean_title
    print(f"🏷️  Extracted Title: {clean_title}")

# Add article normalization
def normalize_article(header: str) -> str:
    """
    Normalize article headers like:
    - Art. 1
    - Artikel 1.
    - ART. 3bis
    into: Artikel <number>
    """
    header = header.strip()

    # Extract article number (e.g. 1, 2bis, 12-ter)
    match = re.search(r"\d+[\w\-]*", header)
    if not match:
        return header  # fallback (should rarely happen)

    article_number = match.group()
    return f"Artikel {article_number}"

# --- 3. ARTICLE-AWARE SPLITTING WITH OVERLAP & CITATIONS ---

article_chunks = []

ARTICLE_REGEX = r"((?:Artikel|Art\.)\s+\d+[\w\-]*\.?)"

for d in docs:
    text = d.page_content

    # Split on article headers (keep headers)
    parts = re.split(ARTICLE_REGEX, text, flags=re.IGNORECASE)

    articles = []

    # # parts looks like: [intro, Artikel 1., body, Artikel 2., body, ...]
    for i in range(1, len(parts), 2):
        header = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""

        article_text = f"{header}\n{body}".strip()

        if len(article_text) < 200:
            # skip extremely small fragments (often noise)
            continue

        article_number = normalize_article(header)

        articles.append({
            "number": article_number,
            "text": article_text
        })

    # Create chunks WITH OVERLAP (previous article)
    for idx, article in enumerate(articles):
        combined_text = article["text"]

        if idx > 0:
            previous_article = articles[idx - 1]["text"]
            combined_text = f"{previous_article}\n\n{combined_text}"

        metadata = d.metadata.copy()
        metadata["article"] = article["number"]

        article_chunks.append(
            Document(
                page_content=combined_text,
                metadata=metadata
            )
        )

print(f"✂️  Split into {len(article_chunks)} article-aware chunks with overlap.")


# --- 4. Create & Save Vector Store ---
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")

print("🧬 Generating embeddings (this may take a moment)...")

# Initialize with the first chunk
vector_db = FAISS.from_documents([article_chunks[0]], embeddings)

# Batching to avoid '429 Resource Exhausted'
batch_size = 5
for i in range(1, len(article_chunks), batch_size):
    batch = article_chunks[i : i + batch_size]
    vector_db.add_documents(batch)
    print(f"⏳ Processed {i + len(batch)} / {len(article_chunks)} chunks...")
    time.sleep(2)

# --- 5. Save locally ---
# This creates the folder inside your 'vectorstore' directory
vector_db.save_local(VECTOR_DB_PATH)
print(f"✅ Knowledge base saved to: {VECTOR_DB_PATH}")

