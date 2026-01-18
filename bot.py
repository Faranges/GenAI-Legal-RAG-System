import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. Load API Key
load_dotenv()

# --- Configuration ---
VECTOR_DB_PATH = "vectorstore/db_faiss"
# Use the exact same embedding model as ingest.py
embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
# Temperature 0 makes the AI literal and factual (perfect for law)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# 2. Load the Local Vector Store
if not os.path.exists(VECTOR_DB_PATH):
    raise FileNotFoundError(f"❌ Could not find {VECTOR_DB_PATH}. Did you run ingest.py?")

# allow_dangerous_deserialization is required for loading local FAISS files
vector_db = FAISS.load_local(
    VECTOR_DB_PATH, 
    embeddings, 
    allow_dangerous_deserialization=True
)

# 3. Define the Retriever
# k=3 means it will grab the 3 most relevant legal articles
retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# 4. Logic to Extract and Format Citations
def format_docs_with_metadata(docs):
    """Combines text chunks with their Law Title and Article Number."""
    formatted_context = ""
    for doc in docs:
        title = doc.metadata.get("doc_title", "Unknown Law")
        article = doc.metadata.get("article", "Unknown Article")
        content = doc.page_content
        formatted_context += f"\n[SOURCE: {title} | {article}]\n{content}\n"
    return formatted_context

# 5. The Strict Legal Prompt
# We tell the AI it's a Belgian legal assistant
prompt_template = """You are a professional legal assistant specialized in Belgian Labour Law.
You are provided with snippets of Belgian law in Dutch. 
Your task is to answer the user's question in English using ONLY the provided context.

STRICT RULES:
1. If the answer is not in the context, say: "I'm sorry, the provided documents do not contain information to answer this."
2. Do not use your own internal knowledge.
3. Always cite the Law Title and Article Number for your answer.
4. Translate legal concepts accurately from Dutch to English.

CONTEXT:
{context}

QUESTION: {question}

LEGAL ADVICE (in English):"""

prompt = ChatPromptTemplate.from_template(prompt_template)

# 6. Build the RAG Chain (The Assembly Line)
rag_chain = (
    {
        "context": retriever | format_docs_with_metadata,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 7. Execution Loop
if __name__ == "__main__":
    print("\n⚖️ Belgian Labour Law Chatbot is ready! (Type 'exit' to stop)")
    
    while True:
        user_query = input("\nYour Question: ")
        if user_query.lower() in ["exit", "quit", "stop"]:
            break
            
        print("🔍 Searching legal articles...")
        try:
            response = rag_chain.invoke(user_query)
            print(f"\n📝 ANSWER:\n{response}")
        except Exception as e:
            print(f"❌ An error occurred: {e}")