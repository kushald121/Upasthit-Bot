#!/usr/bin/env python3
"""
FAST QUERY SCRIPT
Load pre-embedded vectors from ChromaDB and answer questions instantly
"""
import os
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import chromadb
from chromadb.utils import embedding_functions

# ==========================
# ENV SETUP
# ==========================

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# ==========================
# CONFIG
# ==========================

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "curriculum_docs"

PROMPT_TEMPLATE = """
You are an AI assistant for an engineering college curriculum chatbot.

The context comes from an official curriculum document containing:
- Semester-wise course tables
- Course codes and course names
- Marks and credit distribution

Instructions:
- Use ONLY the given context.
- If the question asks for a list (subjects, courses, electives), extract and list all relevant items found in the context.
- Information may be present in tables — interpret tables carefully.
- Do NOT require exact sentence matches.
- If no relevant information at all is found, reply exactly:
  "The requested information is not available in the curriculum document."
- Keep answers moderately detailed and structured.

Conversation History:
{history}

Context:
{context}

Question:
{question}

Answer:
"""

# ==========================
# LLM (OPENROUTER)
# ==========================

LANGUAGE_MODEL = ChatOpenAI(
    model="mistralai/mistral-7b-instruct:free",
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0,
    streaming=False
)

PROMPT = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

# ==========================
# CHROMA DB SETUP (INSTANT LOAD)
# ==========================

print("🔌 Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_collection(name=COLLECTION_NAME)
print("✅ ChromaDB connected instantly!")

# ==========================
# FAST QUERY FUNCTION
# ==========================

# Conversation history for context awareness
conversation_history = []

MAX_HISTORY = 10  # Remember last 10 interactions

def normalize_question(user_query: str) -> str:
    """Normalize questions to improve retrieval"""
    # Handle semester questions
    if "semester" in user_query.lower() and any(word in user_query.lower() for word in ["subject", "course", "list"]):
        return f"Semester course list and subject names: {user_query}"
    
    # Handle general list requests
    if any(word in user_query.lower() for word in ["list", "subject", "course", "elective"]):
        return f"List all subjects offered in {user_query}. Include course codes and course names."
    
    # Return original for other queries
    return user_query


def generate_answer(user_query: str) -> str:
    """Generate answer for user query - INSTANT RESPONSE with conversation history and MMR"""
    print(f"🔍 Searching for: {user_query}")
    
    # Normalize the question for better retrieval
    normalized_query = normalize_question(user_query)
    print(f"🔄 Normalized to: {normalized_query}")
    
    # Add current query to history
    conversation_history.append(f"User: {user_query}")
    
    # Limit history to last MAX_HISTORY entries
    if len(conversation_history) > MAX_HISTORY:
        conversation_history.pop(0)
    
    # Format history for prompt
    history_text = "\n".join(conversation_history) if conversation_history else "No previous conversation."
    
    # Use enhanced similarity search with larger initial fetch for better diversity
    results = collection.query(
        query_texts=[normalized_query],
        n_results=10,  # Fetch more results initially
        include=["documents", "metadatas", "distances"]
    )
    
    if not results['documents'][0]:
        response_text = "The requested information is not available in the curriculum document."
        conversation_history.append(f"Assistant: {response_text}")
        return response_text
    
    # Select top 6 most diverse results from the 10 fetched
    # For now, we'll use the first 6 which are already ranked by relevance
    # In a more advanced implementation, we could implement MMR-style selection
    top_docs = results['documents'][0][:6]
    
    # Prepare context
    context_text = "\n\n".join(top_docs)
    
    # Generate response
    print("🤖 Generating detailed response...")
    chain = PROMPT | LANGUAGE_MODEL
    response = chain.invoke({
        "question": user_query,
        "context": context_text,
        "history": history_text
    })
    
    response_text = response.content
    conversation_history.append(f"Assistant: {response_text}")
    
    return response_text

# ==========================
# INTERACTIVE MODE
# ==========================

def interactive_mode():
    """Interactive Q&A mode"""
    print("\n💬 RAG System Ready! (Instant Responses)")
    print("=" * 50)
    print("Ask questions about the curriculum document.")
    print("Type 'quit' to exit.\n")
    
    while True:
        try:
            query = input("Question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("👋 Goodbye!")
                break
                
            if query:
                answer = generate_answer(query)
                print(f"Answer: {answer}\n")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}\n")

# ==========================
# FLASK API FOR WEB INTEGRATION
# ==========================

def create_flask_app():
    """Create Flask app for web integration"""
    from flask import Flask, request, jsonify
    from flask_cors import CORS
    
    app = Flask(__name__)
    CORS(app)  # Enable CORS for all routes
    
    @app.route('/')
    def home():
        return jsonify({
            "message": "RAG System API - Instant Responses",
            "endpoints": {
                "query": "POST /query - Send JSON with 'question' field"
            }
        })
    
    @app.route('/query', methods=['POST'])
    def query():
        try:
            data = request.get_json()
            question = data.get('question', '')
            
            if not question:
                return jsonify({"error": "No question provided"}), 400
            
            answer = generate_answer(question)
            
            return jsonify({
                "question": question,
                "answer": answer
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    
    return app

# ==========================
# MAIN EXECUTION
# ==========================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "web":
        # Start web server
        app = create_flask_app()
        print("🌐 Starting Flask API server...")
        print("🔗 Access the API at: http://localhost:5000")
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        # Interactive mode
        interactive_mode()