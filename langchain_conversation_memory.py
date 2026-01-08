"""
LangChain Extension: Conversational RAG with Memory
Demonstrates conversation memory for follow-up questions.

Example:
Q1: "Tell me about the plot of The Matrix."
Q2: "Who is the main character?"
The system uses memory to correctly resolve references like "the main character."
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

# Try OpenAI first, fallback to Ollama
try:
    from langchain_openai import ChatOpenAI
    if os.getenv('OPENAI_API_KEY'):
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        print("Using OpenAI GPT-3.5-turbo")
    else:
        raise ValueError("OPENAI_API_KEY not set")
except:
    try:
        from langchain_community.llms import Ollama
        llm = Ollama(model="mistral", temperature=0.7)
        print("Using Ollama with Mistral model")
    except Exception as e:
        print(f"Error: {e}")
        print("Please install Ollama or set OPENAI_API_KEY")
        exit(1)


def load_documents(file_paths):
    """Load text files and convert to LangChain Document format."""
    documents = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        length_function=len,
    )
    
    for file_path in file_paths:
        print(f"Loading {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            documents.append(Document(
                page_content=chunk,
                metadata={"source": file_path, "filename": os.path.basename(file_path)}
            ))
        print(f"  Split into {len(chunks)} chunks")
    
    return documents


def create_conversational_rag(file_paths):
    """Create a conversational RAG system with memory."""
    # Load documents
    documents = load_documents(file_paths)
    print(f"\nTotal chunks: {len(documents)}")
    
    # Initialize embeddings
    print("\nLoading embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Create vector store
    print("Creating FAISS vector store...")
    vector_store = FAISS.from_documents(documents, embeddings)
    
    # Create retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # Initialize conversation memory
    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )
    
    # Create conversational retrieval chain
    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        verbose=False
    )
    
    return qa_chain, memory


def demo_conversation():
    """Demo showing conversation memory with follow-up questions."""
    print("="*80)
    print("LANGCHAIN EXTENSION: CONVERSATIONAL RAG WITH MEMORY")
    print("="*80)
    
    # Load documents
    file_paths = ['handbook.txt', 'faq.txt', 'blog.txt']
    qa_chain, memory = create_conversational_rag(file_paths)
    
    print("\n" + "="*80)
    print("DEMO: Conversation Memory with Follow-up Questions")
    print("="*80 + "\n")
    
    # Question 1: About PTO policy
    q1 = "How many days of PTO do employees get per year?"
    print(f"Q1: {q1}")
    print("-"*80)
    result1 = qa_chain({"question": q1})
    print(f"A1: {result1['answer']}\n")
    print(f"Sources: {', '.join([doc.metadata.get('filename') for doc in result1.get('source_documents', [])])}\n")
    
    # Question 2: Follow-up question using context from Q1
    # This demonstrates memory - the system knows we're still talking about PTO
    q2 = "How do I request it?"
    print(f"Q2: {q2}")
    print("(Note: 'it' refers to PTO from the previous question)")
    print("-"*80)
    result2 = qa_chain({"question": q2})
    print(f"A2: {result2['answer']}\n")
    print(f"Sources: {', '.join([doc.metadata.get('filename') for doc in result2.get('source_documents', [])])}\n")
    
    # Question 3: About working hours
    q3 = "What are the standard working hours?"
    print(f"Q3: {q3}")
    print("-"*80)
    result3 = qa_chain({"question": q3})
    print(f"A3: {result3['answer']}\n")
    print(f"Sources: {', '.join([doc.metadata.get('filename') for doc in result3.get('source_documents', [])])}\n")
    
    # Question 4: Follow-up about remote work
    q4 = "Can I work remotely?"
    print(f"Q4: {q4}")
    print("(Note: This is a follow-up to working hours)")
    print("-"*80)
    result4 = qa_chain({"question": q4})
    print(f"A4: {result4['answer']}\n")
    print(f"Sources: {', '.join([doc.metadata.get('filename') for doc in result4.get('source_documents', [])])}\n")
    
    # Show memory state
    print("="*80)
    print("CONVERSATION MEMORY STATE")
    print("="*80)
    print(f"Memory has {len(memory.buffer)} messages stored")
    print("\nMemory allows the system to understand follow-up questions by")
    print("maintaining context from previous turns in the conversation.")


if __name__ == "__main__":
    demo_conversation()
