import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()

def load_and_split_pdf(pdf_path):
    """Load PDF and split into chunks"""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"[INFO] Loaded {len(documents)} pages, split into {len(chunks)} chunks.")
    return chunks

def create_vector_store(chunks):
    """Create FAISS vector store from document chunks"""
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local("faiss_index")
    print("[INFO] Vector store created and saved.")
    return vector_store

def load_vector_store():
    """Load existing FAISS vector store"""
    embeddings = OpenAIEmbeddings()
    vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    print("[INFO] Vector store loaded.")
    return vector_store

def build_qa_chain(vector_store):
    """Build the RAG-based QA chain"""
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
    
    prompt_template = """
    You are a helpful assistant. Use the context below to answer the question accurately.
    If the answer is not in the context, say "I don't have enough information in the document to answer that."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k": 3}),
        chain_type_kwargs={"prompt": prompt}
    )
    return qa_chain

def main():
    print("=" * 50)
    print("   AI Document Q&A Bot (RAG-based)")
    print("=" * 50)

    # Step 1: Load PDF
    pdf_path = input("\nEnter the path to your PDF file: ").strip()
    if not os.path.exists(pdf_path):
        print("[ERROR] File not found. Please check the path.")
        return

    # Step 2: Check if vector store already exists
    if os.path.exists("faiss_index"):
        reuse = input("Existing index found. Reuse it? (y/n): ").strip().lower()
        if reuse == "y":
            vector_store = load_vector_store()
        else:
            chunks = load_and_split_pdf(pdf_path)
            vector_store = create_vector_store(chunks)
    else:
        chunks = load_and_split_pdf(pdf_path)
        vector_store = create_vector_store(chunks)

    # Step 3: Build QA chain
    qa_chain = build_qa_chain(vector_store)
    print("\n[INFO] Bot is ready! Type 'exit' to quit.\n")

    # Step 4: Q&A loop
    while True:
        question = input("Your Question: ").strip()
        if question.lower() == "exit":
            print("Goodbye!")
            break
        if not question:
            continue
        answer = qa_chain.invoke({"query": question})
        print(f"\nAnswer: {answer['result']}\n")
        print("-" * 40)

if __name__ == "__main__":
    main()
