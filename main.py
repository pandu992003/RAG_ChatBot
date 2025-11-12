import os
from dotenv import load_dotenv
import gradio as gr
from pinecone import Pinecone
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ============================
# 🔹 Load environment variables
# ============================
load_dotenv()
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ============================
# 🔹 Initialize Pinecone client
# ============================
pc = Pinecone(api_key=PINECONE_API_KEY)
index_name = "my-rag-index"

# Check and create index if not exists
if index_name not in [i.name for i in pc.list_indexes()]:
    print(f"Creating Pinecone index '{index_name}' with 384 dimensions...")
    pc.create_index(
        name=index_name,
        dimension=384,   # matches HuggingFace MiniLM
        metric="cosine"
    )
else:
    print(f"Using existing Pinecone index '{index_name}'")

# ============================
# 🔹 Initialize Embeddings (384D)
# ============================
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# ============================
# 🔹 Initialize LLM (OpenRouter / OpenAI-compatible)
# ============================
llm = ChatOpenAI(
    temperature=0.7,
    model="openai/gpt-3.5-turbo",  # OpenRouter format
    openai_api_key=OPENAI_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
    max_tokens=512,
)

# ============================
# 🔹 Globals
# ============================
vectorstore = None

# ============================
# 🔹 Document Loading
# ============================
def load_document(file_path):
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path)
    else:
        raise ValueError("Unsupported file type (Only .pdf or .txt allowed)")
    return loader.load()

# ============================
# 🔹 Text Splitting
# ============================
def split_text(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return text_splitter.split_documents(documents)

# ============================
# 🔹 Create / Update Vector Store
# ============================
def create_vector_store(docs):
    global vectorstore
    vectorstore = PineconeVectorStore.from_documents(
        docs,
        embeddings,
        index_name=index_name
    )
    return vectorstore

# ============================
# 🔹 Process Uploaded File
# ============================
def process_file(file):
    try:
        documents = load_document(file.name)
        docs = split_text(documents)
        create_vector_store(docs)
        return "✅ Document processed and stored successfully in Pinecone!"
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ============================
# 🔹 Format Retrieved Documents
# ============================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ============================
# 🔹 Build RAG Chain
# ============================
def build_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=(
            "You are a helpful assistant. "
            "Use the context below to answer the question. "
            "If the answer isn't in the context, say you don't know.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\nAnswer:"
        ),
    )
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

# ============================
# 🔹 Chat Function
# ============================
def chat_rag(query):
    try:
        if vectorstore is None:
            raw_resp = llm.invoke(f"Answer concisely: {query}")
            response = raw_resp[0]['message']['content'] if isinstance(raw_resp, list) else str(raw_resp)
            return f"💡 General Answer:\n\n{response}"
        else:
            rag_chain = build_rag_chain(vectorstore)
            response = rag_chain.invoke(query)
            return f"📚 From Document:\n\n{response}"
    except Exception as e:
        return f"❌ Error: {str(e)}"

# ============================
# 🔹 Gradio Interface
# ============================
with gr.Blocks() as demo:
    gr.Markdown("# 📚 Hybrid RAG Chatbot")
    gr.Markdown("**Upload a document for domain-specific answers OR ask general questions!**")

    with gr.Row():
        with gr.Column():
            file_input = gr.File(label="📄 Upload PDF/TXT (Optional)")
            upload_btn = gr.Button("Upload", variant="primary")
            status_output = gr.Textbox(label="Status", interactive=False)
        with gr.Column():
            query_input = gr.Textbox(label="❓ Ask a Question", placeholder="Ask anything...")
            submit_btn = gr.Button("Submit", variant="primary")
            response_output = gr.Textbox(label="💬 Answer", interactive=False, lines=10)

    upload_btn.click(process_file, inputs=[file_input], outputs=[status_output])
    submit_btn.click(chat_rag, inputs=[query_input], outputs=[response_output])
    query_input.submit(chat_rag, inputs=[query_input], outputs=[response_output])

# ============================
# 🔹 Launch the Gradio App
# ============================
if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7863)
