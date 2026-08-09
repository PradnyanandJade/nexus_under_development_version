from langgraph.graph import StateGraph,START,END,add_messages
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()


llm = ChatOpenAI(
    model='gpt-4.1-mini',
    temperature=0,
    max_completion_tokens=400
)
embedding = HuggingFaceEmbeddings(model='BAAI/bge-small-en-v1.5')

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 50
)

def initialize():
    vectorstore = Chroma(
        embedding_function=embedding,
        collection_name='documents',
        persist_directory='./chroma_db'
    )
    # if vectorstore._collection.count()>0:
    #     return vectorstore
    # loader = DirectoryLoader(
    #     path='documents',
    #     glob='*.pdf',
    #     loader_cls=PyPDFLoader
    # )
    # documents = loader.load()
    # chunks = splitter.split_documents(documents=documents)
    # if chunks:
    #     vectorstore.add_documents(chunks)
    # no need of this as we add documents only through embedding
    return vectorstore


vectorstore = initialize()


def embed_document(filepath,document_id):
    loader = PyPDFLoader(file_path=filepath)
    documents = loader.load()
    for document in documents:
        document.metadata['document_id']=str(document_id)
    chunks = splitter.split_documents(documents=documents)
    vectorstore.add_documents(chunks)



def process_context(documents):
    return '\n\n'.join(document.page_content for document in documents)

def retrieve_context(query,document_ids):
    document_ids = [str(document_id) for document_id in document_ids]
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5,
            "filter": {
                "document_id": {
                    "$in": document_ids
                }
            }
        }
    )
    results = retriever.invoke(query)
    return process_context(results)



query_template = """
You are a helpful AI assistant.

Answer the user's question using ONLY the information provided in the context.

Rules:
- Do not use your own knowledge.
- Do not make up or infer information that is not supported by the context.
- If the context does not contain enough information to answer the question, respond exactly:
   "The given context is not sufficient to answer the query."
- Keep the answer clear and concise.

Context:
{context}

Question:
{question}
"""

query_prompt = PromptTemplate.from_template(
    template=query_template,
)

def query_documents(query,document_ids):
    context = retrieve_context(query=query,document_ids=document_ids)
    prompt = query_prompt.invoke({'context':context,'question':query})
    result = llm.invoke(prompt)
    return result.content