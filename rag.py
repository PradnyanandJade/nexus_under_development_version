from langgraph.graph import StateGraph,START,END,add_messages
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader,DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
import os
import re
from langchain_community.retrievers import BM25Retriever
import pickle
from typing import Optional
from pydantic import BaseModel,Field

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
    return vectorstore

vectorstore = initialize()

BM25_DIR = "./bm25_indexes"
os.makedirs(BM25_DIR,exist_ok=True)

bm25_cache = {}

def load_bm25_index(document_id):
    document_id = str(document_id)
    if document_id in bm25_cache:
        return bm25_cache[document_id]
    path = os.path.join(
        BM25_DIR,
        f"{document_id}.pkl"
    )
    if not os.path.exists(path=path):
        return None
    with open(path,'rb') as f:
        retriever = pickle.load(f)
    bm25_cache[document_id] = retriever
    return retriever

def create_bm25_index(chunks,document_id):
    document_id = str(document_id)
    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = 2
    path=os.path.join(
        BM25_DIR,
        f"{document_id}.pkl"
    )
    with open(path,'wb') as f:
        pickle.dump(retriever,f)
    bm25_cache[document_id] = retriever


def clean_documents(documents):
    for document in documents:
        text = document.page_content
        text = re.sub(r'\s+', ' ', text)
        # text = text.lower() # avoided because,if lowered then, in citations it will appear in lower case 
        document.page_content = text.strip()
    return documents

def embed_document(filepath,document_id):
    loader = PyPDFLoader(file_path=filepath)
    documents = loader.load()
    filename = os.path.basename(filepath)
    for document in documents:
        document.metadata['document_id']=str(document_id)
        document.metadata['filename']=filename

    documents = clean_documents(documents=documents)
    chunks = splitter.split_documents(documents=documents)
    vectorstore.add_documents(chunks)
    create_bm25_index(
        chunks=chunks,
        document_id=document_id
    )


def process_context(documents):
    context_parts = []
    citations = []
    for i,document in enumerate(documents,start=1):
        filename = document.metadata.get('filename','Unknown')
        page = document.metadata.get('page')
        page_number = page + 1 if page is not None else None
        context_parts.append(
            f"[Source {i}]\n"
            f"{document.page_content}"
        )
        citations.append({
            "source": i,
            "filename": filename,
            "page": page_number,
            "content":document.page_content
        })
    return "\n\n".join(context_parts), citations


def reciprocal_rank_fusion(vector_results,bm25_results,vector_weight=0.7,bm25_weight=0.3,k=60,top_k=4):
    scores = {}
    documents = {}
    for rank,document in enumerate(vector_results):
        key = (
            document.metadata.get('document_id'),
            document.metadata.get('page'),
            document.page_content
        )
        scores[key] = (
            scores.get(key,0)
            + vector_weight/(k+rank+1)
        )
        documents[key] = document
    for rank,document in enumerate(bm25_results):
        key = (
            document.metadata.get('document_id'),
            document.metadata.get('page'),
            document.page_content
        )
        scores[key] = (
            scores.get(key,0)
            + bm25_weight/(k+rank+1)
        )
        documents[key] = document
    ranked = sorted(
        scores.items(),
        key=lambda x : x[1],
        reverse=True
    )
    return [
        documents[key]
        for key,_ in ranked[:top_k]
    ]

def retrieve_context(query, document_ids):
    document_ids = [str(document_id) for document_id in document_ids]
    # Vector retriever
    vector_retriever = vectorstore.as_retriever(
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
    vector_results = vector_retriever.invoke(query)
    bm25_results = []
    for document_id in document_ids:
        bm25_retriever = load_bm25_index(
            document_id=document_id
        )
        if bm25_retriever:
            results = bm25_retriever.invoke(query)
            bm25_results.extend(results)

    # RRF
    hybrid_results = reciprocal_rank_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        vector_weight=0.7,
        bm25_weight=0.3,
        k=60,
        top_k=4
    )
    return process_context(hybrid_results)

class ContextRelevance(BaseModel):
    relevant: bool = Field(
        description=(
            "True if the retrieved context contains enough relevant "
            "information to answer the query. False if the context "
            "is irrelevant or insufficient."
        )
    )

    reason: Optional[str] = Field(
        default=None,
        description="Short explanation when the context is not relevant."
    )

#--------------------context-relevance-guardrail-------------------------------
context_relevance_prompt = """
You are a RAG context relevance checker.

Your task is to determine whether the retrieved context is relevant
and sufficient for answering the user's query.

Rules:

- Return relevant=True if the context contains information that
    directly helps answer the query.
- Return relevant=False if the context is unrelated to the query.
- Return relevant=False if the context does not contain enough
    information to answer the query.
- Do not use your own knowledge.
- Do not judge whether the answer is correct.
- Only evaluate the relationship between the query and the context.

Query:
{query}

Retrieved Context:
{context}
"""

context_relevance_prompt_template = PromptTemplate.from_template(
    context_relevance_prompt
)

def context_relevance_guardrail(query,context):
    prompt = context_relevance_prompt_template.invoke({
        "query": query,
        "context": context
    })
    result = llm.with_structured_output(
        ContextRelevance
    ).invoke(prompt)
    return result

query_template = """
You are a document question-answering system.

Answer the user's question using ONLY the information
explicitly contained in the retrieved context.

Rules:

- Do NOT use your pretrained knowledge.
- Do NOT use general world knowledge.
- Do NOT add facts that are not present in the context.
- Do NOT infer information that is not supported by the context.
- Cite factual claims using [Source N].
- Only use source numbers provided in the context.

Context:
{context}

Question:
{question}
"""

query_prompt = PromptTemplate.from_template(
    template=query_template,
)

def query_documents(query,document_ids):
    context,citation = retrieve_context(query=query,document_ids=document_ids)
    if not context.strip():
        return {
            "status": "insufficient_context",
            "answer": "The given context is not sufficient to answer the query.",
            "reason": "context is empty",
            "citations": []
        }
    relevance = context_relevance_guardrail(
        query=query,
        context=context
    )
    if not relevance.relevant:
        return {
            "status": "insufficient_context",
            "answer": "The given context is not sufficient to answer the query.",
            "reason": relevance.reason,
            "citations": []
        }
    prompt = query_prompt.invoke({'context':context,'question':query})
    result = llm.invoke(prompt)
    return {
        "status": "success",
        "answer": result.content,
        "reason": None,
        "citations": citation
    }