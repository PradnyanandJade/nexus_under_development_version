from database import conn
import uuid
import os
import hashlib
from pathlib import Path
from rag import embed_document

def create_tables():
    with conn.cursor() as cur:
        cur.execute(""" 
            CREATE TABLE IF NOT EXISTS conversations(
                conversation_id UUID PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,    
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP    
        )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS messages(
                message_id UUID PRIMARY KEY,
                conversation_id UUID NOT NULL,
                role VARCHAR(20) NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
                    ON DELETE CASCADE
        )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                document_id UUID PRIMARY KEY,
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                file_hash VARCHAR(64) UNIQUE NOT NULL,
                vector_collection VARCHAR(100),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conversation_documents (
                conversation_id UUID NOT NULL,
                document_id UUID NOT NULL,

                PRIMARY KEY (conversation_id, document_id),

                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
                    ON DELETE CASCADE,

                FOREIGN KEY (document_id)
                    REFERENCES documents(document_id) 
                    ON DELETE CASCADE
            )
        """)


create_tables()

def insert_conversation(thread_id,title):
    with conn.cursor() as cur:
        cur.execute(
            """ 
            INSERT INTO conversations(conversation_id,title)
            VALUES(%s,%s)
            """,
            (thread_id,title)
        )

def delete_conversation(thread_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM conversations
            WHERE conversation_id=%s
            """,
            (thread_id,)
        )


def get_conversation(thread_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT *
            FROM conversations
            WHERE conversation_id=%s
            """,
            (thread_id,)
        )
        return cur.fetchone()
    
def get_all_conversations():
    with conn.cursor() as cur:
        cur.execute("""
            SELECT conversation_id,title
            FROM conversations
            ORDER BY updated_at DESC
        """)
        rows = cur.fetchall()
    return rows



def rename_conversation(thread_id, title):
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE conversations
            SET title=%s,
                updated_at=CURRENT_TIMESTAMP
            WHERE conversation_id=%s
            """,
            (title,thread_id)
        )

def insert_message(thread_id,role,content):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO messages(message_id,conversation_id,role,content)
            VALUES(%s,%s,%s,%s)
            """,
            (uuid.uuid4(),thread_id,role,content)
        )

def get_messages_by_conversation_id(thread_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT role,content FROM messages 
            WHERE conversation_id = %s
            ORDER BY created_at ASC
            """,
            (thread_id,)
        )
        rows = cur.fetchall()
    return rows


def insert_document(document_id,filename, filepath,file_hash, vector_collection):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents(
                document_id,
                filename,
                filepath,
                file_hash,
                vector_collection
            )
            VALUES(%s, %s, %s, %s, %s)
            """,
            (document_id,filename,filepath,file_hash,vector_collection)
        )
    return document_id

DOCUMENTS_DIR = 'documents'
os.makedirs(DOCUMENTS_DIR,exist_ok=True)
def save_file(uploaded_file):
    filepath = Path(DOCUMENTS_DIR)/uploaded_file.name
    with open(filepath,"wb") as f:
        f.write(uploaded_file.getbuffer())
    return str(filepath)

def compute_hash(filepath):
    with open(filepath,'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()

def get_document_by_hash(file_hash):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT *
            FROM documents
            WHERE file_hash = %s
            """,
            (file_hash,)
        )
        return cur.fetchone()
    
def link_document_to_conversation(conversation_id, document_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO conversation_documents(
                conversation_id,
                document_id
            )
            VALUES (%s, %s)
            """,
            (conversation_id, document_id)
        )

def unlink_document_from_conversation(conversation_id, document_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM conversation_documents
            WHERE conversation_id = %s
            AND document_id = %s
            """,
            (conversation_id, document_id)
        )

def add_document(uploaded_file,conversation_id):
    filepath = save_file(uploaded_file=uploaded_file)
    file_hash = compute_hash(filepath=filepath)
    document = get_document_by_hash(file_hash=file_hash)
    if document:
        document_id = document[0]
    else:
        document_id = str(uuid.uuid4())
        embed_document(
            filepath=filepath,
            document_id=document_id
        )
        insert_document(
            document_id=document_id,
            filename=uploaded_file.name,
            filepath=filepath,
            file_hash=file_hash,
            vector_collection="documents"
        )
    link_document_to_conversation(
        conversation_id=conversation_id,
        document_id=document_id
    )
    return document_id

def get_documents_by_conversation_id(conversation_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT 
                d.document_id,
                d.filename
            FROM documents d
            JOIN conversation_documents cd
                ON d.document_id = cd.document_id
            WHERE cd.conversation_id = %s
            """,
            (conversation_id,)
        )

        return cur.fetchall()