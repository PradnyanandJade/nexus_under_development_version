from database import conn

def create_tables():
    with conn.cursor() as cur:
        cur.execute(""" 
        CREATE TABLE IF NOT EXISTS chats(
            thread_id UUID PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,    
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP    
        )
        """)

def insert_chat(thread_id,title):
    with conn.cursor() as cur:
        cur.execute(
            """ 
            INSERT INTO chats(thread_id,title)
            VALUES(%s,%s)
            """,
            (thread_id,title)
        )

def delete_chat(thread_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            DELETE FROM chats
            WHERE thread_id=%s
            """,
            (thread_id,)
        )


def get_chat(thread_id):
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT *
            FROM chats
            WHERE thread_id=%s
            """,
            (thread_id,)
        )
        return cur.fetchone()
    
def get_all_chats():
    with conn.cursor() as cur:
        cur.execute("""
            SELECT thread_id,title
            FROM chats
            ORDER BY updated_at DESC
        """)
        rows = cur.fetchall()
    return rows



def rename_chat(thread_id, title):
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE chats
            SET title=%s,
                updated_at=CURRENT_TIMESTAMP
            WHERE thread_id=%s
            """,
            (title,thread_id)
        )