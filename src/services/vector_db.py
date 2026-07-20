import sqlite3
import json
import uuid
import math
import logging
from typing import List, Dict, Any
from src.config.settings import settings
from src.services.memory import get_db_connection

logger = logging.getLogger("VectorDBService")

def init_vector_db():
    """Initialize the vector memories table in SQLite."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS vector_memories (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL,
                source_file TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        conn.close()
        logger.info("SQLite vector memories table initialized.")
    except Exception as e:
        logger.error(f"Error initializing SQLite vector DB: {e}")

def save_vector_memory(user_id: str, content: str, embedding: List[float], source_file: str = None) -> str:
    """Save a memory and its embedding vector to the database."""
    try:
        mem_id = f"vec_{uuid.uuid4().hex[:10]}"
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO vector_memories (id, user_id, content, embedding, source_file) VALUES (?, ?, ?, ?, ?)",
            (mem_id, user_id, content, json.dumps(embedding), source_file)
        )
        conn.commit()
        conn.close()
        logger.info(f"Saved vector memory {mem_id} for user '{user_id}' from '{source_file}'")
        return mem_id
    except Exception as e:
        logger.error(f"Error saving vector memory: {e}")
        return ""

def get_vector_memories(user_id: str) -> List[Dict[str, Any]]:
    """Retrieve all vector memories for a user."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, content, source_file, created_at FROM vector_memories WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,)
        )
        rows = cursor.fetchall()
        conn.close()
        return [
            {
                "id": r[0],
                "content": r[1],
                "source_file": r[2],
                "created_at": r[3]
            }
            for r in rows
        ]
    except Exception as e:
        logger.error(f"Error retrieving vector memories: {e}")
        return []

def delete_vector_memory(user_id: str, memory_id: str) -> bool:
    """Delete a vector memory from database."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM vector_memories WHERE id = ? AND user_id = ?",
            (memory_id, user_id)
        )
        conn.commit()
        success = cursor.rowcount > 0
        conn.close()
        return success
    except Exception as e:
        logger.error(f"Error deleting vector memory {memory_id}: {e}")
        return False

def clear_all_vector_memories(user_id: str) -> bool:
    """Delete all vector memories for a user."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM vector_memories WHERE user_id = ?", (user_id,))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        logger.error(f"Error clearing vector memories for {user_id}: {e}")
        return False

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Calculate the cosine similarity between two vectors."""
    dot_product = sum(x * y for x, y in zip(v1, v2))
    norm_v1 = math.sqrt(sum(x * x for x in v1))
    norm_v2 = math.sqrt(sum(x * x for x in v2))
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return dot_product / (norm_v1 * norm_v2)

def search_vector_memories(user_id: str, query_embedding: List[float], limit: int = 5) -> List[Dict[str, Any]]:
    """Search for most similar memories to a query embedding vector."""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT id, content, embedding, source_file, created_at FROM vector_memories WHERE user_id = ?", (user_id,))
        rows = cursor.fetchall()
        conn.close()
        
        matches = []
        for r_id, content, emb_str, source_file, created_at in rows:
            try:
                emb = json.loads(emb_str)
                score = cosine_similarity(query_embedding, emb)
                matches.append({
                    "id": r_id,
                    "content": content,
                    "source_file": source_file,
                    "created_at": created_at,
                    "score": score
                })
            except Exception as ex:
                logger.error(f"Failed parsing embedding for memory {r_id}: {ex}")
                
        # Sort by similarity score descending
        matches.sort(key=lambda x: x["score"], reverse=True)
        return matches[:limit]
    except Exception as e:
        logger.error(f"Error searching vector memories: {e}")
        return []
