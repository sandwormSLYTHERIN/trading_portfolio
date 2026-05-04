"""
Optional embedding-based pre-classifier using pgvector.
Provides fast-path routing for common queries without invoking the LLM.
"""
import logging
from typing import Optional

from sqlalchemy import Column, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

try:
    from pgvector.sqlalchemy import Vector
    PGVECTOR_AVAILABLE = True
except ImportError:
    PGVECTOR_AVAILABLE = False

logger = logging.getLogger(__name__)
Base = declarative_base()


class IntentEmbedding(Base):
    __tablename__ = 'intent_embeddings'
    id = Column(Integer, primary_key=True)
    agent = Column(String)
    embedding = Column(Vector(768)) # Gemini embeddings are 768d


class PreClassifier:
    """Uses pgvector and Gemini text embeddings to route queries."""
    
    def __init__(self, db_url: str):
        self._engine = create_engine(db_url)
        # Ensure pgvector extension exists
        with self._engine.connect() as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            
        Base.metadata.create_all(self._engine)
        self._SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self._engine)

    def _get_embedding(self, text: str) -> list[float]:
        from src.config import get_settings
        import google.generativeai as genai
        
        settings = get_settings()
        genai.configure(api_key=settings.gemini_api_key)
        
        result = genai.embed_content(
            model="models/text-embedding-004",
            content=text,
            task_type="classification",
        )
        return result['embedding']

    def predict(self, query: str, threshold: float = 0.85) -> Optional[str]:
        """Predict the agent by finding the closest embedding (cosine similarity)."""
        try:
            query_embedding = self._get_embedding(query)
            
            with self._SessionLocal() as db:
                # Find nearest neighbor using <-> (L2 distance) or <=> (cosine distance)
                # We use cosine distance: 1 - cosine_similarity
                nearest = db.query(IntentEmbedding).order_by(
                    IntentEmbedding.embedding.cosine_distance(query_embedding)
                ).first()
                
                if nearest:
                    # Calculate similarity from distance
                    similarity = 1.0 - nearest.embedding.cosine_distance(query_embedding)
                    if similarity >= threshold:
                        return nearest.agent
        except Exception as e:
            logger.error(f"Pre-classifier prediction failed: {e}")
            
        return None


# Singleton instance
_instance = None

def get_preclassifier(db_url: str) -> Optional[PreClassifier]:
    global _instance
    if not PGVECTOR_AVAILABLE:
        logger.warning("pgvector package not installed. Pre-classifier disabled.")
        return None
        
    if _instance is None:
        try:
            _instance = PreClassifier(db_url)
        except Exception as e:
            logger.error(f"Failed to initialize PreClassifier: {e}")
            return None
    return _instance
