"""
LlamaIndex RAG Engine Service
"""

import time
import logging
from typing import Dict, Any, List
from llama_index import Document, GPTVectorStoreIndex, SimpleDirectoryReader, ServiceContext
from llama_index.embeddings import OpenAIEmbedding
from llama_index.llm import Ollama

logger = logging.getLogger(__name__)

class LlamaIndexRAG:
    """RAG engine using LlamaIndex"""
    
    def __init__(self):
        """Initialize RAG engine"""
        try:
            # Initialize embeddings
            self.embed_model = OpenAIEmbedding()
            
            # Initialize LLM
            self.llm = Ollama(model="llama2")
            
            # Create service context
            self.service_context = ServiceContext.from_defaults(
                embed_model=self.embed_model,
                llm=self.llm
            )
            
            # Initialize index
            self.index = GPTVectorStoreIndex(
                [],
                service_context=self.service_context
            )
            
            logger.info("LlamaIndexRAG initialized")
        except Exception as e:
            logger.error(f"Failed to initialize: {e}")
            raise
    
    def query(self, query_str: str, top_k: int = 5) -> Dict[str, Any]:
        """
        Query the RAG system
        
        Args:
            query_str: Query string
            top_k: Top K results
        
        Returns:
            Query result
        """
        start_time = time.time()
        
        try:
            query_engine = self.index.as_query_engine(
                similarity_top_k=top_k
            )
            
            response = query_engine.query(query_str)
            
            latency = (time.time() - start_time) * 1000
            
            # Extract sources
            sources = []
            if hasattr(response, 'source_nodes'):
                sources = [
                    {
                        "content": node.get_content(),
                        "score": node.score
                    }
                    for node in response.source_nodes[:top_k]
                ]
            
            return {
                "answer": str(response),
                "sources": sources,
                "latency_ms": latency
            }
        except Exception as e:
            logger.error(f"Query failed: {e}")
            raise
    
    def ingest_documents(self, documents_path: str) -> Dict[str, Any]:
        """
        Ingest documents
        
        Args:
            documents_path: Path to documents
        
        Returns:
            Ingestion result
        """
        try:
            documents = SimpleDirectoryReader(
                documents_path
            ).load_data()
            
            self.index = GPTVectorStoreIndex.from_documents(
                documents,
                service_context=self.service_context
            )
            
            logger.info(f"Ingested {len(documents)} documents")
            
            return {
                "status": "success",
                "documents_count": len(documents)
            }
        except Exception as e:
            logger.error(f"Ingestion failed: {e}")
            raise
