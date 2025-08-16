# ============================================
# COMPLETE RAG SOLUTION USING LANGEXTRACT
# ============================================

# Installation (run this first)
"""
!pip install -q --upgrade pip
!pip install -q langextract==0.2.0
!pip install -q langchain-google-genai langchain-chroma langchain
!pip install -q pypdf pymupdf pdf2image pytesseract pillow
!pip install -q tqdm psutil
"""

import os
import sys
import gc
import json
import logging
import psutil
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Core imports
from tqdm.auto import tqdm
import numpy as np

# LangExtract imports
try:
    from langextract import DocumentLoader, DocumentProcessor
    from langextract.extractors import TextExtractor, TableExtractor, ImageExtractor
    from langextract.processors import PDFProcessor, ImageProcessor, OCRProcessor
except ImportError:
    print("Installing LangExtract...")
    os.system(f"{sys.executable} -m pip install langextract==0.2.0")
    from langextract import DocumentLoader, DocumentProcessor

# LangChain imports
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('langextract_rag.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================
# OPTIMIZED DOCUMENT PROCESSOR WITH LANGEXTRACT
# ============================================

class LangExtractDocumentProcessor:
    """
    Optimized document processor using LangExtract for memory-efficient processing
    """
    
    def __init__(self, 
                 use_ocr: bool = True,
                 ocr_languages: List[str] = ['eng'],
                 batch_size: int = 5,
                 max_workers: int = 2,
                 cache_dir: str = "./langextract_cache"):
        
        self.use_ocr = use_ocr
        self.batch_size = batch_size
        self.max_workers = max_workers
        self.cache_dir = cache_dir
        self.processed_count = 0
        self.failed_files = []
        
        # Create cache directory
        os.makedirs(cache_dir, exist_ok=True)
        
        # Initialize processors
        self.pdf_processor = PDFProcessor(
            extract_images=use_ocr,
            extract_tables=True
        )
        
        if use_ocr:
            self.ocr_processor = OCRProcessor(
                languages=ocr_languages,
                optimize=True,  # Optimize for speed
                preprocess=True  # Preprocess images for better OCR
            )
            self.image_processor = ImageProcessor(
                ocr_processor=self.ocr_processor
            )
        else:
            self.image_processor = None
        
        # Initialize document loader with memory optimization
        self.loader = DocumentLoader(
            processors={
                '.pdf': self.pdf_processor,
                '.tif': self.image_processor,
                '.tiff': self.image_processor
            },
            batch_size=batch_size,
            max_workers=max_workers,
            cache_results=True,
            cache_dir=cache_dir
        )
        
        logger.info(f"LangExtract processor initialized (OCR: {use_ocr}, Workers: {max_workers})")
    
    def check_memory(self) -> Dict[str, float]:
        """Check current memory usage"""
        process = psutil.Process(os.getpid())
        memory_info = process.memory_info()
        
        return {
            'used_gb': memory_info.rss / (1024**3),
            'available_gb': psutil.virtual_memory().available / (1024**3),
            'percent': psutil.virtual_memory().percent
        }
    
    def process_directory_safe(self, directory: str) -> List[Document]:
        """
        Process directory with memory safety and progress tracking
        """
        directory_path = Path(directory)
        
        # Find all documents
        all_files = []
        for ext in ['.pdf', '.tif', '.tiff']:
            all_files.extend(directory_path.rglob(f'*{ext}'))
            all_files.extend(directory_path.rglob(f'*{ext.upper()}'))
        
        all_files = sorted(set(all_files))
        logger.info(f"Found {len(all_files)} documents to process")
        
        # Check cache for already processed files
        cache_metadata_file = os.path.join(self.cache_dir, "processed_files.json")
        processed_files = set()
        
        if os.path.exists(cache_metadata_file):
            with open(cache_metadata_file, 'r') as f:
                cache_data = json.load(f)
                processed_files = set(cache_data.get('processed', []))
                logger.info(f"Found {len(processed_files)} already processed files in cache")
        
        # Filter out already processed files
        files_to_process = [f for f in all_files if str(f) not in processed_files]
        logger.info(f"Need to process {len(files_to_process)} new files")
        
        # Process files in small batches with memory monitoring
        processed_documents = []
        
        with tqdm(total=len(files_to_process), desc="Processing documents") as pbar:
            for i in range(0, len(files_to_process), self.batch_size):
                batch_files = files_to_process[i:i + self.batch_size]
                
                # Check memory before processing
                mem_status = self.check_memory()
                if mem_status['percent'] > 80:
                    logger.warning(f"High memory usage: {mem_status['percent']:.1f}%")
                    gc.collect()
                
                try:
                    # Process batch with LangExtract
                    batch_results = self.loader.load_batch(
                        [str(f) for f in batch_files],
                        show_progress=False
                    )
                    
                    # Convert to LangChain documents
                    for file_path, result in zip(batch_files, batch_results):
                        if result and result.text and result.text.strip():
                            # Create document with metadata
                            doc = Document(
                                page_content=result.text,
                                metadata={
                                    'source': str(file_path),
                                    'filename': file_path.name,
                                    'file_type': file_path.suffix.lower(),
                                    'page_count': result.metadata.get('page_count', 1),
                                    'extraction_method': result.metadata.get('method', 'unknown'),
                                    'has_tables': bool(result.metadata.get('tables', [])),
                                    'word_count': len(result.text.split()),
                                    'char_count': len(result.text)
                                }
                            )
                            processed_documents.append(doc)
                            processed_files.add(str(file_path))
                            self.processed_count += 1
                        else:
                            self.failed_files.append(str(file_path))
                            logger.warning(f"No text extracted from {file_path.name}")
                    
                except Exception as e:
                    logger.error(f"Error processing batch: {e}")
                    for f in batch_files:
                        self.failed_files.append(str(f))
                
                # Update progress
                pbar.update(len(batch_files))
                
                # Save progress to cache
                with open(cache_metadata_file, 'w') as f:
                    json.dump({
                        'processed': list(processed_files),
                        'failed': self.failed_files,
                        'last_updated': datetime.now().isoformat()
                    }, f)
                
                # Clear memory after each batch
                gc.collect()
        
        logger.info(f"Successfully processed {len(processed_documents)} documents")
        logger.info(f"Failed to process {len(self.failed_files)} documents")
        
        return processed_documents
    
    def get_processing_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return {
            'total_processed': self.processed_count,
            'failed_count': len(self.failed_files),
            'failed_files': self.failed_files[:10],  # First 10 failed files
            'cache_dir': self.cache_dir
        }

# ============================================
# COMPLETE LANGEXTRACT RAG APPLICATION
# ============================================

class LangExtractRAG:
    """
    Complete RAG implementation using LangExtract for robust document processing
    """
    
    def __init__(self,
                 model_name: str = "gemini-1.5-pro-latest",
                 embedding_model: str = "models/text-embedding-004",
                 vector_store_path: str = "./langextract_chroma_db",
                 temperature: float = 0.1):
        
        self.model_name = model_name
        self.embedding_model = embedding_model
        self.vector_store_path = vector_store_path
        self.temperature = temperature
        
        # Check API key
        if not os.getenv("GOOGLE_API_KEY"):
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        # Initialize components
        self._init_models()
        self._init_vector_store()
        
        # Document processor (initialized when needed)
        self.doc_processor = None
        self.qa_chain = None
    
    def _init_models(self):
        """Initialize LLM and embeddings"""
        logger.info(f"Initializing models...")
        
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model=self.embedding_model
        )
        
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            temperature=self.temperature,
            convert_system_message_to_human=True,
            max_output_tokens=2048
        )
        
        logger.info("✓ Models initialized")
    
    def _init_vector_store(self):
        """Initialize or load vector store"""
        if os.path.exists(self.vector_store_path):
            logger.info(f"Loading existing vector store from {self.vector_store_path}")
            self.vector_store = Chroma(
                persist_directory=self.vector_store_path,
                embedding_function=self.embeddings
            )
            try:
                count = self.vector_store._collection.count()
                logger.info(f"✓ Loaded vector store with {count} documents")
            except:
                logger.info("✓ Loaded vector store")
        else:
            logger.info("No existing vector store found. Will create new one during ingestion.")
            self.vector_store = None
    
    def ingest_documents(self,
                        data_directory: str,
                        use_ocr: bool = True,
                        chunk_size: int = 1000,
                        chunk_overlap: int = 200,
                        batch_size: int = 5,
                        chunks_per_batch: int = 500):
        """
        Main ingestion pipeline using LangExtract
        """
        logger.info("="*60)
        logger.info("STARTING DOCUMENT INGESTION WITH LANGEXTRACT")
        logger.info("="*60)
        
        # Initialize document processor
        self.doc_processor = LangExtractDocumentProcessor(
            use_ocr=use_ocr,
            batch_size=batch_size,
            max_workers=2,  # Conservative for stability
            cache_dir="./langextract_cache"
        )
        
        # Step 1: Process documents
        logger.info("\nStep 1: Processing documents with LangExtract...")
        processed_docs = self.doc_processor.process_directory_safe(data_directory)
        
        if not processed_docs:
            logger.error("No documents were successfully processed!")
            return
        
        # Step 2: Split documents into chunks
        logger.info(f"\nStep 2: Splitting {len(processed_docs)} documents into chunks...")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", ", ", " "]
        )
        
        # Split in batches to manage memory
        all_chunks = []
        
        for i in tqdm(range(0, len(processed_docs), 50), desc="Splitting documents"):
            batch_docs = processed_docs[i:i + 50]
            batch_chunks = text_splitter.split_documents(batch_docs)
            
            # Add chunk metadata
            for j, chunk in enumerate(batch_chunks):
                chunk.metadata['chunk_index'] = j
                chunk.metadata['parent_doc'] = chunk.metadata.get('filename', 'unknown')
            
            all_chunks.extend(batch_chunks)
            gc.collect()
        
        logger.info(f"Created {len(all_chunks)} chunks")
        
        # Step 3: Ingest chunks into vector store
        logger.info(f"\nStep 3: Ingesting chunks into ChromaDB...")
        
        # Initialize vector store if needed
        if self.vector_store is None:
            first_batch = all_chunks[:chunks_per_batch]
            logger.info("Creating new vector store...")
            
            self.vector_store = Chroma.from_documents(
                documents=first_batch,
                embedding=self.embeddings,
                persist_directory=self.vector_store_path
            )
            start_idx = chunks_per_batch
        else:
            logger.info("Appending to existing vector store...")
            start_idx = 0
        
        # Ingest remaining chunks in batches
        total_batches = (len(all_chunks) - start_idx + chunks_per_batch - 1) // chunks_per_batch
        
        with tqdm(total=total_batches, desc="Ingesting batches") as pbar:
            for i in range(start_idx, len(all_chunks), chunks_per_batch):
                batch = all_chunks[i:i + chunks_per_batch]
                
                try:
                    self.vector_store.add_documents(batch)
                    self.vector_store.persist()
                    pbar.update(1)
                    
                    # Memory management
                    gc.collect()
                    
                except Exception as e:
                    logger.error(f"Error ingesting batch: {e}")
                    # Continue with next batch
        
        # Final statistics
        try:
            final_count = self.vector_store._collection.count()
            logger.info(f"\n✓ Ingestion complete! Total documents in vector store: {final_count}")
        except:
            logger.info("\n✓ Ingestion complete!")
        
        # Save processing stats
        stats = self.doc_processor.get_processing_stats()
        with open("langextract_processing_stats.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        logger.info(f"Processing statistics saved to langextract_processing_stats.json")
    
    def setup_qa_chain(self):
        """Setup QA chain for querying"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized. Run ingest_documents first.")
        
        logger.info("Setting up QA chain...")
        
        prompt_template = """You are a helpful AI assistant. Use the following context to answer the question.
If you cannot answer the question based on the context, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Detailed Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 5}
            ),
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True,
            verbose=False
        )
        
        logger.info("✓ QA chain ready")
    
    def ask(self, question: str, return_sources: bool = True) -> Dict[str, Any]:
        """Ask a question and get answer with sources"""
        if not self.qa_chain:
            self.setup_qa_chain()
        
        logger.info(f"Processing question: {question}")
        
        try:
            result = self.qa_chain.invoke({"query": question})
            
            response = {
                "question": question,
                "answer": result.get("result", "No answer found."),
                "timestamp": datetime.now().isoformat()
            }
            
            if return_sources:
                sources = []
                for doc in result.get("source_documents", []):
                    sources.append({
                        "filename": doc.metadata.get("filename", "Unknown"),
                        "file_type": doc.metadata.get("file_type", "Unknown"),
                        "chunk_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                    })
                response["sources"] = sources
            
            return response
            
        except Exception as e:
            logger.error(f"Error processing question: {e}")
            return {
                "question": question,
                "answer": f"Error: {str(e)}",
                "timestamp": datetime.now().isoformat()
            }
    
    def search_similar(self, query: str, k: int = 5) -> List[Document]:
        """Search for similar documents"""
        if not self.vector_store:
            raise ValueError("Vector store not initialized")
        
        return self.vector_store.similarity_search(query, k=k)

# ============================================
# UTILITY FUNCTIONS
# ============================================

def test_langextract_setup():
    """Test if LangExtract is properly set up"""
    try:
        from langextract import __version__
        print(f"✓ LangExtract version: {__version__}")
        
        # Test OCR
        import pytesseract
        print(f"✓ Tesseract available")
        
        # Test memory
        mem = psutil.virtual_memory()
        print(f"✓ Available memory: {mem.available / (1024**3):.1f} GB")
        
        return True
    except Exception as e:
        print(f"✗ Setup issue: {e}")
        return False

# ============================================
# MAIN EXECUTION
# ============================================

def main():
    """Main execution function"""
    
    # Your data directory
    data_folder = "C:/Users/mdrub/Desktop/Docs/SeaWater/GCC Data/1. RFI Data/1. Docs & Dwgs/Data"
    
    # Test setup
    print("Testing LangExtract setup...")
    if not test_langextract_setup():
        print("Please fix setup issues before proceeding.")
        return
    
    print("\n" + "="*60)
    print("LANGEXTRACT RAG SYSTEM")
    print("="*60)
    
    # Initialize RAG system
    print("\nInitializing RAG system...")
    rag = LangExtractRAG(
        model_name="gemini-1.5-pro-latest",
        embedding_model="models/text-embedding-004",
        vector_store_path="./langextract_chroma_db"
    )
    
    # Check if we need to ingest documents
    if rag.vector_store is None or input("\nIngest documents? (y/n): ").lower() == 'y':
        print("\nStarting document ingestion...")
        print("This will:")
        print("- Process documents in small batches (5 at a time)")
        print("- Cache progress to resume if interrupted")
        print("- Use OCR for scanned documents")
        print("- Create searchable chunks in ChromaDB")
        
        rag.ingest_documents(
            data_directory=data_folder,
            use_ocr=True,
            chunk_size=1000,
            chunk_overlap=200,
            batch_size=5,  # Process 5 files at a time
            chunks_per_batch=500  # Ingest 500 chunks at a time
        )
    
    # Setup QA
    print("\nSetting up QA system...")
    rag.setup_qa_chain()
    
    # Test with a question
    print("\nTesting the system...")
    test_question = "What are the main topics or themes in these documents?"
    response = rag.ask(test_question)
    
    print(f"\nQuestion: {response['question']}")
    print(f"\nAnswer: {response['answer']}")
    
    if response.get('sources'):
        print("\nSources:")
        for i, source in enumerate(response['sources'][:3], 1):
            print(f"{i}. {source['filename']} ({source['file_type']})")
    
    print("\n✓ LangExtract RAG system is ready!")
    print("\nUsage:")
    print('response = rag.ask("Your question here")')
    print('docs = rag.search_similar("search term", k=5)')
    
    return rag

# ============================================
# JUPYTER NOTEBOOK HELPER
# ============================================

class InteractiveRAG:
    """Helper class for interactive use in Jupyter notebooks"""
    
    def __init__(self, rag: LangExtractRAG):
        self.rag = rag
    
    def chat(self):
        """Interactive chat interface"""
        print("RAG Chat Interface (type 'exit' to quit)")
        print("-" * 40)
        
        while True:
            question = input("\nYou: ")
            if question.lower() in ['exit', 'quit', 'q']:
                break
            
            response = self.rag.ask(question, return_sources=True)
            print(f"\nAssistant: {response['answer']}")
            
            if response.get('sources'):
                print(f"\nBased on {len(response['sources'])} sources")
    
    def batch_questions(self, questions: List[str]) -> List[Dict[str, Any]]:
        """Process multiple questions"""
        results = []
        for q in tqdm(questions, desc="Processing questions"):
            results.append(self.rag.ask(q))
        return results

# Run main if executed directly
if __name__ == "__main__":
    rag_system = main()
    
    # Create interactive helper
    interactive = InteractiveRAG(rag_system)
    print("\nFor interactive chat: interactive.chat()")
    print("For batch questions: results = interactive.batch_questions(['q1', 'q2', ...])")
