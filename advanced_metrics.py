"""
Advanced evaluation metrics for LLM systems.

Includes semantic similarity, BLEU, ROUGE, and other NLP metrics.
"""
import re
from typing import List, Dict, Any, Optional
import logging

import logging

logger = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not available. Semantic similarity metrics will be disabled.")

try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score
    from nltk.tokenize import word_tokenize
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    logger.warning("nltk not available. BLEU/METEOR metrics will be disabled.")

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    logger.warning("rouge-score not available. ROUGE metrics will be disabled.")


class AdvancedMetrics:
    """Advanced metrics calculator for LLM evaluation."""
    
    def __init__(self, embedding_model: Optional[str] = None):
        """
        Initialize advanced metrics calculator.
        
        Args:
            embedding_model: Model name for semantic similarity (default: all-MiniLM-L6-v2)
        """
        self.embedding_model_name = embedding_model or "sentence-transformers/all-MiniLM-L6-v2"
        self.embedding_model = None
        
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.embedding_model = SentenceTransformer(self.embedding_model_name)
            except Exception as e:
                logging.warning(f"Failed to load embedding model: {e}")
        
        if NLTK_AVAILABLE:
            try:
                nltk.download('punkt', quiet=True)
                nltk.download('wordnet', quiet=True)
                nltk.download('omw-1.4', quiet=True)
            except Exception:
                pass
        
        if ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    def calculate_semantic_similarity(
        self,
        text1: str,
        text2: str
    ) -> float:
        """
        Calculate semantic similarity using embeddings.
        
        Returns:
            Similarity score between 0.0 and 1.0
        """
        if not self.embedding_model:
            return 0.0
        
        try:
            embeddings = self.embedding_model.encode([text1, text2])
            similarity = self._cosine_similarity(embeddings[0], embeddings[1])
            return float(similarity)
        except Exception as e:
            logging.error(f"Error calculating semantic similarity: {e}")
            return 0.0
    
    def calculate_bleu_score(
        self,
        predicted: str,
        reference: str,
        smoothing: bool = True
    ) -> float:
        """
        Calculate BLEU score.
        
        Args:
            predicted: Predicted text
            reference: Reference text
            smoothing: Use smoothing function
            
        Returns:
            BLEU score between 0.0 and 1.0
        """
        if not NLTK_AVAILABLE:
            return 0.0
        
        try:
            pred_tokens = word_tokenize(predicted.lower())
            ref_tokens = word_tokenize(reference.lower())
            
            if smoothing:
                smoothing_func = SmoothingFunction().method1
                score = sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smoothing_func)
            else:
                score = sentence_bleu([ref_tokens], pred_tokens)
            
            return float(score)
        except Exception as e:
            logging.error(f"Error calculating BLEU score: {e}")
            return 0.0
    
    def calculate_meteor_score(
        self,
        predicted: str,
        reference: str
    ) -> float:
        """
        Calculate METEOR score.
        
        Args:
            predicted: Predicted text
            reference: Reference text
            
        Returns:
            METEOR score between 0.0 and 1.0
        """
        if not NLTK_AVAILABLE:
            return 0.0
        
        try:
            pred_tokens = word_tokenize(predicted.lower())
            ref_tokens = word_tokenize(reference.lower())
            score = meteor_score([ref_tokens], pred_tokens)
            return float(score)
        except Exception as e:
            logging.error(f"Error calculating METEOR score: {e}")
            return 0.0
    
    def calculate_rouge_scores(
        self,
        predicted: str,
        reference: str
    ) -> Dict[str, float]:
        """
        Calculate ROUGE-1, ROUGE-2, and ROUGE-L scores.
        
        Args:
            predicted: Predicted text
            reference: Reference text
            
        Returns:
            Dictionary with rouge1, rouge2, rougeL scores
        """
        if not ROUGE_AVAILABLE:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
        try:
            scores = self.rouge_scorer.score(reference, predicted)
            return {
                "rouge1": scores["rouge1"].fmeasure,
                "rouge2": scores["rouge2"].fmeasure,
                "rougeL": scores["rougeL"].fmeasure
            }
        except Exception as e:
            logging.error(f"Error calculating ROUGE scores: {e}")
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    
    def calculate_answer_length_ratio(
        self,
        predicted: str,
        reference: str
    ) -> float:
        """
        Calculate the ratio of predicted answer length to reference length.
        
        Returns:
            Ratio (predicted_length / reference_length)
        """
        if not reference:
            return 0.0
        
        pred_len = len(predicted.split())
        ref_len = len(reference.split())
        
        if ref_len == 0:
            return 0.0
        
        return pred_len / ref_len
    
    def calculate_factual_consistency(
        self,
        predicted: str,
        reference: str
    ) -> float:
        """
        Calculate factual consistency by extracting numbers and dates.
        
        Returns:
            Consistency score based on matching facts
        """
        # Extract numbers and dates
        pred_numbers = set(re.findall(r'\d+\.?\d*', predicted))
        ref_numbers = set(re.findall(r'\d+\.?\d*', reference))
        
        pred_dates = set(re.findall(r'\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}', predicted))
        ref_dates = set(re.findall(r'\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}', reference))
        
        # Calculate overlap
        number_overlap = len(pred_numbers & ref_numbers) / len(ref_numbers) if ref_numbers else 0.0
        date_overlap = len(pred_dates & ref_dates) / len(ref_dates) if ref_dates else 0.0
        
        # Average of both
        return (number_overlap + date_overlap) / 2.0 if (ref_numbers or ref_dates) else 0.5
    
    def calculate_all_metrics(
        self,
        predicted: str,
        reference: str
    ) -> Dict[str, float]:
        """
        Calculate all available advanced metrics.
        
        Args:
            predicted: Predicted text
            reference: Reference text
            
        Returns:
            Dictionary with all metric scores
        """
        metrics = {}
        
        # Semantic similarity
        metrics["semantic_similarity"] = self.calculate_semantic_similarity(predicted, reference)
        
        # BLEU and METEOR
        if NLTK_AVAILABLE:
            metrics["bleu"] = self.calculate_bleu_score(predicted, reference)
            metrics["meteor"] = self.calculate_meteor_score(predicted, reference)
        
        # ROUGE
        if ROUGE_AVAILABLE:
            rouge_scores = self.calculate_rouge_scores(predicted, reference)
            metrics.update(rouge_scores)
        
        # Other metrics
        metrics["length_ratio"] = self.calculate_answer_length_ratio(predicted, reference)
        metrics["factual_consistency"] = self.calculate_factual_consistency(predicted, reference)
        
        return metrics
    
    @staticmethod
    def _cosine_similarity(vec1, vec2) -> float:
        """Calculate cosine similarity between two vectors."""
        import numpy as np
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)

