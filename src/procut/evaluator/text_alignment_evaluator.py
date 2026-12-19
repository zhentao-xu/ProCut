from collections import Counter

from procut._logging import logger

from .abstract_qa_evaluator import BaseQAEvaluator
from .constants import KEY_ANSWER_TO_BE_EVALUATED, KEY_GOLDEN_ANSWER
from .models import TextAlignmentEvaluationResult
from .utils import DEFAULT_ANSWER_PARSER


def ensure_nltk_punkt():
    """
    Ensure that the NLTK 'punkt' tokenizer is available.
    Downloads it if not present, with robust error handling and logging.
    """
    import nltk

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        logger.info("NLTK 'punkt' not found. Attempting to download...")
        try:
            nltk.download("punkt", quiet=True)
            nltk.data.find("tokenizers/punkt")
            logger.info("Successfully downloaded NLTK 'punkt' tokenizer.")
        except Exception as e:
            logger.error(f"Failed to download NLTK 'punkt' tokenizer: {e}")
            raise RuntimeError("Could not ensure NLTK 'punkt' tokenizer is available.") from e


# Define global constants for metrics
F1_SCORE = "f1_score"
PRECISION = "precision"
RECALL = "recall"
BLEU = "bleu"
ROUGE1 = "rouge1"


class TextAlignmentEvaluator(BaseQAEvaluator[TextAlignmentEvaluationResult]):
    def __init__(
        self,
        answer_parser=DEFAULT_ANSWER_PARSER,  # Inject the default AnswerParser
    ) -> None:
        """
        Initializes the text alignment evaluator.
        """
        super().__init__()
        # Initialize the rouge scorer for ROUGE-1 using stemming.
        from rouge_score import rouge_scorer

        self.rouge_scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
        self.answer_parser = answer_parser

    def _evaluate(self, **kwargs) -> TextAlignmentEvaluationResult:
        """
        Computes all alignment metrics between the candidate and reference answers.
        """
        # Retrieve candidate and reference answers.
        candidate = kwargs[KEY_ANSWER_TO_BE_EVALUATED]
        reference = kwargs[KEY_GOLDEN_ANSWER]

        # Parse the candidate answer using the AnswerParser.
        candidate = self.answer_parser.parse_answer(candidate)

        if candidate is None or candidate.strip() == "":
            # If candidate answer is empty return zeros.
            metrics = {F1_SCORE: 0.0, PRECISION: 0.0, RECALL: 0.0, BLEU: 0.0, ROUGE1: 0.0}
        else:
            metrics = self.compute_all_metrics(candidate, reference)

        return TextAlignmentEvaluationResult(**metrics)

    def compute_all_metrics(self, candidate: str, reference: str):
        """
        Computes all individual metrics and returns a dictionary.
        """
        precision = self.compute_precision(candidate, reference)
        recall = self.compute_recall(candidate, reference)
        f1_score = self.compute_f1(precision, recall)
        bleu = self.compute_bleu(candidate, reference)
        rouge1 = self.compute_rouge1(candidate, reference)
        return {F1_SCORE: f1_score, PRECISION: precision, RECALL: recall, BLEU: bleu, ROUGE1: rouge1}

    def tokenize(self, text: str):
        """
        Tokenizes the text using NLTK's word_tokenize.
        If an error occurs, falls back to a simple whitespace split.
        """
        try:
            from nltk.tokenize import word_tokenize

            tokens = word_tokenize(text)
        except Exception:
            tokens = text.split()
        return tokens

    def compute_precision(self, candidate: str, reference: str) -> float:
        """
        Computes token-based precision: (number of common tokens) / (total tokens in candidate).
        """
        candidate_tokens = self.tokenize(candidate)
        reference_tokens = self.tokenize(reference)
        if not candidate_tokens:
            return 0.0
        common = Counter(candidate_tokens) & Counter(reference_tokens)
        common_count = sum(common.values())
        return common_count / len(candidate_tokens)

    def compute_recall(self, candidate: str, reference: str) -> float:
        """
        Computes token-based recall: (number of common tokens) / (total tokens in reference).
        """
        candidate_tokens = self.tokenize(candidate)
        reference_tokens = self.tokenize(reference)
        if not reference_tokens:
            return 0.0
        common = Counter(candidate_tokens) & Counter(reference_tokens)
        common_count = sum(common.values())
        return common_count / len(reference_tokens)

    def compute_f1(self, precision: float, recall: float) -> float:
        """
        Computes the F1 score as the harmonic mean of precision and recall.
        """
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def compute_bleu(self, candidate: str, reference: str) -> float:
        """
        Computes BLEU score using NLTK's sentence_bleu function with smoothing.
        """
        candidate_tokens = self.tokenize(candidate)
        reference_tokens = [self.tokenize(reference)]
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

        smoothing = SmoothingFunction().method1
        try:
            bleu_score = sentence_bleu(reference_tokens, candidate_tokens, smoothing_function=smoothing)
        except Exception:
            bleu_score = 0.0
        return bleu_score

    def compute_rouge1(self, candidate: str, reference: str) -> float:
        """
        Computes the ROUGE-1 F-measure using the rouge_score library.
        """
        scores = self.rouge_scorer.score(reference, candidate)
        return scores["rouge1"].fmeasure
