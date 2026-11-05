"""Prompt ensemble templates for YOLOE."""

from collections.abc import Sequence
import torch

# Base COCO classes where performance is better than ensembling.
COCO_BASE_CLASSES: frozenset[str] = frozenset({
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
})

DETECTION_TEMPLATES: tuple[str, ...] = (
    "a cropped photo of {article} {query}",
    "a close-up photo of {article} {query}",
    "a photo of the {query}",
    "a good photo of {article} {query}",
    "a photo of {article} {query}",
)


def is_base_category(query: str) -> bool:
    """Return True if query matches a known COCO base class (case-insensitive)."""
    return query.strip().lower() in COCO_BASE_CLASSES


def format_article(word: str) -> str:
    """Return 'an' if the word begins with a vowel sound, else 'a'."""
    # Note: This is not correct for all queries (e.g. "a user"), but cosine
    # similarity is robust to the article.
    first = word.strip().lower()[:1]
    return "an" if first in {"a", "e", "i", "o", "u"} else "a"


def generate_prompts(query: str, templates: Sequence[str] | None = None) -> list[str]:
    """Generate prompts for a given query."""
    clean_query = query.strip()
    article = format_article(clean_query)
    chosen_templates = templates if templates is not None else DETECTION_TEMPLATES
    return [t.format(query=clean_query, article=article) for t in chosen_templates]


def compute_prototype_embedding(model, prompts: Sequence[str]) -> torch.Tensor:
    """Compute the L2-normalized prototype embedding across a set of prompts.

    Args:
        model: YOLOE model instance exposing `get_text_pe(prompts)`.
        prompts: Collection of text strings to embed and average.

    Returns:
        torch.Tensor of shape (1, 1, embed_dim) normalized to unit length.
    """
    if not prompts:
        raise ValueError("Prompts sequence cannot be empty")

    pe = model.get_text_pe(list(prompts))   # Shape (1, len(prompts), embed_dim)
    pe_mean = pe.mean(dim=1, keepdim=True)
    return pe_mean / pe_mean.norm(dim=-1, keepdim=True)
