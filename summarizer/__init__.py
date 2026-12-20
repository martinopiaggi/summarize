"""Video Transcript Summarizer package."""
from .core import main
from .exceptions import SummarizerError

__version__ = "0.8.0"
__all__ = ["main", "SummarizerError"]