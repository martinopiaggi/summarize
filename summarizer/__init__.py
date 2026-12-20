"""Video Transcript Summarizer package."""
from .core import main
from .exceptions import SummarizerError

__version__ = "0.7.1"
__all__ = ["main", "SummarizerError"]