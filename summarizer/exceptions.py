"""Custom exceptions for the summarizer package."""


class SummarizerError(Exception):
    """Base exception for all summarizer errors."""
    pass


class TranscriptError(SummarizerError):
    """Raised when transcript extraction fails."""
    pass


class APIError(SummarizerError):
    """Raised when API requests fail."""
    pass


class APIKeyError(SummarizerError):
    """Raised when API key is missing or invalid."""
    pass


class ConfigurationError(SummarizerError):
    """Raised when configuration is invalid."""
    pass


class AudioProcessingError(SummarizerError):
    """Raised when audio processing fails."""
    pass


class SourceNotFoundError(SummarizerError):
    """Raised when the source file/URL is not found."""
    pass


class UnsupportedSourceError(SummarizerError):
    """Raised when the source type is not supported."""
    pass


class VisualModeError(SummarizerError):
    """Raised when visual mode cannot be used."""
    pass


class VideoValidationError(VisualModeError):
    """Raised when a video fails provider limit checks."""
    pass


class UncertainRequest(APIError):
    """The provider may have processed this generation; require explicit replay."""


class ProviderRejected(APIError):
    """Raised for permanent provider-wide failures, where any other section would fail too."""
    pass


class IncompleteSection(APIError):
    """Raised when a response stopped early. ``text`` holds what the model did write."""

    def __init__(self, text: str, reason: str = "the response reached the output token limit"):
        super().__init__(reason)
        self.text = text
