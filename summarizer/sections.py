"""Ordered section outcomes for text, video and machine-readable exports."""

from .chat import mark_incomplete
from .exceptions import (
    APIError,
    IncompleteSection,
    ProviderRejected,
    SummarizerError,
    UncertainRequest,
)


class Sections:
    def __init__(self, config):
        self.config = config
        self.records = config.setdefault("sections", [])
        self.results = []
        self.errors = []
        self.has_text = False

    def add(self, index, timestamp, label, outcome, *, skipped=False):
        error = None
        if isinstance(outcome, Exception):
            error = str(outcome) if isinstance(outcome, SummarizerError) else type(outcome).__name__
            text = outcome.text if isinstance(outcome, IncompleteSection) else ""
            if skipped:
                state = "skipped"
            elif isinstance(outcome, UncertainRequest):
                state = "uncertain"
            elif isinstance(outcome, IncompleteSection):
                state = "truncated"
            else:
                state = "failed"
            self.errors.append(outcome)
            self.config["incomplete"] = True
        else:
            text = outcome.strip()
            state = "complete" if text else "empty"

        self.records.append({"index": index, "timestamp": timestamp, "status": state, "error": error})
        # A visible gap is not itself a usable answer.
        self.has_text |= bool(text.strip())
        if error is not None:
            text = mark_incomplete(text, label, error or "no answer")
        if text:
            self.results.append((timestamp, text))

    def finish(self):
        if self.errors and not self.has_text:
            rejection = next((error for error in self.errors if isinstance(error, ProviderRejected)), None)
            error = rejection or self.errors[0]
            if isinstance(error, SummarizerError):
                raise error
            raise APIError(f"Section failed: {type(error).__name__}") from error
        return self.results
