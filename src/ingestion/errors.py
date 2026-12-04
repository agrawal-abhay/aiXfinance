"""Shared, user-facing document ingestion exceptions."""


class IngestionError(ValueError):
    """Base class for clear document-ingestion failures."""


class UnsupportedFormatError(IngestionError):
    """Raised when a file extension is not supported."""


class DocumentReadError(IngestionError):
    """Raised when a file cannot be read from storage."""


class CorruptedDocumentError(IngestionError):
    """Raised when a document is malformed or cannot be parsed."""


class NoUsableTextError(IngestionError):
    """Raised when no extractable text can be found."""
