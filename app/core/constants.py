"""Application-wide constants and status enumerations."""

from enum import StrEnum


class Environment(StrEnum):
    """Supported application runtime environments."""

    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class LogFormat(StrEnum):
    """Supported log output formats."""

    JSON = "json"
    CONSOLE = "console"


class ErrorCode(StrEnum):
    """Standardized machine-readable API error codes."""

    INTERNAL_ERROR = "INTERNAL_ERROR"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    BAD_REQUEST = "BAD_REQUEST"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"
    RATE_LIMITED = "RATE_LIMITED"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    UNSAFE_FILE = "UNSAFE_FILE"
    INVALID_FILE_TYPE = "INVALID_FILE_TYPE"
    INVALID_PDF_HEADER = "INVALID_PDF_HEADER"
    EMPTY_FILE = "EMPTY_FILE"
    FILE_TOO_LARGE = "FILE_TOO_LARGE"
    DUPLICATE_DOCUMENT = "DUPLICATE_DOCUMENT"
    DOCUMENT_NOT_FOUND = "DOCUMENT_NOT_FOUND"
    PDF_FILE_NOT_FOUND = "PDF_FILE_NOT_FOUND"
    PDF_CORRUPTED = "PDF_CORRUPTED"
    PDF_ENCRYPTED = "PDF_ENCRYPTED"
    PDF_EMPTY = "PDF_EMPTY"
    DOCUMENT_CORRUPTED = "DOCUMENT_CORRUPTED"
    DOCUMENT_EMPTY = "DOCUMENT_EMPTY"
    INVALID_DOCX = "INVALID_DOCX"
    INVALID_TXT = "INVALID_TXT"
    EMBEDDING_ERROR = "EMBEDDING_ERROR"
    QUEUE_UNAVAILABLE = "QUEUE_UNAVAILABLE"
    DOCUMENT_NOT_READY = "DOCUMENT_NOT_READY"
    NO_READY_DOCUMENTS = "NO_READY_DOCUMENTS"
    RERANKER_DISABLED = "RERANKER_DISABLED"
    RERANKER_ERROR = "RERANKER_ERROR"
    LLM_CONFIG_ERROR = "LLM_CONFIG_ERROR"
    LLM_PROVIDER_ERROR = "LLM_PROVIDER_ERROR"
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_OUTPUT_INVALID = "LLM_OUTPUT_INVALID"
    DATASET_INTEGRITY_ERROR = "DATASET_INTEGRITY_ERROR"
    EVALUATION_RUN_ERROR = "EVALUATION_RUN_ERROR"


PDF_MAGIC_BYTES = b"%PDF-"
DOCX_MAGIC_BYTES = b"PK\x03\x04"
ALLOWED_PDF_EXTENSIONS = (".pdf",)
ALLOWED_PDF_CONTENT_TYPES = ("application/pdf",)
DOCX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
ALLOWED_DOCUMENT_EXTENSIONS = (".pdf", ".docx", ".txt")
ALLOWED_DOCUMENT_CONTENT_TYPES = (
    "application/pdf",
    DOCX_CONTENT_TYPE,
    "text/plain",
)
EXTENSION_TO_FORMAT: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
}


class LLMProviderName(StrEnum):
    """Supported LLM provider backends."""

    GEMINI = "gemini"
    MOCK = "mock"


class EmbeddingProviderName(StrEnum):
    """Supported embedding provider backends."""

    LOCAL = "local"
    GEMINI = "gemini"


class StorageBackendName(StrEnum):
    """Supported raw document storage backends."""

    LOCAL = "local"
    S3 = "s3"


class IngestionExecutionMode(StrEnum):
    """Supported background ingestion execution modes."""

    ARQ = "arq"
    IN_PROCESS = "in_process"


class AnswerStatus(StrEnum):
    """Structured generation status returned by the LLM."""

    ANSWERED = "ANSWERED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class QueryLogStatus(StrEnum):
    """Lifecycle outcome recorded in query_logs."""

    SUCCEEDED = "SUCCEEDED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    FAILED = "FAILED"


class CitationVerificationStatus(StrEnum):
    """Deterministic per-citation provenance verification outcome."""

    VALID = "VALID"
    INVALID = "INVALID"
    NOT_RETRIEVED = "NOT_RETRIEVED"
    METADATA_MISMATCH = "METADATA_MISMATCH"
    QUOTE_MISMATCH = "QUOTE_MISMATCH"


class DocumentStatus(StrEnum):
    """Lifecycle states for uploaded documents."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class IngestionJobStatus(StrEnum):
    """Lifecycle states for asynchronous ingestion jobs."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class EvaluationRunStatus(StrEnum):
    """Lifecycle states for crash-safe evaluation runs."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
