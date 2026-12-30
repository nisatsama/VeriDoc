"""PostgreSQL full-text search (GIN) and exact-identifier lexical retrieval."""

import re
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import Float, case, cast, func, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import DocumentStatus
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.retrieval.models import LexicalSearchHit, RetrievalFilters

# Extracts clean query tokens while stripping surrounding punctuation like ?, !, (, ), ', ".
_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")

# Patterns recognizing high-signal technical/domain identifiers.
_IDENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # API paths such as /api/v1/documents/upload or /health
    re.compile(r"^/[A-Za-z0-9._~/-]+$"),
    # Filenames such as hr_policy_2026.pdf or report.v2.json
    re.compile(r"^[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,8}$"),
    # Dotted section/version numbers such as 4.2.1 or v2.1.0
    re.compile(r"^(?:v?\d+(?:\.\d+)+)$", re.IGNORECASE),
    # Hyphenated codes containing digits or uppercase prefixes, e.g. HR-2026-014, EMP-1045
    re.compile(r"^(?:[A-Za-z0-9]+-[A-Za-z0-9-]+)$"),
    # SCREAMING_SNAKE_CASE error codes or constants, e.g. DOCUMENT_NOT_FOUND, ERR_404
    re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$"),
    # Mixed alphanumeric identifiers with digits, e.g. ISO27001, EMP1045, v2
    re.compile(r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9_]+$"),
)

_BOOLEAN_KEYWORDS = {"AND", "OR", "NOT"}


def escape_like_pattern(value: str) -> str:
    """Escape LIKE/ILIKE wildcards (\\, %, _) so identifiers match literally."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def extract_exact_identifiers(query: str) -> list[str]:
    """Extract unique exact identifiers (codes, paths, filenames, versions) from query."""
    identifiers: list[str] = []
    seen: set[str] = set()

    for raw_token in _RAW_TOKEN_RE.findall(query):
        token = raw_token.strip(".,:;!?\"'()[]{}")
        if not token:
            continue
        if any(pattern.match(token) for pattern in _IDENT_PATTERNS) and token not in seen:
            seen.add(token)
            identifiers.append(token)

    return identifiers


def build_websearch_or_query(query: str) -> str:
    """Build a syntax-safe PostgreSQL websearch_to_tsquery OR expression."""
    tokens: list[str] = []
    seen: set[str] = set()

    for raw_token in _RAW_TOKEN_RE.findall(query):
        token = raw_token.strip(".,:;!?\"'()[]{}-")
        if not token:
            continue
        if token.upper() in _BOOLEAN_KEYWORDS:
            continue
        lowered = token.lower()
        if lowered not in seen:
            seen.add(lowered)
            tokens.append(token)

    return " OR ".join(tokens)


class PostgresLexicalSearcher:
    """Lexical retrieval combining PostgreSQL GIN FTS and exact-identifier matching."""

    def __init__(self, session: AsyncSession, *, ts_config: str = "english") -> None:
        self._session = session
        self._ts_config = ts_config

    async def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_ids: Sequence[UUID] | None = None,
        only_completed_documents: bool = True,
        filters: RetrievalFilters | None = None,
        owner_id: str | None = None,
    ) -> list[LexicalSearchHit]:
        """Search chunks using PostgreSQL FTS plus exact-identifier boosts."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        cleaned = query.strip()
        if not cleaned:
            return []

        or_query_text = build_websearch_or_query(cleaned)
        identifiers = extract_exact_identifiers(cleaned)
        if not or_query_text and not identifiers:
            return []

        match_clauses = []
        fts_rank_expr = literal(0.0)

        if or_query_text:
            or_tsquery = func.websearch_to_tsquery(self._ts_config, or_query_text)
            strict_tsquery = func.websearch_to_tsquery(self._ts_config, cleaned)
            match_clauses.append(DocumentChunk.search_vector.op("@@")(or_tsquery))
            fts_rank_expr = func.ts_rank_cd(DocumentChunk.search_vector, or_tsquery) + (
                func.ts_rank_cd(DocumentChunk.search_vector, strict_tsquery) * 2.0
            )

        exact_bonus_expr = literal(0.0)
        for ident in identifiers:
            pattern = f"%{escape_like_pattern(ident)}%"
            ilike_cond = DocumentChunk.content.ilike(pattern, escape="\\")
            exact_cond = DocumentChunk.content.like(pattern, escape="\\")
            match_clauses.append(ilike_cond)
            # Exact case-sensitive identifier matches score higher than case-insensitive.
            exact_bonus_expr = exact_bonus_expr + case(
                (exact_cond, 2.0),
                (ilike_cond, 1.0),
                else_=0.0,
            )

        # Section/title boost gives modest credit when query matches extracted headings.
        section_boost_expr = literal(0.0)
        if or_query_text:
            or_tsquery_meta = func.websearch_to_tsquery(self._ts_config, or_query_text)
            section_match = func.to_tsvector(
                self._ts_config,
                func.coalesce(DocumentChunk.section_title, ""),
            ).op("@@")(or_tsquery_meta)
            title_match = func.to_tsvector(
                self._ts_config,
                func.coalesce(Document.title, ""),
            ).op("@@")(or_tsquery_meta)
            section_boost_expr = case((section_match, 0.35), else_=0.0) + case(
                (title_match, 0.15), else_=0.0
            )

        total_score_expr = (
            cast(fts_rank_expr, Float) + exact_bonus_expr + section_boost_expr
        ).label("lexical_score")

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.content,
                DocumentChunk.page_number,
                DocumentChunk.chunk_index,
                DocumentChunk.token_count,
                DocumentChunk.section_title,
                DocumentChunk.section_level,
                total_score_expr,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(or_(*match_clauses))
            .order_by(
                total_score_expr.desc(),
                DocumentChunk.document_id.asc(),
                DocumentChunk.chunk_index.asc(),
            )
            .limit(top_k)
        )

        if only_completed_documents:
            stmt = stmt.where(Document.status == DocumentStatus.COMPLETED.value)

        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(list(document_ids)))

        if owner_id is not None:
            stmt = stmt.where(Document.owner_id == owner_id)

        if filters is not None and not filters.is_empty:
            if filters.categories:
                stmt = stmt.where(func.lower(Document.category).in_(list(filters.categories)))
            if filters.source_formats:
                stmt = stmt.where(
                    func.lower(Document.source_format).in_(list(filters.source_formats))
                )
            if filters.languages:
                stmt = stmt.where(func.lower(Document.language).in_(list(filters.languages)))
            if filters.section_query:
                escaped_sec = f"%{escape_like_pattern(filters.section_query)}%"
                stmt = stmt.where(DocumentChunk.section_title.ilike(escaped_sec, escape="\\"))

        rows = (await self._session.execute(stmt)).all()
        hits: list[LexicalSearchHit] = []
        for rank, row in enumerate(rows, start=1):
            content_lower = row.content.lower()
            matched = tuple(ident for ident in identifiers if ident.lower() in content_lower)
            # Exclude rows whose FTS query parsed to empty and matched no identifiers.
            if float(row.lexical_score) <= 0.0 and not matched:
                continue
            hits.append(
                LexicalSearchHit(
                    chunk_id=row.id,
                    document_id=row.document_id,
                    filename=row.filename,
                    content=row.content,
                    page_number=row.page_number,
                    chunk_index=row.chunk_index,
                    token_count=row.token_count,
                    score=float(row.lexical_score),
                    rank=rank,
                    matched_identifiers=matched,
                    section_title=row.section_title,
                    section_level=row.section_level,
                )
            )

        # Re-number ranks densely if zero-score stopword-only rows were filtered.
        if len(hits) != len(rows):
            hits = [
                LexicalSearchHit(
                    chunk_id=h.chunk_id,
                    document_id=h.document_id,
                    filename=h.filename,
                    content=h.content,
                    page_number=h.page_number,
                    chunk_index=h.chunk_index,
                    token_count=h.token_count,
                    score=h.score,
                    rank=idx,
                    matched_identifiers=h.matched_identifiers,
                    section_title=h.section_title,
                    section_level=h.section_level,
                )
                for idx, h in enumerate(hits, start=1)
            ]

        return hits
