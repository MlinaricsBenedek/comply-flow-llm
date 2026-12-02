import os
import re
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock

TokenOffsets = Callable[[str], Sequence[tuple[int, int]]]


@dataclass(frozen=True)
class DocumentChunk:
    document_name: str
    chunk_index: int
    text: str
    start_char: int
    end_char: int


class HuggingFaceTokenOffsets:
    """Lazily loads the embedding model's tokenizer and returns token character offsets."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name
        self._tokenizer = None
        self._lock = Lock()

    def __call__(self, text: str) -> list[tuple[int, int]]:
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    from transformers import AutoTokenizer

                    from app.config import hugging_face_token_options
                    from app.services.embedding_service import DEFAULT_EMBEDDING_MODEL

                    name = self.model_name or os.getenv(
                        "EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL
                    )
                    self._tokenizer = AutoTokenizer.from_pretrained(
                        name, **hugging_face_token_options()
                    )
        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            verbose=False,
        )
        return [tuple(offset) for offset in encoded["offset_mapping"]]


class DocumentChunker:
    """Splits documents into chunks of at most chunk_size tokens (embedding tokenizer).

    The default size leaves room for the "passage: " prefix and special tokens within
    the embedding model's 512-token limit.
    """

    _sentence_boundary = re.compile(r"[.!?][\"'»”’)]*(?:[ \t]+|\n+)")

    def __init__(
        self,
        chunk_size: int = 400,
        overlap: int = 60,
        token_offsets: TokenOffsets | None = None,
    ) -> None:
        if (
            not isinstance(chunk_size, int)
            or isinstance(chunk_size, bool)
            or chunk_size <= 0
        ):
            raise ValueError("chunk_size must be a positive integer.")
        if (
            not isinstance(overlap, int)
            or isinstance(overlap, bool)
            or overlap < 0
        ):
            raise ValueError("overlap must be a non-negative integer.")
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.overlap = overlap
        self._token_offsets = token_offsets or HuggingFaceTokenOffsets()

    def chunk_documents(
        self,
        documents: Mapping[str, str],
    ) -> dict[str, list[DocumentChunk]]:
        return {
            document_name: self.chunk_document(document_name, text)
            for document_name, text in documents.items()
        }

    def chunk_document(self, document_name: str, text: str) -> list[DocumentChunk]:
        if not text.strip():
            return []

        offsets = [(s, e) for s, e in self._token_offsets(text) if e > s]
        if not offsets:
            return []
        starts = [s for s, _ in offsets]
        token_count = len(offsets)

        chunks: list[DocumentChunk] = []
        start_token = 0
        while start_token < token_count:
            limit_token = min(start_token + self.chunk_size, token_count)
            start = starts[start_token]
            limit = offsets[limit_token - 1][1]
            end = limit
            if limit_token < token_count:
                end = self._find_chunk_end(text, start, limit)

            content_end = end
            while content_end > start and text[content_end - 1].isspace():
                content_end -= 1
            if start < content_end:
                chunks.append(
                    DocumentChunk(
                        document_name=document_name,
                        chunk_index=len(chunks),
                        text=text[start:content_end],
                        start_char=start,
                        end_char=content_end,
                    )
                )

            end_token = bisect_left(starts, end)
            if end_token >= token_count:
                break
            start_token = max(start_token + 1, end_token - self.overlap)

        return chunks

    def _find_chunk_end(self, text: str, start: int, limit: int) -> int:
        minimum = start + max(1, (limit - start) // 2)
        segment = text[start:limit]

        paragraph_end = segment.rfind("\n\n")
        if paragraph_end >= minimum - start:
            return start + paragraph_end + 2

        sentence_ends = [
            start + match.end()
            for match in self._sentence_boundary.finditer(segment)
            if start + match.end() >= minimum
        ]
        if sentence_ends:
            return sentence_ends[-1]

        if limit == len(text) or text[limit].isspace():
            return limit

        for separator in ("\n", " ", "\t"):
            separator_end = segment.rfind(separator)
            if separator_end >= minimum - start:
                return start + separator_end + len(separator)

        return limit


