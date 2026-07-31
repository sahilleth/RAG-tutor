from typing import List, Optional

from pydantic import BaseModel, Field


class ChatHistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: List[ChatHistoryMessage] = Field(default_factory=list)
    source_file: Optional[str] = None
    namespace: Optional[str] = None
    debug: bool = False


class SourceCitation(BaseModel):
    label: str
    source_file: Optional[str] = None
    page: Optional[int] = None
    score: Optional[float] = None
    preview: Optional[str] = None


class RetrievalDebugChunk(BaseModel):
    source: Optional[str] = None
    page: Optional[int] = None
    score: Optional[float] = None
    preview: str = ""


class RetrievalDebug(BaseModel):
    queries: List[str] = Field(default_factory=list)
    candidate_count: int = 0
    selected_count: int = 0
    chunks: List[RetrievalDebugChunk] = Field(default_factory=list)


class CitationValidationResult(BaseModel):
    grounded: bool
    cited_pages: List[int] = Field(default_factory=list)
    valid_pages: List[int] = Field(default_factory=list)
    invalid_pages: List[int] = Field(default_factory=list)
    available_pages: List[int] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    citations: List[SourceCitation] = Field(default_factory=list)
    debug: Optional[RetrievalDebug] = None
    citation_validation: Optional[CitationValidationResult] = None
