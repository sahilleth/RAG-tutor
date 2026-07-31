import re
from dataclasses import dataclass

from langchain_core.documents import Document


_PAGE_REF_PATTERN = re.compile(
    r"(?:\bp\.?\s*|page\s+)(\d{1,4})\b",
    re.IGNORECASE,
)
_SOURCES_LINE_PATTERN = re.compile(
    r"(?im)^\s*sources?\s*:\s*(.+)$",
)


@dataclass
class CitationValidation:
    grounded: bool
    cited_pages: list[int]
    valid_pages: list[int]
    invalid_pages: list[int]
    available_pages: list[int]


def _available_pages(documents: list[Document]) -> set[int]:
    pages: set[int] = set()

    for document in documents:
        page = (document.metadata or {}).get("page")
        if isinstance(page, int):
            pages.add(page + 1)

    return pages


def extract_cited_pages(answer: str) -> list[int]:
    if not answer.strip():
        return []

    cited: list[int] = []
    sources_match = _SOURCES_LINE_PATTERN.search(answer)

    if sources_match:
        cited.extend(int(match) for match in _PAGE_REF_PATTERN.findall(sources_match.group(1)))
    else:
        cited.extend(int(match) for match in _PAGE_REF_PATTERN.findall(answer))

    deduped: list[int] = []
    for page in cited:
        if page not in deduped:
            deduped.append(page)

    return deduped


def validate_answer_citations(
    answer: str,
    documents: list[Document],
) -> CitationValidation:
    available = sorted(_available_pages(documents))
    available_set = set(available)
    cited_pages = extract_cited_pages(answer)
    valid_pages = [page for page in cited_pages if page in available_set]
    invalid_pages = [page for page in cited_pages if page not in available_set]

    if not cited_pages:
        grounded = True
    else:
        grounded = len(invalid_pages) == 0 and len(valid_pages) > 0

    return CitationValidation(
        grounded=grounded,
        cited_pages=cited_pages,
        valid_pages=valid_pages,
        invalid_pages=invalid_pages,
        available_pages=available,
    )


def apply_citation_grounding(
    answer: str,
    documents: list[Document],
) -> tuple[str, CitationValidation]:
    validation = validate_answer_citations(answer, documents)

    if not validation.invalid_pages:
        return answer, validation

    cleaned_lines = []
    for line in answer.splitlines():
        if _SOURCES_LINE_PATTERN.match(line):
            continue
        cleaned_lines.append(line)

    cleaned_answer = "\n".join(cleaned_lines).rstrip()
    invalid_label = ", ".join(f"p. {page}" for page in validation.invalid_pages)
    valid_label = ", ".join(f"p. {page}" for page in validation.valid_pages)

    if valid_label:
        cleaned_answer += f"\n\nSources: {valid_label}"
    else:
        cleaned_answer += "\n\nSources: (verified pages unavailable)"

    cleaned_answer += (
        f"\n\n_Note: Removed unverified page reference(s): {invalid_label}._"
    )

    return cleaned_answer, validation
