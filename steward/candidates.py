"""Pure Python lexical/BM25-style top-K candidate matcher for Identity Auditing."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence

if __package__ and "." in __package__:
    from ..store.models import ExtractedProposition, GraphNode
else:
    from store.models import ExtractedProposition, GraphNode

from .models import CandidateMatch

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "of",
        "to",
        "in",
        "on",
        "for",
        "and",
        "or",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "by",
        "as",
        "with",
        "from",
        "at",
        "their",
        "not",
        "but",
        "when",
        "if",
        "can",
        "which",
        "into",
        "than",
        "then",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [
        tok for tok in _TOKEN_RE.findall(text.casefold()) if len(tok) >= 2 and tok not in _STOPWORDS
    ]


def _normalize_phrase(text: str) -> str:
    return " ".join(_TOKEN_RE.findall(text.casefold()))


def prepare_auditor_candidates(
    existing_nodes: Sequence[GraphNode],
    findings: Sequence[ExtractedProposition],
    *,
    top_k: int = 5,
) -> dict[str, list[CandidateMatch]]:
    """Rank up to top_k existing graph nodes per finding; returns [] when zero tokens overlap."""
    if not existing_nodes or not findings or top_k <= 0:
        return {prop.id: [] for prop in findings}

    n_docs = len(existing_nodes)
    doc_freq: Counter[str] = Counter()
    indexed_nodes: list[
        tuple[GraphNode, Counter[str], Counter[str], Counter[str], str, frozenset[str]]
    ] = []

    for node in existing_nodes:
        name_tokens = Counter(_tokenize(node.name))
        alias_tokens = Counter(_tokenize(" ".join(node.aliases)))
        stmt_tokens = Counter(_tokenize(node.statement))
        all_terms = set(name_tokens) | set(alias_tokens) | set(stmt_tokens)
        for term in all_terms:
            doc_freq[term] += 1
        norm_name = _normalize_phrase(node.name)
        norm_aliases = frozenset(_normalize_phrase(a) for a in node.aliases if _normalize_phrase(a))
        indexed_nodes.append(
            (node, name_tokens, alias_tokens, stmt_tokens, norm_name, norm_aliases)
        )

    idf = {
        term: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0) + 0.5
        for term, df in doc_freq.items()
    }

    results: dict[str, list[CandidateMatch]] = {}
    for prop in findings:
        query_tokens = set(_tokenize(" ".join((prop.name, prop.statement, *prop.aliases))))
        prop_norm_name = _normalize_phrase(prop.name)
        prop_norm_aliases = {_normalize_phrase(a) for a in prop.aliases if _normalize_phrase(a)}
        if prop_norm_name:
            prop_norm_aliases.add(prop_norm_name)

        if not query_tokens and not prop_norm_aliases:
            results[prop.id] = []
            continue

        scored: list[CandidateMatch] = []
        for node, name_tf, alias_tf, stmt_tf, norm_name, norm_aliases in indexed_nodes:
            score = 0.0
            if prop_norm_name and (prop_norm_name == norm_name or prop_norm_name in norm_aliases):
                score += 100.0
            elif prop_norm_aliases and (
                norm_name in prop_norm_aliases or bool(prop_norm_aliases & norm_aliases)
            ):
                score += 80.0

            for term in query_tokens:
                term_idf = idf.get(term, 0.0)
                if term_idf <= 0.0:
                    continue
                if term in name_tf:
                    score += 3.0 * term_idf
                if term in alias_tf:
                    score += 2.5 * term_idf
                if term in stmt_tf:
                    score += 1.5 * term_idf

            if score > 0.0:
                scored.append(
                    CandidateMatch(
                        node_id=node.id,
                        score=score,
                        name=node.name,
                        statement=node.statement,
                        aliases=node.aliases,
                    )
                )

        scored.sort(key=lambda item: (-item.score, item.node_id))
        results[prop.id] = scored[:top_k]

    return results


def has_any_candidates(candidate_map: Mapping[str, Sequence[CandidateMatch]]) -> bool:
    """Return True if at least one finding has >= 1 overlapping candidate."""
    return any(bool(matches) for matches in candidate_map.values())
