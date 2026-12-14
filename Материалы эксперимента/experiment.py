"""Учебное сравнение трех методов поиска. Запуск: python experiment.py"""

from collections import Counter
import json
from math import log, log2, sqrt
from pathlib import Path
import re
from statistics import mean


ROOT = Path(__file__).resolve().parent
K1, B, RRF_C, CUTOFF = 1.2, 0.75, 60, 5
TOKEN_PATTERN = re.compile(r"[a-zа-я0-9]+(?:-[a-zа-я0-9]+)*")


def load_file(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def tokenize(text):
    return TOKEN_PATTERN.findall(text.lower().replace("ё", "е"))


def make_patterns(vocabulary):
    patterns = []
    for concept, variants in vocabulary.items():
        for variant in variants:
            patterns.append((variant.split(), concept))
    # Многословный термин поглощает входящие в него однословные термины.
    return sorted(patterns, key=lambda item: -len(item[0]))


def matches(token, pattern):
    return token.startswith(pattern[:-1]) if pattern.endswith("*") else token == pattern


def concepts(tokens, patterns):
    found = set()
    pos = 0
    while pos < len(tokens):
        for phrase, concept in patterns:
            chunk = tokens[pos:pos + len(phrase)]
            if len(chunk) == len(phrase) and all(matches(t, p) for t, p in zip(chunk, phrase)):
                found.add(concept)
                pos += len(phrase)
                break
        else:
            pos += 1
    return found


def ranked(scores):
    return sorted((key for key in scores if scores[key] > 0), key=lambda key: (-scores[key], key))


def lexical_ranking(query, counts, lengths, df):
    n = len(counts)
    avglen = mean(lengths.values())
    scores = {}
    for key, freq in counts.items():
        norm = K1 * (1 - B + B * lengths[key] / avglen)
        value = 0.0
        for term in sorted(set(query)):
            if term in freq:
                idf = log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
                value += idf * freq[term] * (K1 + 1) / (freq[term] + norm)
        scores[key] = value
    return ranked(scores)


def concept_ranking(query, document_concepts):
    if not query:
        return []
    scores = {key: len(query & feats) / sqrt(len(query) * len(feats))
              for key, feats in document_concepts.items() if feats}
    return ranked(scores)


def fuse(rankings):
    scores = Counter()
    for ranking in rankings:
        for position, key in enumerate(ranking, start=1):
            scores[key] += 1 / (RRF_C + position)
    return ranked(scores)


def metrics(ranking, relevant):
    hits = [i for i, key in enumerate(ranking[:CUTOFF], start=1) if key in relevant]
    best = sum(1 / log2(1 + i) for i in range(1, min(CUTOFF, len(relevant)) + 1))
    return {"nDCG@5": sum(1 / log2(1 + i) for i in hits) / best,
            "MRR@5": 1 / hits[0] if hits else 0.0,
            "Recall@5": len(hits) / len(relevant)}


def main():
    corpus = load_file("corpus.json")
    queries = load_file("queries.json")
    vocab = load_file("vocabulary.json")
    patterns = make_patterns(vocab)
    documents = {item["id"]: tokenize(item["title"] + " " + item["text"]) for item in corpus}
    counts = {key: Counter(tokens) for key, tokens in documents.items()}
    lengths = {key: len(tokens) for key, tokens in documents.items()}
    df = Counter(term for freq in counts.values() for term in freq)
    feats = {key: concepts(tokens, patterns) for key, tokens in documents.items()}
    assert len(documents) == len(corpus)
    assert len({q["id"] for q in queries}) == len(queries)
    rows = []
    for q in queries:
        relevant = set(q["relevant"])
        assert relevant and relevant.issubset(documents)
        tokens = tokenize(q["text"])
        lexical = lexical_ranking(tokens, counts, lengths, df)
        query_concepts = concepts(tokens, patterns)
        semantic = concept_ranking(query_concepts, feats)
        rankings = {"BM25": lexical, "Concept": semantic, "RRF": fuse([lexical, semantic])}
        rows.append({"id": q["id"], "kind": q["kind"], "concepts": sorted(query_concepts),
                     "rankings": rankings,
                     "metrics": {key: metrics(result, relevant) for key, result in rankings.items()}})

    summary = {}
    for group in ["Все"] + list(dict.fromkeys(q["kind"] for q in queries)):
        sample = [r for r in rows if group == "Все" or r["kind"] == group]
        summary[group] = {}
        for model in ("BM25", "Concept", "RRF"):
            summary[group][model] = {
                metric: round(mean(r["metrics"][model][metric] for r in sample), 6)
                for metric in ("nDCG@5", "MRR@5", "Recall@5")}
    report = {"documents": len(documents), "queries": len(queries), "concept_count": len(vocab),
              "k1": K1, "b": B, "rrf_c": RRF_C, "cutoff": CUTOFF,
              "summary": summary, "queries_detailed": rows}
    (ROOT / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    print("results.json")


if __name__ == "__main__":
    main()
