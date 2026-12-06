"""Semantic text chunking for a small RAG ingestion pipeline.

The chunker embeds sentences, finds topic shifts from adjacent-sentence
semantic distance, and then applies a maximum-size constraint with overlap.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from .config import DEFAULT_MODEL

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
_QWEN_CACHE: dict[str, tuple[object, object, str]] = {}


@dataclass
class Chunk:
    chunk_id: int
    text: str
    source: str
    start_sentence: int
    end_sentence: int
    sentence_indexes: list[int]


def split_sentences(text: str) -> list[str]:
    """Split Chinese and English prose while keeping each sentence intact."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    paragraphs = [paragraph.strip() for paragraph in re.split(r"\n\s*\n+", normalized) if paragraph.strip()]
    sentences: list[str] = []
    for paragraph in paragraphs:
        parts = re.findall(r".+?(?:[。！？!?；;，,]|\n|$)", paragraph, flags=re.S)
        sentences.extend(part.strip() for part in parts if part.strip())
    return sentences


def cosine_distance(first: Iterable[float], second: Iterable[float]) -> float:
    """Return cosine distance without requiring a second numerical library."""
    first_values = list(first)
    second_values = list(second)
    first_norm = sum(value * value for value in first_values) ** 0.5
    second_norm = sum(value * value for value in second_values) ** 0.5
    if not first_norm or not second_norm:
        return 1.0
    similarity = sum(a * b for a, b in zip(first_values, second_values)) / (first_norm * second_norm)
    return 1.0 - similarity


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def semantic_boundaries(embeddings: list[list[float]], breakpoint_percentile: float) -> set[int]:
    """Return sentence indexes that should start a new semantic section."""
    distances = [
        cosine_distance(embeddings[index - 1], embeddings[index])
        for index in range(1, len(embeddings))
    ]
    if not distances:
        return set()
    threshold = percentile(distances, breakpoint_percentile)
    return {index for index, distance in enumerate(distances, start=1) if distance >= threshold}


def semantic_groups(embeddings: list[list[float]], similarity_threshold: float) -> list[list[int]]:
    """Group all semantically similar sentences, including non-adjacent ones."""
    if not 0 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between 0 and 1")

    groups: list[list[int]] = []
    for index, embedding in enumerate(embeddings):
        matching_group = None
        for group_index, group in enumerate(groups):
            group_embedding = [
                sum(embeddings[item][dimension] for item in group) / len(group)
                for dimension in range(len(embedding))
            ]
            similarity = 1.0 - cosine_distance(embedding, group_embedding)
            if similarity >= similarity_threshold:
                matching_group = group_index
                break
        if matching_group is None:
            groups.append([index])
        else:
            groups[matching_group].append(index)

    def group_score(group: list[int]) -> float:
        if len(group) < 2:
            return -1.0
        scores = [
            1.0 - cosine_distance(embeddings[first], embeddings[second])
            for position, first in enumerate(group)
            for second in group[position + 1:]
        ]
        return sum(scores) / len(scores)

    return sorted(groups, key=lambda group: (group_score(group), -min(group)), reverse=True)


def print_similarity_report(
    sentences: list[str],
    embeddings: list[list[float]],
    similarity_threshold: float,
) -> None:
    """Print pairwise similarities and the threshold used for grouping."""
    print(f"语义归组阈值：{similarity_threshold:.3f}")
    for first in range(len(sentences)):
        for second in range(first + 1, len(sentences)):
            similarity = 1.0 - cosine_distance(embeddings[first], embeddings[second])
            print(
                f"[{first}] {sentences[first]} <-> [{second}] {sentences[second]} "
                f"相似度：{similarity:.3f}"
            )


def build_chunks(
    sentences: list[str],
    embeddings: list[list[float]],
    source: str,
    max_chars: int = 1200,
    overlap_sentences: int = 0,
    breakpoint_percentile: float = 0.6,
    group_similarity: float = 0.6,
) -> list[Chunk]:
    if len(sentences) != len(embeddings):
        raise ValueError("sentences and embeddings must have the same length")
    if max_chars < 1 or overlap_sentences < 0:
        raise ValueError("max_chars must be positive and overlap_sentences cannot be negative")

    groups = semantic_groups(embeddings, group_similarity)
    chunks: list[Chunk] = []
    for group in groups:
        ordered_indexes = sorted(group)
        text = "".join(sentences[index] for index in ordered_indexes).strip()
        if len(text) > max_chars:
            raise ValueError(
                f"语义组 {ordered_indexes} 长度为 {len(text)}，超过 max_chars={max_chars}；"
                "请提高 max_chars 或降低 group_similarity。"
            )
        chunks.append(Chunk(
            chunk_id=len(chunks),
            text=text,
            source=source,
            start_sentence=min(ordered_indexes),
            end_sentence=max(ordered_indexes),
            sentence_indexes=ordered_indexes,
        ))
    return chunks


def semantic_chunk_text(
    text: str,
    source: str = "unknown",
    model_name: str = DEFAULT_MODEL,
    max_chars: int = 1200,
    overlap_sentences: int = 0,
    breakpoint_percentile: float = 0.6,
    group_similarity: float = 0.6,
    show_similarities: bool = False,
) -> list[Chunk]:
    """Create semantic chunks with Qwen3 or a SentenceTransformer model."""
    sentences = split_sentences(text)
    if not sentences:
        return []

    if "Qwen3-Embedding" in model_name:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Qwen3 需要安装 torch 和 transformers：python -m pip install torch transformers"
            ) from exc

        model_path = Path(model_name)
        if not model_path.is_dir():
            raise FileNotFoundError(
                f"本地 Qwen3 模型目录不存在：{model_path}\n"
                f"请确认模型已下载到该目录，或使用 --model 指定正确的本地目录。"
            )

        cached_model = _QWEN_CACHE.get(model_name)
        if cached_model is None:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                padding_side="left",
                local_files_only=True,
            )
            model = AutoModel.from_pretrained(model_name, local_files_only=True)
            model.eval()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model.to(device)
            _QWEN_CACHE[model_name] = (tokenizer, model, device)
        else:
            tokenizer, model, device = cached_model
        encoded = tokenizer(
            sentences,
            padding=True,
            truncation=True,
            max_length=8192,
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            hidden_states = model(**encoded).last_hidden_state
            embeddings_tensor = hidden_states[:, -1]
            embeddings_tensor = torch.nn.functional.normalize(embeddings_tensor, p=2, dim=1)
        embeddings = embeddings_tensor.cpu().tolist()
    else:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "请先安装 sentence-transformers：python -m pip install sentence-transformers"
            ) from exc
        model = SentenceTransformer(model_name)
        embeddings = model.encode(sentences, normalize_embeddings=True).tolist()

    if show_similarities:
        print_similarity_report(sentences, embeddings, group_similarity)

    return build_chunks(
        sentences,
        embeddings,
        source=source,
        max_chars=max_chars,
        overlap_sentences=overlap_sentences,
        breakpoint_percentile=breakpoint_percentile,
        group_similarity=group_similarity,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="按语义切分文本并输出 JSON chunks")
    parser.add_argument("file", type=Path, help="输入 UTF-8 文本文件")
    parser.add_argument("--output", type=Path, default=Path("chunks.json"), help="输出 JSON 文件")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="本地向量模型目录")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--overlap-sentences", type=int, default=0)
    parser.add_argument("--breakpoint-percentile", type=float, default=0.6)
    parser.add_argument("--group-similarity", type=float, default=0.6, help="非相邻句子归组的最低余弦相似度")
    parser.add_argument("--show-similarities", action="store_true", help="打印句子两两相似度")
    args = parser.parse_args()

    text = args.file.read_text(encoding="utf-8")
    chunks = semantic_chunk_text(
        text,
        source=str(args.file),
        model_name=args.model,
        max_chars=args.max_chars,
        overlap_sentences=args.overlap_sentences,
        breakpoint_percentile=args.breakpoint_percentile,
        group_similarity=args.group_similarity,
        show_similarities=args.show_similarities,
    )
    args.output.write_text(
        json.dumps([asdict(chunk) for chunk in chunks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已生成 {len(chunks)} 个 chunks：{args.output}")


if __name__ == "__main__":
    main()
