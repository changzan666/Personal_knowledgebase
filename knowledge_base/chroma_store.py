"""ChromaDB storage for semantically chunked content."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import chromadb

from .config import DEFAULT_DB_PATH, DEFAULT_MODEL

DEFAULT_COLLECTION = "semantic_chunks"


class ChromaContentStore:
    """Embed and persist semantic content chunks in a local Chroma collection."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        model_path: str = DEFAULT_MODEL,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self.db_path = Path(db_path)
        self.model_path = model_path
        self.client = chromadb.PersistentClient(path=str(self.db_path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            configuration={"hnsw": {"space": "cosine"}},
        )
        self._tokenizer = None
        self._model = None
        self._device = None
        self._model_lock = threading.Lock()
        self._embed_lock = threading.Lock()

    def _load_model(self) -> None:
        if self._model is not None:
            return
        with self._model_lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModel, AutoTokenizer

            model_directory = Path(self.model_path)
            if not model_directory.is_dir():
                raise FileNotFoundError(
                    f"本地 embedding 模型目录不存在：{model_directory}"
                )

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                padding_side="left",
                local_files_only=True,
            )
            self._model = AutoModel.from_pretrained(
                self.model_path,
                local_files_only=True,
            )
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model.to(self._device)
            self._model.eval()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        import torch

        with self._embed_lock:
            self._load_model()
            all_embeddings = []
            for start in range(0, len(texts), 8):
                batch = texts[start:start + 8]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=2048,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self._device) for key, value in encoded.items()}
                with torch.no_grad():
                    hidden_states = self._model(**encoded).last_hidden_state
                    embeddings = hidden_states[:, -1]
                    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
                all_embeddings.extend(embeddings.cpu().tolist())
        return all_embeddings

    def search(self, text: str, n_results: int = 3, max_distance: float = 0.40) -> list[dict[str, Any]]:
        text = text.strip()
        if not text or self.collection.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[self.embed([text])[0]],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        matches = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            if distance <= max_distance:
                matches.append({
                    "content": document,
                    "metadata": metadata or {},
                    "distance": distance,
                })
        return matches

    def save_chunks(self, chunks: list[Any]) -> int:
        if not chunks:
            raise ValueError("没有可保存的内容分块")

        texts = [chunk.text.strip() for chunk in chunks]
        if any(not text for text in texts):
            raise ValueError("内容分块不能为空")
        embeddings = self.embed(texts)
        ids = []
        metadatas = []
        for chunk, text in zip(chunks, texts):
            record_key = json.dumps(
                {"source": chunk.source, "chunk_id": chunk.chunk_id, "text": text},
                ensure_ascii=False,
                sort_keys=True,
            )
            ids.append(hashlib.sha256(record_key.encode("utf-8")).hexdigest())
            metadatas.append({
                "source": chunk.source,
                "embedding_order": chunk.chunk_id,
                "start_sentence": chunk.start_sentence,
                "end_sentence": chunk.end_sentence,
            })
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        return len(chunks)

    def save_raw(self, content: str, source: str = "web-answer") -> int:
        content = content.strip()
        if not content:
            raise ValueError("内容不能为空")

        record_key = json.dumps(
            {"source": source, "text": content},
            ensure_ascii=False,
            sort_keys=True,
        )
        record_id = hashlib.sha256(record_key.encode("utf-8")).hexdigest()
        self.collection.upsert(
            ids=[record_id],
            embeddings=self.embed([content]),
            documents=[content],
            metadatas=[{
                "source": source,
                "embedding_order": 0,
                "start_sentence": 0,
                "end_sentence": 0,
            }],
        )
        return 1

    def save_paragraphs(self, paragraphs: list[str], source: str = "uploaded-file") -> int:
        cleaned_paragraphs = [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]
        if not cleaned_paragraphs:
            raise ValueError("没有可保存的段落")

        embeddings = self.embed(cleaned_paragraphs)
        ids = []
        metadatas = []
        for index, (paragraph, embedding) in enumerate(zip(cleaned_paragraphs, embeddings)):
            record_key = json.dumps(
                {"source": source, "paragraph": paragraph},
                ensure_ascii=False,
                sort_keys=True,
            )
            ids.append(hashlib.sha256(record_key.encode("utf-8")).hexdigest())
            metadatas.append({
                "source": source,
                "embedding_order": index,
                "start_sentence": 0,
                "end_sentence": 0,
            })
        self.collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=cleaned_paragraphs,
            metadatas=metadatas,
        )
        return len(cleaned_paragraphs)

    def delete_answer(self, record_id: str) -> None:
        if not record_id:
            raise ValueError("记录 ID 不能为空")
        self.collection.delete(ids=[record_id])

    def count(self) -> int:
        return self.collection.count()
