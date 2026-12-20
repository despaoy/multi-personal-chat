"""
Cross-Encoder重排模块 - 优化版
基于BGE-Reranker模型的文档精排模块，作为RAG检索的第二阶段，
对粗排召回的候选文档进行精确的相关性打分和排序。
改进：分数归一化、模型预热、批量优化、GPU显存管理、
默认离线加载（本地模型目录优先，未显式开启下载时不联网）、输入候选保护
"""

import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, RLock
from typing import Any

import torch

from infra.environment import read_bool

logger = logging.getLogger(__name__)

_BACKEND_DIR = Path(__file__).parent


@dataclass
class RerankConfig:
    model_name: str = field(default_factory=lambda: os.getenv("RERANKER_MODEL_PATH", str(_BACKEND_DIR / "bge-reranker-base")))
    device: str = field(default_factory=lambda: os.getenv("RERANKER_DEVICE", "").strip() or "auto")
    batch_size: int = 8
    max_length: int = 512
    warmup_on_init: bool = False
    score_normalize: bool = True
    # 默认离线：仅当显式设置 RERANKER_ALLOW_DOWNLOAD=true 时才允许联网下载
    allow_download: bool = field(default_factory=lambda: read_bool(os.environ, "RERANKER_ALLOW_DOWNLOAD"))

    def __post_init__(self):
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError(f"RerankConfig.batch_size 必须为正整数，当前值: {self.batch_size!r}")
        if isinstance(self.max_length, bool) or not isinstance(self.max_length, int) or self.max_length < 1:
            raise ValueError(f"RerankConfig.max_length 必须为正整数，当前值: {self.max_length!r}")


class CrossEncoderReranker:
    """Cross-Encoder重排器，使用BGE-Reranker-Base模型对候选文档进行精细化相关性评分。

    支持模型预热、显式设备选择（auto 按可用性选择 GPU/CPU）、分数归一化。
    默认离线加载本地模型目录；加载或推理失败直接抛出异常。
    """

    def __init__(self, config: RerankConfig | None = None):
        """初始化重排器。

        Args:
            config: 重排配置，默认使用RerankConfig()
        """
        self.config = config or RerankConfig()
        self.device = self.config.device
        self.tokenizer = None
        self.model = None
        self._load_lock = RLock()

        if self.device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        elif torch.device(self.device).type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Configured CUDA reranker device is unavailable; provide the device or explicitly select cpu")

        logger.info("Cross-Encoder device: %s", self.device)

    def _load_model(self) -> None:
        with self._load_lock:
            if self.model is not None:
                return
            logger.info(
                "正在加载Cross-Encoder模型: %s (允许联网下载=%s)", self.config.model_name, self.config.allow_download
            )

            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            start_time = time.time()

            # 默认离线加载：local_files_only=True保证不会静默联网下载
            load_kwargs: dict[str, Any] = {"local_files_only": not self.config.allow_download}
            if self.device != "cpu":
                # CPU路径不使用CUDA专属dtype
                load_kwargs["torch_dtype"] = torch.float16

            tokenizer = AutoTokenizer.from_pretrained(self.config.model_name, **load_kwargs)
            model = AutoModelForSequenceClassification.from_pretrained(self.config.model_name, **load_kwargs)

            model.to(self.device)
            model.eval()

            for param in model.parameters():
                param.requires_grad = False

            load_time = time.time() - start_time

            model_size = sum(p.numel() for p in model.parameters())
            model_mem = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
            logger.info(
                "Cross-Encoder模型加载完成: 参数量=%s, 模型大小=%.1fMB, 设备=%s, 加载时间=%.2fs",
                format(model_size, ","), model_mem, self.device, load_time,
            )

            if self.config.warmup_on_init:
                logger.info("Cross-Encoder模型预热中...")
                dummy_input = tokenizer(
                    "预热查询",
                    "预热文档内容",
                    truncation=True,
                    padding=True,
                    max_length=self.config.max_length,
                    return_tensors="pt",
                ).to(self.device)

                with torch.no_grad():
                    _ = model(**dummy_input)

                if self.device != "cpu":
                    torch.cuda.empty_cache()

                logger.info("Cross-Encoder模型预热完成")
            self.tokenizer, self.model = tokenizer, model

    def _normalize_scores(self, scores: list[float]) -> list[float]:
        if not scores or not self.config.score_normalize:
            return scores

        import numpy as np

        scores_arr = np.array(scores)

        min_s = scores_arr.min()
        max_s = scores_arr.max()
        score_range = max_s - min_s

        if score_range < 1e-6:
            return [1.0 if s > 0 else 0.0 for s in scores]

        normalized = (scores_arr - min_s) / score_range
        return normalized.tolist()

    def rerank(
        self, query: str, candidates: list[dict], top_k: int = 5, *,
        group_cpu_batches: bool = False, cancelled: Event | None = None,
    ) -> list[dict]:
        """对候选文档列表进行Cross-Encoder精确相关性重排。

        将查询与每个候选文档配对输入模型打分，支持批量推理以提升效率。
        默认离线加载本地模型目录，加载或推理失败直接抛出异常。

        不修改调用方传入的candidate字典：返回复制后的候选副本，
        并在副本上附加rerank_score与rerank_normalized_score字段。
        空候选直接返回；非空候选必须具有有效文本，并全部获得模型分数。

        Args:
            query: 用户查询文本
            candidates: 候选文档列表，每个文档需包含content字段
            top_k: 返回的文档数量，必须为正整数
            group_cpu_batches: 在 CPU 上将长度相近的文本按每批最多四条分组，减少填充
            cancelled: 等待方已退出时停止后续批次，不返回部分分数

        Returns:
            按模型分数降序排列的前top_k个文档副本，
            每项额外包含rerank_score和rerank_normalized_score

        Raises:
            ValueError: top_k不是正整数时
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k 必须为正整数，当前值: {top_k!r}")

        if not candidates:
            return []
        candidate_texts = []
        for candidate in candidates:
            if not isinstance(candidate, dict) or not isinstance(candidate.get("content"), str) or not candidate["content"].strip():
                raise ValueError("CrossEncoder candidate content must be non-empty text")
            candidate_texts.append(candidate["content"])

        self._load_model()

        start_time = time.time()

        scores = [0.0] * len(candidates)
        batch_size = self.config.batch_size
        order = list(range(len(candidates)))
        if group_cpu_batches and self.device == "cpu":
            batch_size = min(batch_size, 4)
            order.sort(key=lambda index: len(candidate_texts[index]))

        for i in range(0, len(order), batch_size):
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Reranking cancelled")
            indices = order[i:i + batch_size]
            batch_texts = [candidate_texts[index] for index in indices]

            inputs = self.tokenizer(
                [query] * len(batch_texts),
                batch_texts,
                truncation=True,
                padding=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_scores = outputs.logits[:, 0].cpu().tolist()
            if len(batch_scores) != len(indices) or not all(math.isfinite(score) for score in batch_scores):
                raise RuntimeError("CrossEncoder returned incomplete or non-finite scores")
            # 同分时保持原始召回顺序，分组只影响模型计算。
            for index, score in zip(indices, batch_scores):
                scores[index] = score

            if self.device != "cpu" and i + batch_size < len(candidates):
                torch.cuda.empty_cache()

        normalized_scores = self._normalize_scores(scores)

        sorted_pairs = sorted(zip(candidates, scores, normalized_scores), key=lambda x: x[1], reverse=True)

        reranked = []
        for doc, raw_score, norm_score in sorted_pairs[:top_k]:
            # 复制候选字典，不原地修改调用方传入的原始数据
            doc_copy = dict(doc)
            doc_copy["rerank_score"] = raw_score
            doc_copy["rerank_normalized_score"] = norm_score
            reranked.append(doc_copy)

        process_time = time.time() - start_time
        logger.info("重排完成: %d -> %d 文档, 耗时=%.3fs", len(candidates), len(reranked), process_time)

        return reranked



_reranker_instance: CrossEncoderReranker | None = None
_reranker_instance_init_lock = RLock()


def get_reranker(config: RerankConfig | None = None) -> CrossEncoderReranker:
    """获取Cross-Encoder重排器全局单例。

    首次调用时自动初始化，后续调用返回同一实例。

    Args:
        config: 可选的配置，仅在首次初始化时生效

    Returns:
        CrossEncoderReranker: 全局唯一的重排器实例
    """
    global _reranker_instance
    with _reranker_instance_init_lock:
        if _reranker_instance is None:
            _reranker_instance = CrossEncoderReranker(config)
        return _reranker_instance


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    print("Cross-Encoder重排器测试（优化版）")
    print("=" * 60)

    test_query = "原神是什么类型的游戏？"
    test_candidates = [
        {"title": "游戏介绍", "content": "原神是一款开放世界动作角色扮演游戏，由米哈游开发。"},
        {"title": "游戏类型", "content": "原神属于ARPG类型，包含探索、战斗、解谜等元素。"},
        {"title": "角色系统", "content": "玩家可以收集和使用各种角色进行战斗。"},
        {"title": "开放世界", "content": "游戏拥有广阔的世界供玩家探索。"},
        {"title": "多人游戏", "content": "原神支持多人联机合作游戏。"},
    ]

    config = RerankConfig(model_name="./bge-reranker-base")
    reranker = CrossEncoderReranker(config)

    print(f"查询: {test_query}")
    print(f"候选文档数量: {len(test_candidates)}")
    print()

    reranked = reranker.rerank(test_query, test_candidates, top_k=3)

    print("重排结果（前3个）:")
    for i, doc in enumerate(reranked, 1):
        title = doc.get("title", "无标题")
        content = doc.get("content", "")[:100]
        raw_score = doc.get("rerank_score", 0)
        norm_score = doc.get("rerank_normalized_score", 0)
        print(f"{i}. {title}: raw={raw_score:.4f}, normalized={norm_score:.4f}")
        print(f"   {content}...")

    print("=" * 60)
    print("测试完成")
