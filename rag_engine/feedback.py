"""
用户反馈模块：收集反馈、调整权重。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class UserFeedback:
    """用户反馈记录"""
    chunk_id: str
    document_id: str
    feedback_type: str  # "click", "like", "dislike", "rating"
    rating: Optional[int] = None  # 1-5，仅当feedback_type为"rating"时使用
    user_id: Optional[str] = None
    query: Optional[str] = None  # 关联的查询
    timestamp: str = ""
    metadata: Optional[Dict[str, Any]] = None


class FeedbackManager:
    """反馈管理器：收集和管理用户反馈"""

    def __init__(self, feedback_db_path: Path) -> None:
        self.feedback_db_path = feedback_db_path
        self.feedback_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._feedbacks: List[UserFeedback] = []
        self._load_feedbacks()

    def _load_feedbacks(self) -> None:
        """从文件加载反馈"""
        if not self.feedback_db_path.exists():
            return

        try:
            with self.feedback_db_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                self._feedbacks = [UserFeedback(**item) for item in data]
        except Exception:
            self._feedbacks = []

    def _save_feedbacks(self) -> None:
        """保存反馈到文件"""
        data = [asdict(f) for f in self._feedbacks]
        with self.feedback_db_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def add_feedback(
        self,
        chunk_id: str,
        document_id: str,
        feedback_type: str,
        rating: Optional[int] = None,
        user_id: Optional[str] = None,
        query: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UserFeedback:
        """添加反馈"""
        feedback = UserFeedback(
            chunk_id=chunk_id,
            document_id=document_id,
            feedback_type=feedback_type,
            rating=rating,
            user_id=user_id,
            query=query,
            timestamp=datetime.utcnow().isoformat(),
            metadata=metadata or {},
        )
        self._feedbacks.append(feedback)
        self._save_feedbacks()
        return feedback

    def get_document_weights(self) -> Dict[str, float]:
        """
        根据反馈计算文档权重。
        
        权重计算规则：
        - click: +0.1
        - like: +0.3
        - dislike: -0.2
        - rating: (rating - 3) * 0.2（3分为基准，1-2分负权重，4-5分正权重）
        """
        doc_scores: Dict[str, float] = {}

        for feedback in self._feedbacks:
            doc_id = feedback.document_id
            if doc_id not in doc_scores:
                doc_scores[doc_id] = 1.0  # 默认权重

            if feedback.feedback_type == "click":
                doc_scores[doc_id] += 0.1
            elif feedback.feedback_type == "like":
                doc_scores[doc_id] += 0.3
            elif feedback.feedback_type == "dislike":
                doc_scores[doc_id] -= 0.2
            elif feedback.feedback_type == "rating" and feedback.rating:
                # rating: 1-5，3为中性，计算偏移
                offset = (feedback.rating - 3) * 0.2
                doc_scores[doc_id] += offset

        # 确保权重在合理范围内（0.1 - 3.0）
        for doc_id in doc_scores:
            doc_scores[doc_id] = max(0.1, min(3.0, doc_scores[doc_id]))

        return doc_scores

    def get_chunk_feedback_count(self, chunk_id: str, feedback_type: Optional[str] = None) -> int:
        """获取chunk的反馈数量"""
        count = 0
        for feedback in self._feedbacks:
            if feedback.chunk_id == chunk_id:
                if feedback_type is None or feedback.feedback_type == feedback_type:
                    count += 1
        return count

    def get_document_feedback_summary(self, document_id: str) -> Dict[str, Any]:
        """获取文档的反馈摘要"""
        clicks = 0
        likes = 0
        dislikes = 0
        ratings: List[int] = []
        
        for feedback in self._feedbacks:
            if feedback.document_id == document_id:
                if feedback.feedback_type == "click":
                    clicks += 1
                elif feedback.feedback_type == "like":
                    likes += 1
                elif feedback.feedback_type == "dislike":
                    dislikes += 1
                elif feedback.feedback_type == "rating" and feedback.rating:
                    ratings.append(feedback.rating)
        
        avg_rating = sum(ratings) / len(ratings) if ratings else None
        
        return {
            "document_id": document_id,
            "clicks": clicks,
            "likes": likes,
            "dislikes": dislikes,
            "rating_count": len(ratings),
            "average_rating": round(avg_rating, 2) if avg_rating else None,
            "total_feedback": clicks + likes + dislikes + len(ratings),
        }

