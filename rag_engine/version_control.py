"""
文档版本控制模块：管理文档版本、支持增量更新。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class DocumentVersion:
    """文档版本信息"""
    document_id: str
    version: int
    file_path: str
    file_hash: str
    created_at: str
    vector_count: int
    status: str = "active"  # "active", "deleted", "archived"


class VersionManager:
    """版本管理器：维护文档版本历史"""

    def __init__(self, version_db_path: Path) -> None:
        self.version_db_path = version_db_path
        self.version_db_path.parent.mkdir(parents=True, exist_ok=True)
        self._versions: Dict[str, List[DocumentVersion]] = {}
        self._load_versions()

    def _load_versions(self) -> None:
        """从文件加载版本信息"""
        if not self.version_db_path.exists():
            return

        try:
            with self.version_db_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                for doc_id, versions_data in data.items():
                    self._versions[doc_id] = [
                        DocumentVersion(**v) for v in versions_data
                    ]
        except Exception:
            # 如果文件损坏，重新开始
            self._versions = {}

    def _save_versions(self) -> None:
        """保存版本信息到文件"""
        data = {
            doc_id: [asdict(v) for v in versions]
            for doc_id, versions in self._versions.items()
        }
        with self.version_db_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def get_latest_version(self, document_id: str) -> Optional[DocumentVersion]:
        """获取文档的最新版本"""
        versions = self._versions.get(document_id, [])
        if not versions:
            return None
        # 返回版本号最大的活跃版本
        active_versions = [v for v in versions if v.status == "active"]
        if not active_versions:
            return None
        return max(active_versions, key=lambda v: v.version)

    def get_version(self, document_id: str, version: Optional[int] = None) -> Optional[DocumentVersion]:
        """获取指定版本的文档信息"""
        versions = self._versions.get(document_id, [])
        if not versions:
            return None

        if version is None:
            return self.get_latest_version(document_id)

        for v in versions:
            if v.version == version:
                return v
        return None

    def add_version(
        self,
        document_id: str,
        file_path: str,
        file_hash: str,
        vector_count: int,
        version: Optional[int] = None,
    ) -> DocumentVersion:
        """添加新版本"""
        if document_id not in self._versions:
            self._versions[document_id] = []

        # 如果没有指定版本号，自动递增
        if version is None:
            existing_versions = self._versions[document_id]
            if existing_versions:
                version = max(v.version for v in existing_versions) + 1
            else:
                version = 1

        new_version = DocumentVersion(
            document_id=document_id,
            version=version,
            file_path=file_path,
            file_hash=file_hash,
            created_at=datetime.utcnow().isoformat(),
            vector_count=vector_count,
            status="active",
        )

        self._versions[document_id].append(new_version)
        self._save_versions()
        return new_version

    def soft_delete(self, document_id: str, version: Optional[int] = None) -> bool:
        """软删除文档（标记为deleted）"""
        if version is None:
            # 删除所有版本
            versions = self._versions.get(document_id, [])
            for v in versions:
                v.status = "deleted"
        else:
            # 删除指定版本
            versions = self._versions.get(document_id, [])
            for v in versions:
                if v.version == version:
                    v.status = "deleted"
                    break
            else:
                return False

        self._save_versions()
        return True

    def list_versions(self, document_id: str) -> List[DocumentVersion]:
        """列出文档的所有版本"""
        return self._versions.get(document_id, []).copy()

    def list_all_documents(self) -> List[str]:
        """列出所有文档ID"""
        return list(self._versions.keys())

