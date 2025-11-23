"""
Google Custom Search API 封装模块，支持结果缓存。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError
except ImportError:
    build = None
    HttpError = Exception


@dataclass
class GoogleSearchResult:
    """Google搜索结果项"""
    title: str
    link: str
    snippet: str
    display_link: str


class GoogleSearchClient:
    """
    Google Custom Search API 客户端，支持结果缓存。
    """

    def __init__(
        self,
        api_key: str,
        cx: str,
        cache_dir: Optional[Path] = None,
        cache_ttl: int = 3600,  # 缓存1小时
    ) -> None:
        """
        初始化Google Search客户端。
        
        Args:
            api_key: Google API Key
            cx: Custom Search Engine ID
            cache_dir: 缓存目录（可选）
            cache_ttl: 缓存有效期（秒）
        """
        if build is None:
            raise ImportError(
                "google-api-python-client not installed. "
                "Install it with: pip install google-api-python-client"
            )
        
        if not api_key or not cx:
            raise ValueError("Google API Key and CX are required")
        
        self.api_key = api_key
        self.cx = cx
        self.service = build("customsearch", "v1", developerKey=api_key)
        self.cache_dir = cache_dir
        self.cache_ttl = cache_ttl
        
        # 创建缓存目录
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def search(
        self,
        query: str,
        num_results: int = 5,
        use_cache: bool = True,
    ) -> List[GoogleSearchResult]:
        """
        执行搜索，返回结果列表。
        
        Args:
            query: 搜索查询
            num_results: 返回结果数量（最多10）
            use_cache: 是否使用缓存
        
        Returns:
            搜索结果列表
        """
        # 限制结果数量
        num_results = min(num_results, 10)
        
        # 尝试从缓存读取
        if use_cache and self.cache_dir:
            cached = self._load_from_cache(query)
            if cached is not None:
                return cached[:num_results]
        
        # 调用API
        try:
            results = self._execute_search(query, num_results)
            
            # 保存到缓存
            if use_cache and self.cache_dir:
                self._save_to_cache(query, results)
            
            return results
        except HttpError as e:
            error_msg = f"Google Search API error: {str(e)}"
            if "quotaExceeded" in str(e):
                error_msg += " (API quota exceeded)"
            raise RuntimeError(error_msg) from e

    def _execute_search(self, query: str, num_results: int) -> List[GoogleSearchResult]:
        """执行实际的API调用"""
        response = self.service.cse().list(
            q=query,
            cx=self.cx,
            num=num_results,
        ).execute()
        
        items = response.get("items", [])
        results: List[GoogleSearchResult] = []
        
        for item in items:
            results.append(
                GoogleSearchResult(
                    title=item.get("title", ""),
                    link=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    display_link=item.get("displayLink", ""),
                )
            )
        
        return results

    def _get_cache_key(self, query: str) -> str:
        """生成缓存键"""
        return hashlib.md5(query.encode("utf-8")).hexdigest()

    def _get_cache_path(self, query: str) -> Path:
        """获取缓存文件路径"""
        if not self.cache_dir:
            raise ValueError("Cache directory not configured")
        cache_key = self._get_cache_key(query)
        return self.cache_dir / f"{cache_key}.json"

    def _load_from_cache(self, query: str) -> Optional[List[GoogleSearchResult]]:
        """从缓存加载结果"""
        cache_path = self._get_cache_path(query)
        
        if not cache_path.exists():
            return None
        
        try:
            with cache_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            
            # 检查缓存是否过期
            cached_time = data.get("timestamp", 0)
            if time.time() - cached_time > self.cache_ttl:
                cache_path.unlink()  # 删除过期缓存
                return None
            
            # 恢复结果对象
            results = [
                GoogleSearchResult(**item) for item in data.get("results", [])
            ]
            return results
        except Exception:
            # 缓存文件损坏，删除它
            if cache_path.exists():
                cache_path.unlink()
            return None

    def _save_to_cache(self, query: str, results: List[GoogleSearchResult]) -> None:
        """保存结果到缓存"""
        cache_path = self._get_cache_path(query)
        
        try:
            data = {
                "timestamp": time.time(),
                "query": query,
                "results": [
                    {
                        "title": r.title,
                        "link": r.link,
                        "snippet": r.snippet,
                        "display_link": r.display_link,
                    }
                    for r in results
                ],
            }
            
            with cache_path.open("w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            # 缓存写入失败不影响主流程
            pass

