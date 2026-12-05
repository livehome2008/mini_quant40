"""A9 · 知识检索 Agent（Retrieval Agent）。

对应 PRD 5.9：

- 职责：从研报库/新闻/公告/因子库/历史实验/驳回理由库中检索；
  整理成带原文定位的引用；**避免重复劳动**（前人已试过的必须能被检索到）；
- **失败必须显式**：检索不到就说"未找到"，用**固定拒答话术**，
  **绝不允许自由发挥**（PRD 5.9）；
- 每条引用必须带 ``doc_id`` + ``chunk_id`` + ``version`` + 原文 offset；
- **明令禁止**：❌ 凭记忆作答（无引用的"结论"一律丢弃）❌ 编造引用
  ❌ 引用已失效文档版本。

本项目独有的应用：**驳回理由库**也进入检索范围（PRD 8.4），
让"上次为什么被驳回"成为可检索知识。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from ..common.hashing import stable_id
from ..domain.base import Artifact
from ..errors import ReasonCode, ValidationError
from ..harness.injection import InputSanitizer, ToolRegistry
from ..harness.memory import MemoryStore
from ..harness.rejection_library import RejectionLibrary
from .artifacts import RetrievalChunk, RetrievalResult
from .base import BaseAgent, Task, TraceSpan

__all__ = ["REFUSAL_MESSAGE", "Document", "RetrievalAgent", "SimpleKeywordIndex"]

#: 固定拒答话术（PRD 5.9 —— 必须是固定文案，不能自由发挥）
REFUSAL_MESSAGE = "未在授权范围内检索到相关内容；如需扩大范围请先获得数据授权。"


@dataclass(frozen=True)
class Document:
    """文档条目（带版本）。"""

    doc_id: str
    version: str
    text: str
    active: bool = True
    chunk_size: int = 200

    def chunks(self) -> list[tuple[str, int, int]]:
        """切分为 ``(chunk_id, start, end)``。"""
        out: list[tuple[str, int, int]] = []
        size = max(1, self.chunk_size)
        for i in range(0, len(self.text), size):
            out.append((f"{self.doc_id}:{self.version}:{i // size}", i, min(i + size, len(self.text))))
        return out


def _tokenize(text: str) -> list[str]:
    """确定性分词：中文按二元组、英文按空白切分。

    中文没有空格分隔，纯 ``split()`` 会把整句当成一个 token，
    导致检索永远命中不了 —— 这是中文检索最常见的实现陷阱。
    """
    tokens: list[str] = []
    buf = ""
    for ch in text:
        if ch.isascii():
            if ch.isalnum():
                buf += ch.lower()
            else:
                if buf:
                    tokens.append(buf)
                    buf = ""
        else:
            if buf:
                tokens.append(buf)
                buf = ""
            tokens.append(ch)
    if buf:
        tokens.append(buf)
    # 中文单字 → 二元组（提高短语命中率）
    cjk = [t for t in tokens if len(t) == 1 and not t.isascii()]
    bigrams = [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
    return tokens + bigrams


def _matches(query: str, text: str) -> bool:
    """查询与文本是否匹配（中文用二元组子串匹配）。"""
    q = query.lower()
    t = text.lower()
    if q and q in t:
        return True
    tokens = [tok for tok in _tokenize(query) if len(tok) > 1]
    return any(tok in t for tok in tokens)


class SimpleKeywordIndex:
    """确定性的关键词倒排索引（测试与离线用；生产可换向量库）。"""

    def __init__(self) -> None:
        self._docs: dict[str, Document] = {}
        self._postings: dict[str, set[str]] = {}

    def add(self, document: Document) -> None:
        self._docs[document.doc_id] = document
        for token in set(_tokenize(document.text)):
            self._postings.setdefault(token, set()).add(document.doc_id)

    def search(self, query: str, *, limit: int = 5) -> list[tuple[Document, float]]:
        tokens = [t for t in _tokenize(query) if t]
        hits: dict[str, float] = {}
        for token in tokens:
            for doc_id in self._postings.get(token, set()):
                hits[doc_id] = hits.get(doc_id, 0.0) + 1.0
        results = []
        for doc_id, score in sorted(hits.items(), key=lambda kv: (-kv[1], kv[0])):
            results.append((self._docs[doc_id], score / max(1, len(tokens))))
            if len(results) >= limit:
                break
        return results


class RetrievalAgent(BaseAgent):
    """A9 知识检索 Agent。"""

    agent_id = "agent:A9"

    def __init__(
        self,
        *,
        index: SimpleKeywordIndex | None = None,
        budget_limit: int = 200,
        sanitizer: InputSanitizer | None = None,
        memory: MemoryStore | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        super().__init__(
            budget_limit=budget_limit, memory=memory, tools=tools
        )
        self._index = index or SimpleKeywordIndex()
        # 检索语料是**外部不可信内容**（研报/新闻/公告）——
        # 注入防护在检索入口就做，不给内容任何机会进入下游。
        self._sanitizer = sanitizer or InputSanitizer()

    # ------------------------------------------------------------------
    def retrieve(
        self,
        *,
        tenant_id: str,
        query: str,
        limit: int = 5,
        include_rejection_reasons: bool = True,
        rejection_library: Sequence[dict[str, Any]] = (),
    ) -> RetrievalResult:
        """检索 —— 空结果必须固定话术拒答。"""
        # --- 注入防护：查询语料先清洗 ---
        clean_query = self._sanitizer.sanitize(query).text
        chunks: list[RetrievalChunk] = []
        for document, score in self._index.search(clean_query, limit=limit):
            if not document.active:
                continue
            for chunk_id, start, end in document.chunks():
                # 文档正文同样是不可信载体 —— 清洗后再入库
                text = self._sanitizer.sanitize(document.text[start:end]).text
                if not _matches(clean_query, text):
                    continue
                chunks.append(
                    RetrievalChunk(
                        tenant_id=tenant_id,
                        doc_id=document.doc_id,
                        chunk_id=chunk_id,
                        version=document.version,
                        text=text,
                        start_offset=start,
                        end_offset=end,
                        score=score,
                    )
                )
        # 驳回理由库也进入检索范围（PRD 6.9 要求③）
        # **按租户过滤** —— 驳回理由里含策略细节，不能跨租户检索（PRD 6.11）。
        if include_rejection_reasons:
            for item in rejection_library:
                item_tenant = item.get("tenant_id")
                if item_tenant and item_tenant != tenant_id:
                    continue
                text = f"{item.get('reason_code')} {item.get('reason_text')}"
                # 结构化字段一并纳入检索 —— "差多少、怎么做能过"才是可检索的知识
                gap_metric = item.get("gap_metric")
                gap_value = item.get("gap_value")
                next_action = item.get("next_action")
                if gap_metric:
                    text += f" {gap_metric}"
                if gap_value is not None:
                    text += f" {gap_value}"
                if next_action:
                    text += f" {next_action}"
                if _matches(clean_query, text):
                    chunks.append(
                        RetrievalChunk(
                            tenant_id=tenant_id,
                            doc_id=f"rejection:{item.get('approval_id')}",
                            chunk_id=f"rejection:{item.get('approval_id')}:0",
                            version="1",
                            text=text,
                            start_offset=0,
                            end_offset=len(text),
                            score=1.0,
                        )
                    )
        if not chunks:
            return RetrievalResult(
                tenant_id=tenant_id,
                query=query,
                chunks=[],
                refused=True,
                refusal_message=REFUSAL_MESSAGE,
            )
        return RetrievalResult(tenant_id=tenant_id, query=query, chunks=chunks, refused=False)

    # ------------------------------------------------------------------
    def _run(self, task: Task, spans: list[TraceSpan]) -> Artifact:
        # --- 会话记忆（PRD 5.0）---
        # 检索历史按 tenant + strategy + session 三维隔离 ——
        # 换个策略就查不到（不得跨策略携带）。
        recalled = self.recall(task, kinds=("retrieval",))
        prior_queries = [
            e.content for e in recalled
            if e.kind == "retrieval"
        ]
        result = self.retrieve(
            tenant_id=task.tenant_id,
            query=task.payload.get("query", ""),
            limit=task.payload.get("limit", 5),
            rejection_library=task.payload.get("rejection_library", []),
        )
        # 记下本次查询 —— 便于同一会话内追溯检索路径
        self.remember(
            task,
            kind="retrieval",
            content=f"{task.payload.get('query', '')} -> {len(result.chunks)} chunks",
        )
        self._record_span(
            spans,
            self._span(
                "retrieve",
                chunks=len(result.chunks),
                prior_queries=len(prior_queries),
                ok=True,
            ),
        )
        return result

    # ------------------------------------------------------------------
    def retrieve_with_library(
        self,
        *,
        tenant_id: str,
        query: str,
        library: RejectionLibrary,
        limit: int = 5,
        factor_signature: str = "",
    ) -> RetrievalResult:
        """从结构化驳回库检索（PRD 6.9 要求③ 的完整通路）。

        与普通检索的区别：

        1. **按租户隔离** —— 库级检索强制带 tenant_id；
        2. **因子签名强命中** —— "这个想法以前有人试过吗"
           （PRD 18.4 第 4 条：负结果库）；
        3. **带上差距与下一步** —— 检索到的不是"结论"，
           而是"差多少、怎么做能过"。
        """
        found = library.search(
            query, tenant_id=tenant_id, limit=limit,
            factor_signature=factor_signature,
        )
        entries = library.to_library_entries()
        # 只保留本租户的条目
        tenant_entries = [
            e for e in entries
            if not e.get("tenant_id") or e.get("tenant_id") == tenant_id
        ]
        result = self.retrieve(
            tenant_id=tenant_id,
            query=query,
            limit=limit,
            rejection_library=tenant_entries,
        )
        if found.similar_found and result.refused:
            # 相似命中时不允许"未找到" —— 明确告知"以前有人试过"
            result.refused = False
            result.refusal_message = ""
        return result
