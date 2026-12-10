"""把文档切分为文本块，为每块生成稳定 ID 并补充来源及图片元数据。
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, List

from src.types import Chunk, Document
from src.ingestion.chunking.splitters.splitter_factory import SplitterFactory

if TYPE_CHECKING:
    from src.settings import Settings


class DocumentChunker:
    """把文档切分为文本块，为每块生成稳定 ID 并补充来源及图片元数据。
    """

    def __init__(self, settings: Settings):
        """保存设置，并调用 SplitterFactory.create 创建底层切分器。 初始化实例，无返回值。

        输入：
            settings：应用配置。

        主要调用：SplitterFactory.create。
        """
        self._settings = settings
        self._splitter = SplitterFactory.create(settings)

    def split_document(self, document: Document) -> List[Chunk]:
        """把解析后的文档切成片段，并给每片补上来源和编号。

        输入：document 是 Document，包含正文、文档 ID 和来源等元数据。
        输出：Chunk 列表；每项包含片段 ID、正文、顺序编号和来源信息。
        关键调用：_splitter.split_text 按配置切正文，_generate_chunk_id 生成稳定 ID，
        _inherit_metadata 保留来源并关联片段中出现的图片。
        这里只切分和整理信息，不调用向量模型，也不写数据库。空正文会报错。"""
        if not document.text or not document.text.strip():
            raise ValueError(f"Document {document.id} has no text content to split")

        # 步骤 1：调用底层切分器取得文本片段
        text_fragments = self._splitter.split_text(document.text)

        if not text_fragments:
            raise ValueError(
                f"Splitter returned no chunks for document {document.id}. "
                f"Text length: {len(document.text)}"
            )

        # 步骤 2：将片段转换为带元数据的 Chunk
        chunks: List[Chunk] = []
        for index, text in enumerate(text_fragments):
            chunk_id = self._generate_chunk_id(document.id, index, text)
            chunk_metadata = self._inherit_metadata(document, index, text)

            chunk = Chunk(
                id=chunk_id,
                text=text,
                metadata=chunk_metadata
            )
            chunks.append(chunk)

        return chunks

    def _generate_chunk_id(self, doc_id: str, index: int, text: str) -> str:
        """将文档 ID、四位序号与正文 SHA256 的前八位组合为稳定的文本块 ID 并返回。

        输入：
            doc_id：文档标识。
            index：文本块序号。
            text：待处理正文。

        主要调用：hashlib.sha256。
        """
        # 计算内容哈希以区分不同文本
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]

        # 格式：{doc_id}_{index:04d}_{hash_8chars}
        return f"{doc_id}_{index:04d}_{content_hash}"

    def _inherit_metadata(self, document: Document, chunk_index: int, chunk_text: str = "") -> dict:
        """浅拷贝文档元数据，加入块序号，并根据正文图片占位符筛选图片及页码，返回本块的元数据字典。

        输入：
            document：待切分的文档。
            chunk_index：当前块序号。
            chunk_text：当前块正文。
        """
        import re

        # 浅拷贝文档元数据；基本类型字段无需深拷贝
        chunk_metadata = document.metadata.copy()

        # 读取文档图片列表以便查找
        doc_images = document.metadata.get("images", [])

        # 移除文档级 images 字段，后面只保留本块引用的图片
        chunk_metadata.pop("images", None)

        # 加入本块专有字段
        chunk_metadata["chunk_index"] = chunk_index
        chunk_metadata["source_ref"] = document.id

        # 从 [IMAGE: xxx] 占位符提取 image_refs
        image_refs = []
        if chunk_text:
            # 匹配 [IMAGE: image_id] 占位符
            pattern = r'\[IMAGE:\s*([^\]]+)\]'
            matches = re.findall(pattern, chunk_text)
            image_refs = [m.strip() for m in matches]

        chunk_metadata["image_refs"] = image_refs

        # 为引用的图片建立包含完整元数据的 images 列表
        # 供 ImageCaptioner 读取图片路径并调用视觉接口
        chunk_images = []
        if image_refs and doc_images:
            image_lookup = {img.get("id"): img for img in doc_images}
            for img_id in image_refs:
                if img_id in image_lookup:
                    chunk_images.append(image_lookup[img_id])

        if chunk_images:
            chunk_metadata["images"] = chunk_images

        # 尝试用首张引用图片确定 page_num
        if chunk_images:
            chunk_metadata["page_num"] = chunk_images[0].get("page")

        return chunk_metadata
