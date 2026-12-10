"""编排文件检查、文档加载、切分、加工、编码和索引写入，并收集阶段统计。
"""

from pathlib import Path
from typing import Callable, List, Optional, Dict, Any
import time

from src.settings import Settings, load_settings, resolve_path
from src.types import Document, Chunk
from src.observability.trace.trace_context import TraceContext
from src.observability.logger import get_logger

# 导入基础组件
from src.ingestion.loading.file_integrity import SQLiteIntegrityChecker
from src.ingestion.loading.pdf_loader import PdfLoader
from src.providers.embedding.embedding_factory import EmbeddingFactory
from src.providers.storage.vector_store.vector_store_factory import VectorStoreFactory

# 导入文档处理组件
from src.ingestion.chunking.document_chunker import DocumentChunker
from src.ingestion.transforms.chunk_refiner import ChunkRefiner
from src.ingestion.transforms.metadata_enricher import MetadataEnricher
from src.ingestion.transforms.image_captioner import ImageCaptioner
from src.ingestion.encoding.dense_encoder import DenseEncoder
from src.ingestion.encoding.sparse_encoder import SparseEncoder
from src.ingestion.encoding.batch_processor import BatchProcessor
from src.providers.storage.bm25_indexer import BM25Indexer
from src.ingestion.storage.vector_upserter import VectorUpserter
from src.providers.storage.image_storage import ImageStorage

logger = get_logger(__name__)


class PipelineResult:
    """一次文件导入的结果，包含成功状态、产物数量、错误与阶段详情。
    """

    def __init__(
        self,
        success: bool,
        file_path: str,
        doc_id: Optional[str] = None,
        chunk_count: int = 0,
        image_count: int = 0,
        vector_ids: Optional[List[str]] = None,
        error: Optional[str] = None,
        stages: Optional[Dict[str, Any]] = None
    ):
        """保存本次文件导入的状态、标识、产物数量和阶段统计，初始化结果对象，无返回值。

        输入：
            success：是否处理成功。
            file_path：输入文件路径。
            doc_id：文档标识。
            chunk_count：生成的文本块数量。
            image_count：处理的图片数量。
            vector_ids：写入向量库的 ID 列表。
            error：处理错误信息。
            stages：各阶段的统计信息。
        """
        self.success = success
        self.file_path = file_path
        self.doc_id = doc_id
        self.chunk_count = chunk_count
        self.image_count = image_count
        self.vector_ids = vector_ids or []
        self.error = error
        self.stages = stages or {}

    def to_dict(self) -> Dict[str, Any]:
        """将处理状态、文档标识、数量和阶段统计整理为可序列化字典并返回。

        输入：无额外参数，使用实例保存的状态。
        """
        return {
            "success": self.success,
            "file_path": self.file_path,
            "doc_id": self.doc_id,
            "chunk_count": self.chunk_count,
            "image_count": self.image_count,
            "vector_ids_count": len(self.vector_ids),
            "error": self.error,
            "stages": self.stages
        }


class IngestionPipeline:
    """编排文件检查、文档加载、切分、加工、编码和索引写入，并收集阶段统计。
    """

    def __init__(
        self,
        settings: Settings,
        collection: str = "default",
        force: bool = False
    ):
        """根据设置创建加载器、切分器、加工器、编码器和存储组件，保存集合与强制重处理开关。 初始化实例，无返回值。

        输入：
            settings：应用配置。
            collection：集合名；None 通常表示未指定。
            force：是否忽略已有成功记录并重新处理。

        主要调用：EmbeddingFactory.create。
        """
        self.settings = settings
        self.collection = collection
        self.force = force

        # 初始化各个组件
        logger.info("Initializing Ingestion Pipeline components...")

        # 阶段 1：文件完整性检查
        self.integrity_checker = SQLiteIntegrityChecker(db_path=str(resolve_path("data/db/ingestion_history.db")))
        logger.info("  ✓ FileIntegrityChecker initialized")

        # 阶段 2：文档加载
        self.loader = PdfLoader(
            extract_images=True,
            image_storage_dir=str(resolve_path(f"data/images/{collection}"))
        )
        logger.info("  ✓ PdfLoader initialized")

        # 阶段 3：文本切分
        self.chunker = DocumentChunker(settings)
        logger.info("  ✓ DocumentChunker initialized")

        # 阶段 4：文本块加工
        self.chunk_refiner = ChunkRefiner(settings)
        logger.info(f"  ✓ ChunkRefiner initialized (use_llm={self.chunk_refiner.use_llm})")

        self.metadata_enricher = MetadataEnricher(settings)
        logger.info(f"  ✓ MetadataEnricher initialized (use_llm={self.metadata_enricher.use_llm})")

        self.image_captioner = ImageCaptioner(settings)
        has_vision = self.image_captioner.llm is not None
        logger.info(f"  ✓ ImageCaptioner initialized (vision_enabled={has_vision})")

        # 阶段 5：编码
        embedding = EmbeddingFactory.create(settings)
        batch_size = settings.ingestion.batch_size if settings.ingestion else 100
        self.dense_encoder = DenseEncoder(embedding)
        logger.info(f"  ✓ DenseEncoder initialized (provider={settings.embedding.provider})")

        self.sparse_encoder = SparseEncoder()
        logger.info("  ✓ SparseEncoder initialized")

        self.batch_processor = BatchProcessor(
            dense_encoder=self.dense_encoder,
            sparse_encoder=self.sparse_encoder,
            batch_size=batch_size
        )
        logger.info(f"  ✓ BatchProcessor initialized (batch_size={batch_size})")

        # 阶段 6：存储
        self.vector_upserter = VectorUpserter(settings, collection_name=collection)
        logger.info(f"  ✓ VectorUpserter initialized (provider={settings.vector_store.provider}, collection={collection})")

        self.bm25_indexer = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
        logger.info("  ✓ BM25Indexer initialized")

        self.image_storage = ImageStorage(
            db_path=str(resolve_path("data/db/image_index.db")),
            images_root=str(resolve_path("data/images"))
        )
        logger.info("  ✓ ImageStorage initialized")

        logger.info("Pipeline initialization complete!")

    def run(
        self,
        file_path: str,
        trace: Optional[TraceContext] = None,
        on_progress: Optional[Callable[[str, int, int], None]] = None,
    ) -> PipelineResult:
        """把一个 PDF 处理成可以检索的知识库片段。

        输入：file_path 是文件路径；trace 可记录过程；on_progress 接收阶段名、当前步骤和总步骤数。
        输出：PipelineResult，包含是否成功、片段数量、写入的向量 ID 和各阶段统计。
        关键调用按执行顺序是：
            1. integrity_checker 检查文件指纹，判断是否需要重复处理。
            2. loader.load 提取正文和图片；chunker.split_document 把正文切成片段。
            3. 各 transform 整理正文、补元数据，并在启用时生成图片描述。
            4. batch_processor.process 为片段生成向量和关键词统计。
            5. vector_upserter.upsert 写向量库，bm25_indexer.add_documents 写关键词索引。
        已有成功记录且未强制处理时会跳过；失败时返回失败结果，不自动回滚已经写入的数据。"""
        file_path = Path(file_path)
        stages: Dict[str, Any] = {}
        file_hash: Optional[str] = None
        _total_stages = 6

        def _notify(stage_name: str, step: int) -> None:
            """将当前阶段名称、步骤编号和总步骤数传给 on_progress；未配置回调时不执行操作，无返回值。

            输入：
                stage_name：当前阶段名称。
                step：当前步骤编号。
            """
            if on_progress is not None:
                on_progress(stage_name, step, _total_stages)

        logger.info(f"=" * 60)
        logger.info(f"Starting Ingestion Pipeline for: {file_path}")
        logger.info(f"Collection: {self.collection}")
        logger.info(f"=" * 60)

        try:
            # ─────────────────────────────────────────────────────────────
            # 阶段 1：检查文件是否已处理
            # ─────────────────────────────────────────────────────────────
            logger.info("\n📋 Stage 1: File Integrity Check")
            _notify("integrity", 1)

            file_hash = self.integrity_checker.compute_sha256(str(file_path))
            logger.info(f"  File hash: {file_hash[:16]}...")

            if not self.force and self.integrity_checker.should_skip(file_hash):
                logger.info(f"  ⏭️  File already processed, skipping (use force=True to reprocess)")
                return PipelineResult(
                    success=True,
                    file_path=str(file_path),
                    doc_id=file_hash,
                    stages={"integrity": {"skipped": True, "reason": "already_processed"}}
                )

            stages["integrity"] = {"file_hash": file_hash, "skipped": False}
            logger.info("  ✓ File needs processing")

            # ─────────────────────────────────────────────────────────────
            # 阶段 2：加载文档
            # ─────────────────────────────────────────────────────────────
            logger.info("\n📄 Stage 2: Document Loading")
            _notify("load", 2)

            _t0 = time.monotonic()
            document = self.loader.load(str(file_path))
            _elapsed = (time.monotonic() - _t0) * 1000.0

            text_preview = document.text[:200].replace('\n', ' ') + "..." if len(document.text) > 200 else document.text
            image_count = len(document.metadata.get("images", []))

            logger.info(f"  Document ID: {document.id}")
            logger.info(f"  Text length: {len(document.text)} chars")
            logger.info(f"  Images extracted: {image_count}")
            logger.info(f"  Preview: {text_preview[:100]}...")

            stages["loading"] = {
                "doc_id": document.id,
                "text_length": len(document.text),
                "image_count": image_count
            }
            if trace is not None:
                trace.record_stage("load", {
                    "method": "markitdown",
                    "doc_id": document.id,
                    "text_length": len(document.text),
                    "image_count": image_count,
                    "text_preview": document.text,
                }, elapsed_ms=_elapsed)

            # ─────────────────────────────────────────────────────────────
            # 阶段 3：切分文本
            # ─────────────────────────────────────────────────────────────
            logger.info("\n✂️  Stage 3: Document Chunking")
            _notify("split", 3)

            _t0 = time.monotonic()
            chunks = self.chunker.split_document(document)
            _elapsed = (time.monotonic() - _t0) * 1000.0

            logger.info(f"  Chunks generated: {len(chunks)}")
            if chunks:
                logger.info(f"  First chunk ID: {chunks[0].id}")
                logger.info(f"  First chunk preview: {chunks[0].text[:100]}...")

            stages["chunking"] = {
                "chunk_count": len(chunks),
                "avg_chunk_size": sum(len(c.text) for c in chunks) // len(chunks) if chunks else 0
            }
            if trace is not None:
                trace.record_stage("split", {
                    "method": "recursive",
                    "chunk_count": len(chunks),
                    "avg_chunk_size": sum(len(c.text) for c in chunks) // len(chunks) if chunks else 0,
                    "chunks": [
                        {
                            "chunk_id": c.id,
                            "text": c.text,
                            "char_len": len(c.text),
                            "chunk_index": c.metadata.get("chunk_index", i),
                        }
                        for i, c in enumerate(chunks)
                    ],
                }, elapsed_ms=_elapsed)

            # ─────────────────────────────────────────────────────────────
            # 阶段 4：依次加工文本块
            # ─────────────────────────────────────────────────────────────
            logger.info("\n🔄 Stage 4: Transform Pipeline")
            _notify("transform", 4)

            # 4a：清理文本块
            logger.info("  4a. Chunk Refinement...")
            _t0_transform = time.monotonic()
            # 保留清理前的文本快照
            _pre_refine_texts = {c.id: c.text for c in chunks}
            chunks = self.chunk_refiner.transform(chunks, trace)
            refined_by_llm = sum(1 for c in chunks if c.metadata.get("refined_by") == "llm")
            refined_by_rule = sum(1 for c in chunks if c.metadata.get("refined_by") == "rule")
            logger.info(f"      LLM refined: {refined_by_llm}, Rule refined: {refined_by_rule}")

            # 4b：补充元数据
            logger.info("  4b. Metadata Enrichment...")
            chunks = self.metadata_enricher.transform(chunks, trace)
            enriched_by_llm = sum(1 for c in chunks if c.metadata.get("enriched_by") == "llm")
            enriched_by_rule = sum(1 for c in chunks if c.metadata.get("enriched_by") == "rule")
            logger.info(f"      LLM enriched: {enriched_by_llm}, Rule enriched: {enriched_by_rule}")

            # 4c：生成图片说明
            logger.info("  4c. Image Captioning...")
            chunks = self.image_captioner.transform(chunks, trace)
            captioned = sum(1 for c in chunks if c.metadata.get("image_captions"))
            logger.info(f"      Chunks with captions: {captioned}")

            stages["transform"] = {
                "chunk_refiner": {"llm": refined_by_llm, "rule": refined_by_rule},
                "metadata_enricher": {"llm": enriched_by_llm, "rule": enriched_by_rule},
                "image_captioner": {"captioned_chunks": captioned}
            }
            _elapsed_transform = (time.monotonic() - _t0_transform) * 1000.0
            if trace is not None:
                trace.record_stage("transform", {
                    "method": "refine+enrich+caption",
                    "refined_by_llm": refined_by_llm,
                    "refined_by_rule": refined_by_rule,
                    "enriched_by_llm": enriched_by_llm,
                    "enriched_by_rule": enriched_by_rule,
                    "captioned_chunks": captioned,
                    "chunks": [
                        {
                            "chunk_id": c.id,
                            "text_before": _pre_refine_texts.get(c.id, ""),
                            "text_after": c.text,
                            "char_len": len(c.text),
                            "refined_by": c.metadata.get("refined_by", ""),
                            "enriched_by": c.metadata.get("enriched_by", ""),
                            "title": c.metadata.get("title", ""),
                            "tags": c.metadata.get("tags", []),
                            "summary": c.metadata.get("summary", ""),
                        }
                        for c in chunks
                    ],
                }, elapsed_ms=_elapsed_transform)

            # ─────────────────────────────────────────────────────────────
            # 阶段 5：编码
            # ─────────────────────────────────────────────────────────────
            logger.info("\n🔢 Stage 5: Encoding")
            _notify("embed", 5)

            # 通过 BatchProcessor 分批编码
            _t0 = time.monotonic()
            batch_result = self.batch_processor.process(chunks, trace)
            _elapsed = (time.monotonic() - _t0) * 1000.0

            dense_vectors = batch_result.dense_vectors
            sparse_stats = batch_result.sparse_stats
            BatchProcessor.validate_outputs(chunks, dense_vectors, sparse_stats)

            logger.info(f"  Dense vectors: {len(dense_vectors)} (dim={len(dense_vectors[0]) if dense_vectors else 0})")
            logger.info(f"  Sparse stats: {len(sparse_stats)} documents")

            stages["encoding"] = {
                "dense_vector_count": len(dense_vectors),
                "dense_dimension": len(dense_vectors[0]) if dense_vectors else 0,
                "sparse_doc_count": len(sparse_stats)
            }
            if trace is not None:
                # 记录每个文本块的向量和词频详情
                chunk_details = []
                for idx, c in enumerate(chunks):
                    detail: dict = {
                        "chunk_id": c.id,
                        "char_len": len(c.text),
                    }
                    # 记录每个文本块的向量维度，以便检查是否一致
                    if idx < len(dense_vectors):
                        detail["dense_dim"] = len(dense_vectors[idx])
                    # 记录 BM25 词频统计
                    if idx < len(sparse_stats):
                        ss = sparse_stats[idx]
                        detail["doc_length"] = ss.get("doc_length", 0)
                        detail["unique_terms"] = ss.get("unique_terms", 0)
                        # 保留词频最高的 10 个词供检查
                        tf = ss.get("term_frequencies", {})
                        top_terms = sorted(tf.items(), key=lambda x: x[1], reverse=True)[:10]
                        detail["top_terms"] = [{"term": t, "freq": f} for t, f in top_terms]
                    chunk_details.append(detail)

                trace.record_stage("embed", {
                    "method": "batch_processor",
                    "dense_vector_count": len(dense_vectors),
                    "dense_dimension": len(dense_vectors[0]) if dense_vectors else 0,
                    "sparse_doc_count": len(sparse_stats),
                    "chunks": chunk_details,
                }, elapsed_ms=_elapsed)

            # ─────────────────────────────────────────────────────────────
            # 阶段 6：存储
            # ─────────────────────────────────────────────────────────────
            logger.info("\n💾 Stage 6: Storage")
            _notify("upsert", 6)

            # 6a：写入或更新向量
            logger.info("  6a. Vector Storage (ChromaDB)...")
            _t0_storage = time.monotonic()
            vector_ids = self.vector_upserter.upsert(chunks, dense_vectors, trace)
            logger.info(f"      Stored {len(vector_ids)} vectors")

            # 使 BM25 的 chunk_ids 与 Chroma 的向量 ID 一致，
            # 便于 SparseRetriever 根据 BM25 命中结果从向量库读取正文。
            if len(vector_ids) != len(chunks):
                raise RuntimeError("Vector storage returned an incomplete ID mapping")
            sparse_stats = [dict(stat, chunk_id=vid) for stat, vid in zip(sparse_stats, vector_ids)]

            # 6b：建立 BM25 索引
            logger.info("  6b. BM25 Index...")
            self.bm25_indexer.add_documents(
                sparse_stats,
                collection=self.collection,
                doc_id=document.id,
                trace=trace,
            )
            logger.info(f"      Index built for {len(sparse_stats)} documents")

            # 6c：在图片存储索引中登记图片
            # PdfLoader 已保存图片文件，此处只登记索引
            logger.info("  6c. Image Storage Index...")
            images = document.metadata.get("images", [])
            for img in images:
                img_path = Path(img["path"])
                if img_path.exists():
                    self.image_storage.register_image(
                        image_id=img["id"],
                        file_path=img_path,
                        collection=self.collection,
                        doc_hash=file_hash,
                        page_num=img.get("page", 0)
                    )
            logger.info(f"      Indexed {len(images)} images")

            stages["storage"] = {
                "vector_count": len(vector_ids),
                "bm25_docs": len(sparse_stats),
                "images_indexed": len(images)
            }
            _elapsed_storage = (time.monotonic() - _t0_storage) * 1000.0
            if trace is not None:
                # 记录文本块与向量的对应关系：chunk_id → vector_id
                chunk_storage = [
                    {
                        "chunk_id": c.id,
                        "vector_id": vector_ids[i] if i < len(vector_ids) else "—",
                        "collection": self.collection,
                        "store": "ChromaDB",
                    }
                    for i, c in enumerate(chunks)
                ]
                # 记录图片存储详情
                image_storage_details = [
                    {
                        "image_id": img["id"],
                        "file_path": str(img["path"]),
                        "page": img.get("page", 0),
                        "doc_hash": file_hash,
                    }
                    for img in images
                ]
                trace.record_stage("upsert", {
                    "method": "vector+bm25+images",
                    "dense_store": {
                        "backend": "ChromaDB",
                        "collection": self.collection,
                        "count": len(vector_ids),
                        "path": "data/db/chroma/",
                    },
                    "sparse_store": {
                        "backend": "BM25",
                        "collection": self.collection,
                        "count": len(sparse_stats),
                        "path": f"data/db/bm25/{self.collection}/",
                    },
                    "image_store": {
                        "backend": "ImageStorage (JSON index)",
                        "count": len(images),
                        "images": image_storage_details,
                    },
                    "chunk_mapping": chunk_storage,
                }, elapsed_ms=_elapsed_storage)

            # ─────────────────────────────────────────────────────────────
            # 标记处理成功
            # ─────────────────────────────────────────────────────────────
            self.integrity_checker.mark_success(file_hash, str(file_path), self.collection)

            logger.info("\n" + "=" * 60)
            logger.info("✅ Pipeline completed successfully!")
            logger.info(f"   Chunks: {len(chunks)}")
            logger.info(f"   Vectors: {len(vector_ids)}")
            logger.info(f"   Images: {len(images)}")
            logger.info("=" * 60)

            return PipelineResult(
                success=True,
                file_path=str(file_path),
                doc_id=file_hash,
                chunk_count=len(chunks),
                image_count=len(images),
                vector_ids=vector_ids,
                stages=stages
            )

        except Exception as e:
            logger.error(f"❌ Pipeline failed: {e}", exc_info=True)
            if file_hash is not None:
                try:
                    self.integrity_checker.mark_failed(file_hash, str(file_path), str(e))
                except Exception:
                    logger.exception("Could not record ingestion failure; preserving original error")

            return PipelineResult(
                success=False,
                file_path=str(file_path),
                doc_id=file_hash,
                error=str(e),
                stages=stages
            )

    def close(self) -> None:
        """关闭图片存储持有的资源，无返回值。

        输入：无额外参数，使用实例保存的状态。

        主要调用：self.image_storage.close。
        """
        self.image_storage.close()


def run_pipeline(
    file_path: str,
    settings_path: Optional[str] = None,
    collection: str = "default",
    force: bool = False
) -> PipelineResult:
    """加载设置并创建 IngestionPipeline，运行文件导入，关闭资源后返回处理结果。

    输入：
        file_path：输入文件路径。
        settings_path：配置文件路径。
        collection：集合名；None 通常表示未指定。
        force：是否忽略已有成功记录并重新处理。
    """
    settings = load_settings(settings_path)
    pipeline = IngestionPipeline(settings, collection=collection, force=force)

    try:
        return pipeline.run(file_path)
    finally:
        pipeline.close()
