"""通过 MarkItDown 读取 PDF 文本，通过 PyMuPDF 提取图片并记录占位符。
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from markitdown import MarkItDown
    MARKITDOWN_AVAILABLE = True
except ImportError:
    MARKITDOWN_AVAILABLE = False

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

from PIL import Image
import io

from src.types import Document
from src.ingestion.loading.base_loader import BaseLoader

logger = logging.getLogger(__name__)


class PdfLoader(BaseLoader):
    """通过 MarkItDown 读取 PDF 文本，通过 PyMuPDF 提取图片并记录占位符。
    """

    def __init__(
        self,
        extract_images: bool = True,
        image_storage_dir: str | Path = "data/images"
    ):
        """保存图片提取开关和目录，初始化 MarkItDown；依赖缺失时抛出异常。 初始化实例，无返回值。

        输入：
            extract_images：是否提取图片。
            image_storage_dir：图片保存目录。
        """
        if not MARKITDOWN_AVAILABLE:
            raise ImportError(
                "MarkItDown is required for PdfLoader. "
                "Install with: pip install markitdown"
            )

        self.extract_images = extract_images
        self.image_storage_dir = Path(image_storage_dir)
        self._markitdown = MarkItDown()

    def load(self, file_path: str | Path) -> Document:
        """验证 PDF 路径，调用 MarkItDown 转为文本并提取标题，按配置提取图片，返回 Document；图片提取失败时仍保留文本。

        输入：
            file_path：输入文件路径。

        主要调用：self._validate_file、self._compute_file_hash、self._extract_title、self._markitdown.convert、self._extract_and_process_images。
        """
        # 检查文件
        path = self._validate_file(file_path)
        if path.suffix.lower() != '.pdf':
            raise ValueError(f"File is not a PDF: {path}")

        # 计算文档哈希，用于文档 ID 和图片目录
        doc_hash = self._compute_file_hash(path)
        doc_id = f"doc_{doc_hash[:16]}"

        # 通过 MarkItDown 解析 PDF
        try:
            result = self._markitdown.convert(str(path))
            text_content = result.text_content if hasattr(result, 'text_content') else str(result)
        except Exception as e:
            logger.error(f"Failed to parse PDF {path}: {e}")
            raise RuntimeError(f"PDF parsing failed: {e}") from e

        # 初始化元数据
        metadata: Dict[str, Any] = {
            "source_path": str(path),
            "doc_type": "pdf",
            "doc_hash": doc_hash,
        }

        # 优先从第一个标题提取文档标题
        title = self._extract_title(text_content)
        if title:
            metadata["title"] = title

        # 尝试提取图片，失败时仍保留文本
        if self.extract_images:
            try:
                text_content, images_metadata = self._extract_and_process_images(
                    path, text_content, doc_hash
                )
                if images_metadata:
                    metadata["images"] = images_metadata
            except Exception as e:
                logger.warning(
                    f"Image extraction failed for {path}, continuing with text-only: {e}"
                )

        return Document(
            id=doc_id,
            text=text_content,
            metadata=metadata
        )

    def _compute_file_hash(self, file_path: Path) -> str:
        """分块读取文件并更新 SHA256，返回十六进制摘要。

        输入：
            file_path：输入文件路径。

        主要调用：hashlib.sha256。
        """
        sha256 = hashlib.sha256()
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                sha256.update(chunk)
        return sha256.hexdigest()

    def _extract_title(self, text: str) -> Optional[str]:
        """从文本前 20 行查找一级 Markdown 标题，否则查找前 10 行中的首个非空行；返回标题字符串，均未找到时返回 None。

        输入：
            text：待处理正文。
        """
        lines = text.split('\n')

        # 先查找 Markdown 标题
        for line in lines[:20]:  # 检查前 20 行
            line = line.strip()
            if line.startswith('# '):
                return line[2:].strip()

        # 未找到标题时使用首个非空行
        for line in lines[:10]:
            line = line.strip()
            if line and len(line) > 0:
                return line

        return None

    def _extract_and_process_images(
        self,
        pdf_path: Path,
        text_content: str,
        doc_hash: str
    ) -> tuple[str, List[Dict[str, Any]]]:
        """通过 PyMuPDF 提取 PDF 图片，保存图片文件并用 Pillow 读取尺寸，将占位符追加到文本，返回更新的文本和图片元数据；失败时返回原文和空图片列表。

        输入：
            pdf_path：PDF 文件路径。
            text_content：已提取的正文。
            doc_hash：文档内容哈希。

        主要调用：self._generate_image_id。
        """
        if not self.extract_images:
            logger.debug(f"Image extraction disabled for {pdf_path}")
            return text_content, []

        if not PYMUPDF_AVAILABLE:
            logger.warning(f"PyMuPDF not available, skipping image extraction for {pdf_path}")
            return text_content, []

        images_metadata = []
        modified_text = text_content

        try:
            # 创建图片存储目录
            image_dir = self.image_storage_dir / doc_hash
            image_dir.mkdir(parents=True, exist_ok=True)

            # 通过 PyMuPDF 打开 PDF
            doc = fitz.open(pdf_path)

            # 记录插入占位符的位置
            text_offset = 0

            for page_num in range(len(doc)):
                page = doc[page_num]
                image_list = page.get_images(full=True)

                for img_index, img_info in enumerate(image_list):
                    try:
                        # 提取图片
                        xref = img_info[0]
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        image_ext = base_image["ext"]

                        # 生成图片 ID 和文件名
                        image_id = self._generate_image_id(doc_hash, page_num + 1, img_index + 1)
                        image_filename = f"{image_id}.{image_ext}"
                        image_path = image_dir / image_filename

                        # 保存图片
                        with open(image_path, "wb") as img_file:
                            img_file.write(image_bytes)

                        # 读取图片尺寸
                        try:
                            img = Image.open(io.BytesIO(image_bytes))
                            width, height = img.size
                        except Exception:
                            width, height = 0, 0

                        # 创建图片占位符
                        placeholder = f"[IMAGE: {image_id}]"

                        # 将图片占位符追加到全文末尾
                        # 此处未解析真实分页边界；记录占位符在追加后文本中的位置
                        insert_position = len(modified_text)
                        modified_text += f"\n{placeholder}\n"

                        # 优先转为相对当前工作目录的路径，否则保留绝对路径
                        try:
                            relative_path = image_path.relative_to(Path.cwd())
                        except ValueError:
                            # 不在当前工作目录下时使用绝对路径
                            relative_path = image_path.absolute()

                        # 记录元数据
                        image_metadata = {
                            "id": image_id,
                            "path": str(relative_path),
                            "page": page_num + 1,
                            "text_offset": insert_position + 1,  # 加 1 计入换行符
                            "text_length": len(placeholder),
                            "position": {
                                "width": width,
                                "height": height,
                                "page": page_num + 1,
                                "index": img_index
                            }
                        }
                        images_metadata.append(image_metadata)

                        logger.debug(f"Extracted image {image_id} from page {page_num + 1}")

                    except Exception as e:
                        logger.warning(f"Failed to extract image {img_index} from page {page_num + 1}: {e}")
                        continue

            doc.close()

            if images_metadata:
                logger.info(f"Extracted {len(images_metadata)} images from {pdf_path}")
            else:
                logger.debug(f"No images found in {pdf_path}")

            return modified_text, images_metadata

        except Exception as e:
            logger.warning(f"Image extraction failed for {pdf_path}: {e}")
            # 提取失败时返回原文本，不附加图片
            return text_content, []

    @staticmethod
    def _generate_image_id(doc_hash: str, page: int, sequence: int) -> str:
        """根据文档哈希、页码和页内序号组成图片 ID 并返回。

        输入：
            doc_hash：文档内容哈希。
            page：图片所在页码。
            sequence：页内图片序号。
        """
        return f"{doc_hash[:8]}_{page}_{sequence}"
