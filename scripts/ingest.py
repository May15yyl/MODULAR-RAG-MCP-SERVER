#!/usr/bin/env python
"""批量导入 PDF 的命令行入口。读取文件或目录，经 IngestionPipeline 处理后写入知识库，并汇总成功与失败情况。"""

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

# 把项目根目录加入模块搜索路径，便于直接运行本脚本。
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

# 在 Windows 终端使用 UTF-8，避免中文输出乱码。
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 保证能从脚本中导入项目模块。
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.settings import load_settings, Settings
from src.observability.trace import TraceContext, TraceCollector
from src.ingestion.pipeline import IngestionPipeline, PipelineResult
from src.observability.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """读取命令行参数。无显式输入；由 argparse 返回路径、知识库、强制处理等选项，不在这里导入文件。"""
    parser = argparse.ArgumentParser(
        description="Ingest documents into the Modular RAG knowledge hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        "--path", "-p",
        required=True,
        help="Path to file or directory to ingest. "
             "If directory, processes all PDF files recursively."
    )

    parser.add_argument(
        "--collection", "-c",
        default="default",
        help="Collection name for organizing documents (default: 'default')"
    )

    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-processing even if file was previously ingested"
    )

    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "settings.yaml"),
        help="Path to configuration file (default: config/settings.yaml)"
    )

    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be processed without actually processing"
    )

    return parser.parse_args()


def discover_files(path: str, extensions: List[str] = None) -> List[Path]:
    """查找待处理文件。输入文件或目录路径及扩展名列表；单文件直接校验，目录递归查找；返回排序后的文件路径列表，不存在的路径会报错。"""
    if extensions is None:
        extensions = ['.pdf']

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    if path.is_file():
        if path.suffix.lower() in extensions:
            return [path]
        else:
            raise ValueError(f"Unsupported file type: {path.suffix}. Supported: {extensions}")

    # 输入目录时，递归查找符合扩展名要求的文件。
    files = []
    for ext in extensions:
        files.extend(path.rglob(f"*{ext}"))
        files.extend(path.rglob(f"*{ext.upper()}"))

    # 去掉重复路径，并按固定顺序处理。
    files = sorted(set(files))

    return files


def print_summary(results: List[PipelineResult], verbose: bool = False) -> None:
    """打印导入结果。输入 PipelineResult 列表和是否展示详情；输出到终端，无返回值；从结果统计成功、失败、跳过和片段数量。"""
    total = len(results)
    successful = sum(1 for r in results if r.success)
    failed = total - successful

    total_chunks = sum(r.chunk_count for r in results if r.success)
    total_images = sum(r.image_count for r in results if r.success)

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"Total files processed: {total}")
    print(f"  [OK] Successful: {successful}")
    print(f"  [FAIL] Failed: {failed}")
    print(f"\nTotal chunks generated: {total_chunks}")
    print(f"Total images processed: {total_images}")

    if verbose and failed > 0:
        print("\nFailed files:")
        for r in results:
            if not r.success:
                print(f"  [FAIL] {r.file_path}: {r.error}")

    if verbose and successful > 0:
        print("\nSuccessful files:")
        for r in results:
            if r.success:
                skipped = r.stages.get("integrity", {}).get("skipped", False)
                status = "[SKIP] skipped" if skipped else f"[OK] {r.chunk_count} chunks"
                print(f"  {status}: {r.file_path}")

    print("=" * 60)


def main() -> int:
    """串起命令行入库。读取参数和配置，调用 discover_files 找文件，再逐个调用 IngestionPipeline.run；保存追踪、打印汇总并返回退出码。预演模式只列文件。"""
    args = parse_args()

    # 设置日志输出级别
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)

    print("[*] Modular RAG Ingestion Script")
    print("=" * 60)

    # 读取配置
    try:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[FAIL] Configuration file not found: {config_path}")
            return 2

        settings = load_settings(str(config_path))
        print(f"[OK] Configuration loaded from: {config_path}")
    except Exception as e:
        print(f"[FAIL] Failed to load configuration: {e}")
        return 2

    # 找出本次需要处理的文件
    try:
        files = discover_files(args.path)
        print(f"[INFO] Found {len(files)} file(s) to process")

        if len(files) == 0:
            print("[WARN] No files found to process")
            return 0

        for f in files:
            print(f"   - {f}")
    except FileNotFoundError as e:
        print(f"[FAIL] {e}")
        return 2
    except ValueError as e:
        print(f"[FAIL] {e}")
        return 2

    # 预演模式只展示文件列表，不实际导入。
    if args.dry_run:
        print("\n[INFO] Dry run mode - no files were processed")
        return 0

    # 按配置创建入库流程及其所需对象
    print(f"\n[INFO] Initializing pipeline...")
    print(f"   Collection: {args.collection}")
    print(f"   Force: {args.force}")

    try:
        pipeline = IngestionPipeline(
            settings=settings,
            collection=args.collection,
            force=args.force
        )
    except Exception as e:
        print(f"[FAIL] Failed to initialize pipeline: {e}")
        logger.exception("Pipeline initialization failed")
        return 2

    # 逐个处理文件
    print(f"\n[INFO] Processing files...")
    results: List[PipelineResult] = []

    collector = TraceCollector()

    for i, file_path in enumerate(files, 1):
        print(f"\n[{i}/{len(files)}] Processing: {file_path}")

        try:
            trace = TraceContext(trace_type="ingestion")
            trace.metadata["source_path"] = str(file_path)
            result = pipeline.run(str(file_path), trace=trace)
            collector.collect(trace)
            results.append(result)

            if result.success:
                skipped = result.stages.get("integrity", {}).get("skipped", False)
                if skipped:
                    print(f"   [SKIP] Skipped (already processed)")
                else:
                    print(f"   [OK] Success: {result.chunk_count} chunks, {result.image_count} images")
            else:
                print(f"   [FAIL] Failed: {result.error}")

        except Exception as e:
            logger.exception(f"Unexpected error processing {file_path}")
            results.append(PipelineResult(
                success=False,
                file_path=str(file_path),
                error=str(e)
            ))
            print(f"   [FAIL] Error: {e}")

    # 打印本次处理结果汇总
    print_summary(results, args.verbose)

    # 根据成功与失败数量决定退出码
    successful = sum(1 for r in results if r.success)
    if successful == len(results):
        return 0  # 全部成功
    elif successful > 0:
        return 1  # 部分文件失败
    else:
        return 2  # 全部失败


if __name__ == "__main__":
    sys.exit(main())
