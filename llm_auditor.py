"""Phase 3: Agentic RAG Data Auditor with ChromaDB and Tool Calling.

Ingests COCO JSON annotations and PyTorch training metrics logs, chunks and
embeds them into ChromaDB for retrieval-augmented generation (RAG), and
provides an agentic LLM interface (via Ollama) equipped with custom Python
tools for bounding-box area analysis, class imbalance detection, and training
health inspection.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Any, Callable

import chromadb
import numpy as np
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("llm_auditor")


# ---------------------------------------------------------------------------
# Custom Python Tools (strictly grounded in COCO JSON & training_metrics.json)
# ---------------------------------------------------------------------------


def make_tools(
    annotations_path: Path,
    metrics_path: Path,
) -> dict[str, dict[str, Any]]:
    """Create tool registry bound to the dataset and training log paths."""

    def analyze_bbox_areas(
        min_area_threshold: float = 1000.0,
        min_rel_ratio: float = 0.005,
        top_k_smallest: int = 5,
    ) -> dict[str, Any]:
        """Parse COCO JSON, compute bbox areas, and flag suspiciously small boxes."""
        with annotations_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        img_dims = {
            img["id"]: (img["width"], img["height"], img["file_name"])
            for img in coco["images"]
        }
        cat_names = {c["id"]: c["name"] for c in coco["categories"]}

        records: list[dict[str, Any]] = []
        small_boxes: list[dict[str, Any]] = []

        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            bbox_area = float(w * h)
            iw, ih, fname = img_dims[ann["image_id"]]
            rel_ratio = bbox_area / float(max(1, iw * ih))
            rec = {
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "file_name": fname,
                "category": cat_names.get(ann["category_id"], "unknown"),
                "bbox_xywh": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "bbox_area_px": round(bbox_area, 2),
                "relative_image_ratio": round(rel_ratio, 6),
            }
            records.append(rec)
            if bbox_area < min_area_threshold or rel_ratio < min_rel_ratio:
                small_boxes.append(rec)

        areas = np.array([r["bbox_area_px"] for r in records], dtype=np.float64)
        smallest_sorted = sorted(records, key=lambda r: r["bbox_area_px"])[:top_k_smallest]

        return {
            "total_annotations": len(records),
            "area_stats_px": {
                "min": round(float(areas.min()), 2) if len(areas) else 0.0,
                "p25": round(float(np.percentile(areas, 25)), 2) if len(areas) else 0.0,
                "median": round(float(np.median(areas)), 2) if len(areas) else 0.0,
                "mean": round(float(areas.mean()), 2) if len(areas) else 0.0,
                "p90": round(float(np.percentile(areas, 90)), 2) if len(areas) else 0.0,
                "max": round(float(areas.max()), 2) if len(areas) else 0.0,
            },
            "suspiciously_small_count": len(small_boxes),
            "thresholds_used": {
                "min_area_threshold_px": min_area_threshold,
                "min_rel_ratio": min_rel_ratio,
            },
            "smallest_examples": smallest_sorted,
        }

    def analyze_class_imbalance() -> dict[str, Any]:
        """Parse COCO JSON and compute category counts, shares, and imbalance ratio."""
        with annotations_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        cat_names = {c["id"]: c["name"] for c in coco["categories"]}
        counts: dict[str, int] = {name: 0 for name in cat_names.values()}
        areas_by_cat: dict[str, list[float]] = {name: [] for name in cat_names.values()}

        for ann in coco["annotations"]:
            cname = cat_names.get(ann["category_id"], "unknown")
            counts[cname] = counts.get(cname, 0) + 1
            x, y, w, h = ann["bbox"]
            areas_by_cat.setdefault(cname, []).append(float(w * h))

        total = sum(counts.values())
        non_zero = [c for c in counts.values() if c > 0]
        imbalance_ratio = (
            round(max(non_zero) / min(non_zero), 2) if non_zero else float("inf")
        )

        breakdown = {}
        for cname, cnt in sorted(counts.items(), key=lambda kv: kv[1], reverse=True):
            arr = areas_by_cat[cname]
            breakdown[cname] = {
                "count": cnt,
                "percentage": round(100.0 * cnt / max(1, total), 2),
                "mean_bbox_area_px": round(float(np.mean(arr)), 2) if arr else 0.0,
            }

        return {
            "total_images": len(coco["images"]),
            "total_annotations": total,
            "imbalance_ratio_max_to_min": imbalance_ratio,
            "severity": (
                "HIGH" if imbalance_ratio >= 5.0 else "MODERATE" if imbalance_ratio >= 2.0 else "LOW"
            ),
            "category_breakdown": breakdown,
        }

    def inspect_training_metrics() -> dict[str, Any]:
        """Read training_metrics.json and summarize convergence, IoU, and overfitting."""
        if not metrics_path.exists():
            return {"error": f"Training metrics file not found: {metrics_path}"}
        with metrics_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        history = data.get("history", [])
        best_ep = data.get("best_epoch", 0)
        best_row = next((h for h in history if h["epoch"] == best_ep), history[-1] if history else {})
        last_row = history[-1] if history else {}
        gap = round(last_row.get("val_loss", 0.0) - last_row.get("train_loss", 0.0), 4)

        return {
            "model": data.get("model"),
            "trainable_parameters": data.get("trainable_parameters"),
            "device": data.get("device"),
            "epochs_completed": data.get("epochs_completed"),
            "best_epoch": best_ep,
            "best_val_loss": data.get("best_val_loss"),
            "early_stopped": data.get("early_stopped"),
            "best_epoch_metrics": best_row,
            "final_val_minus_train_loss_gap": gap,
        }

    return {
        "analyze_bbox_areas": {
            "fn": analyze_bbox_areas,
            "description": (
                "Parse COCO JSON annotations, compute bounding-box pixel areas and "
                "relative image ratios, and identify suspiciously small bounding boxes."
            ),
            "parameters": {
                "min_area_threshold": "float (default 1000.0 px^2)",
                "min_rel_ratio": "float (default 0.005)",
                "top_k_smallest": "int (default 5)",
            },
        },
        "analyze_class_imbalance": {
            "fn": analyze_class_imbalance,
            "description": (
                "Parse COCO JSON annotations and compute per-category counts, "
                "percentages, mean bbox area, and max-to-min imbalance ratio."
            ),
            "parameters": {},
        },
        "inspect_training_metrics": {
            "fn": inspect_training_metrics,
            "description": (
                "Inspect PyTorch training_metrics.json for best epoch, mask/box IoU, "
                "classification accuracy, early stopping, and train-vs-val loss gap."
            ),
            "parameters": {},
        },
    }


# ---------------------------------------------------------------------------
# Vector Store Ingestion & Retrieval (ChromaDB)
# ---------------------------------------------------------------------------


def build_auditor_vector_store(
    annotations_path: Path,
    metrics_path: Path,
    collection_name: str = "pcb_audit_rag",
) -> chromadb.Collection:
    """Chunk COCO JSON and training metrics into ChromaDB for RAG retrieval."""
    with annotations_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    client = chromadb.EphemeralClient()
    collection = client.get_or_create_collection(name=collection_name)

    docs: list[str] = []
    ids: list[str] = []
    metas: list[dict[str, Any]] = []

    cat_names = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    # Chunk 1: Dataset global summary
    docs.append(
        f"COCO Dataset Summary: {len(coco['images'])} images, "
        f"{len(coco['annotations'])} annotations, categories={list(cat_names.values())}."
    )
    ids.append("dataset_summary")
    metas.append({"source": "coco_summary"})

    # Chunks 2..N: Batched image + annotation chunks (10 images per chunk)
    images = coco["images"]
    batch_size = 10
    for start in range(0, len(images), batch_size):
        chunk_imgs = images[start : start + batch_size]
        lines = []
        for img in chunk_imgs:
            img_anns = anns_by_img.get(img["id"], [])
            ann_desc = ", ".join(
                f"{cat_names.get(a['category_id'], '?')}(area={a['area']}, bbox={a['bbox']})"
                for a in img_anns[:6]
            )
            lines.append(
                f"Image id={img['id']} ({img['file_name']}, {img['width']}x{img['height']}): "
                f"{len(img_anns)} annotations [{ann_desc}]"
            )
        docs.append("\n".join(lines))
        ids.append(f"coco_imgs_{start + 1}_{start + len(chunk_imgs)}")
        metas.append({"source": "coco_annotations"})

    # Training metrics chunks
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        docs.append(
            f"Training Run Summary: model={metrics.get('model')}, "
            f"params={metrics.get('trainable_parameters')}, device={metrics.get('device')}, "
            f"best_epoch={metrics.get('best_epoch')}, best_val_loss={metrics.get('best_val_loss')}, "
            f"early_stopped={metrics.get('early_stopped')}."
        )
        ids.append("training_summary")
        metas.append({"source": "training_metrics"})

        for row in metrics.get("history", []):
            docs.append(
                f"Epoch {row['epoch']}: train_loss={row['train_loss']}, val_loss={row['val_loss']}, "
                f"val_mask_iou={row['val_mask_iou']}, val_box_iou={row['val_box_iou']}, "
                f"val_cls_acc={row['val_cls_acc']}, lr={row['lr']}, is_best={row['is_best']}."
            )
            ids.append(f"epoch_{row['epoch']}")
            metas.append({"source": "training_epoch"})

    collection.add(documents=docs, ids=ids, metadatas=metas)
    logger.info("Ingested %d chunks into ChromaDB collection '%s'.", len(docs), collection_name)
    return collection


# ---------------------------------------------------------------------------
# Agentic RAG + Tool-Calling Loop (Ollama)
# ---------------------------------------------------------------------------


def _extract_tool_call(text: str) -> dict[str, Any] | None:
    """Extract a JSON tool_call object from LLM output if present."""
    match = re.search(r"\{[\s\S]*\"tool_call\"[\s\S]*\}", text)
    if not match:
        return None
    candidate = match.group(0)
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict) and "tool_call" in parsed:
            return parsed["tool_call"]
    except json.JSONDecodeError:
        return None
    return None


def call_ollama(
    messages: list[dict[str, str]],
    model: str = "llama3:latest",
    ollama_url: str = "http://localhost:11434/api/chat",
) -> str:
    """Send chat messages to local Ollama server and return assistant text."""
    resp = requests.post(
        ollama_url,
        json={"model": model, "messages": messages, "stream": False, "options": {"temperature": 0.1}},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def run_agentic_audit(
    query: str,
    collection: chromadb.Collection,
    tools: dict[str, dict[str, Any]],
    model: str = "llama3:latest",
    top_k: int = 4,
    max_tool_steps: int = 3,
) -> dict[str, Any]:
    """Execute RAG retrieval + multi-step tool calling for a user query."""
    retrieved = collection.query(query_texts=[query], n_results=top_k)
    chunk_ids = retrieved["ids"][0]
    chunk_docs = retrieved["documents"][0]

    rag_context = "\n\n".join(
        f"[{cid}]\n{doc}" for cid, doc in zip(chunk_ids, chunk_docs)
    )

    tool_specs = "\n".join(
        f"- {name}: {spec['description']} | params={spec['parameters']}"
        for name, spec in tools.items()
    )

    system_prompt = (
        "You are an AI Data & Model Auditor. You have access to retrieved RAG context "
        "from a COCO dataset and PyTorch training logs, plus Python analysis tools.\n\n"
        f"Available tools:\n{tool_specs}\n\n"
        "RULES:\n"
        "1. Retrieved RAG chunks only contain a partial subset of the dataset. Whenever the user "
        "asks for dataset-wide statistics, bounding-box areas, small boxes, class imbalance, or "
        "training metrics, you MUST call the appropriate tool FIRST by replying ONLY with valid JSON:\n"
        '{"tool_call": {"name": "analyze_bbox_areas", "arguments": {"min_area_threshold": 1000.0, "top_k_smallest": 5}}}\n'
        "2. After receiving TOOL_RESULT, you may call another tool or provide your final grounded "
        "answer citing exact numbers from TOOL_RESULT and chunk IDs like [dataset_summary].\n"
        "3. Never fabricate numbers or extrapolate from partial chunks."
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Retrieved RAG Context:\n{rag_context}\n\nUser Question: {query}",
        },
    ]

    tool_trace: list[dict[str, Any]] = []
    final_answer = ""

    for step in range(max_tool_steps + 1):
        reply = call_ollama(messages, model=model)
        tool_call = _extract_tool_call(reply)
        if tool_call is None:
            if step == 0 and not tool_trace:
                messages.append({"role": "assistant", "content": reply})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Retrieved chunks are only a partial sample. You MUST call a Python tool first. "
                            'Reply ONLY with JSON: {"tool_call": {"name": "<tool_name>", "arguments": {}}}'
                        ),
                    }
                )
                continue
            final_answer = reply.strip()
            break

        t_name = tool_call.get("name", "")
        t_args = tool_call.get("arguments", {}) or {}
        if t_name not in tools:
            tool_result: Any = {"error": f"Unknown tool: {t_name}"}
        else:
            fn: Callable[..., Any] = tools[t_name]["fn"]
            try:
                tool_result = fn(**t_args)
            except Exception as exc:
                tool_result = {"error": str(exc)}

        logger.info("Executed tool '%s' with args=%s", t_name, t_args)
        tool_trace.append({"tool": t_name, "arguments": t_args, "result": tool_result})

        messages.append({"role": "assistant", "content": reply})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"TOOL_RESULT ({t_name}):\n{json.dumps(tool_result, indent=2)}\n\n"
                    "Now either call another tool if needed or provide your final concise, grounded answer."
                ),
            }
        )
    else:
        final_answer = call_ollama(messages, model=model).strip()

    return {
        "query": query,
        "retrieved_chunk_ids": chunk_ids,
        "tool_calls": tool_trace,
        "answer": final_answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG Data Auditor with Tool Calling.")
    parser.add_argument("--annotations", type=Path, default=Path("data/annotations.json"))
    parser.add_argument("--metrics", type=Path, default=Path("logs/training_metrics.json"))
    parser.add_argument("--model", type=str, default="llama3:latest")
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--demo", action="store_true", help="Run two distinct tool-call demo scenarios.")
    args = parser.parse_args()

    collection = build_auditor_vector_store(args.annotations, args.metrics)
    tools = make_tools(args.annotations, args.metrics)

    queries = (
        [
            (
                "Identify any suspiciously small bounding boxes in the COCO dataset. "
                "Report the exact area statistics, threshold count, and smallest box examples."
            ),
            (
                "Audit the dataset for class imbalance across component categories and "
                "summarize how our custom CNN performed on validation IoU and accuracy."
            ),
        ]
        if args.demo or args.query is None
        else [args.query]
    )

    for idx, q in enumerate(queries, start=1):
        print("=" * 80)
        print(f"SCENARIO {idx}: {q}")
        result = run_agentic_audit(q, collection, tools, model=args.model)
        print(f"Retrieved Chunks: {result['retrieved_chunk_ids']}")
        print(f"Tool Calls Made: {[tc['tool'] for tc in result['tool_calls']]}")
        for tc in result["tool_calls"]:
            print(f"  -> {tc['tool']}({tc['arguments']}): {json.dumps(tc['result'], indent=2)[:600]}...")
        print(f"\nGrounded LLM Answer:\n{result['answer']}\n")


if __name__ == "__main__":
    main()
