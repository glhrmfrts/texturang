from __future__ import annotations

import multiprocessing as mp
import queue
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from texturang.model import (
    ProjectAsset,
    ProjectPalette,
    TextureGraph,
    collect_referenced_asset_ids,
)
from texturang.nodes import evaluate_graph


@dataclass
class RenderJob:
    texture_id: str
    revision: int
    graph_dict: Dict[str, Any]
    preview_size: int = 56
    override_width: Optional[int] = None
    override_height: Optional[int] = None
    is_fast_preview: bool = False


@dataclass
class RenderResult:
    texture_id: str
    revision: int
    rgb_bytes: bytes
    width: int
    height: int
    node_previews: Dict[str, bytes]
    preview_size: int
    elapsed_ms: float
    is_fast_preview: bool = False
    error: Optional[str] = None


def _worker_process_loop(task_queue: mp.Queue, result_queue: mp.Queue) -> None:
    """
    Background multiprocessing worker loop.
    Automatically coalesces queued jobs for the same texture_id so rapid UI edits
    always evaluate the newest revision without backlog lag.
    """
    while True:
        try:
            first_item = task_queue.get()
        except (EOFError, OSError, KeyboardInterrupt):
            break

        if first_item is None:
            break

        # Drain any additional pending items in this worker's queue and keep only the latest per texture_id
        latest_by_tex: Dict[str, RenderJob] = {first_item.texture_id: first_item}
        shutdown = False
        while True:
            try:
                nxt = task_queue.get_nowait()
                if nxt is None:
                    shutdown = True
                    break
                latest_by_tex[nxt.texture_id] = nxt
            except queue.Empty:
                break

        if shutdown:
            break

        for job in latest_by_tex.values():
            t0 = time.perf_counter()
            try:
                rgb_bytes, w, h, node_previews, psize = evaluate_graph(
                    job.graph_dict,
                    preview_size=job.preview_size,
                    override_width=job.override_width,
                    override_height=job.override_height,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                result_queue.put(
                    RenderResult(
                        texture_id=job.texture_id,
                        revision=job.revision,
                        rgb_bytes=rgb_bytes,
                        width=w,
                        height=h,
                        node_previews=node_previews,
                        preview_size=psize,
                        elapsed_ms=elapsed_ms,
                        is_fast_preview=job.is_fast_preview,
                    )
                )
            except Exception as exc:
                traceback.print_exc()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                result_queue.put(
                    RenderResult(
                        texture_id=job.texture_id,
                        revision=job.revision,
                        rgb_bytes=b"",
                        width=0,
                        height=0,
                        node_previews={},
                        preview_size=job.preview_size,
                        elapsed_ms=elapsed_ms,
                        is_fast_preview=job.is_fast_preview,
                        error=str(exc),
                    )
                )


class BackgroundRebuildManager:
    """
    Manages a pool of background multiprocessing worker processes so texture
    rebuilds never block the Pygame UI thread.
    """

    def __init__(self, num_workers: int = 2) -> None:
        self.ctx = mp.get_context("spawn")
        self.num_workers = max(1, num_workers)
        self.task_queues: List[mp.Queue] = [self.ctx.Queue() for _ in range(self.num_workers)]
        self.result_queue: mp.Queue = self.ctx.Queue()
        self.workers: List[mp.Process] = []
        self.pending_revisions: Dict[str, int] = {}
        self.last_elapsed_ms: float = 0.0
        self.fps: int = 30  # Timeline FPS injected into every render job
        self._rr_index: int = 0
        self._tex_worker_map: Dict[str, int] = {}

        for i in range(self.num_workers):
            p = self.ctx.Process(
                target=_worker_process_loop,
                args=(self.task_queues[i], self.result_queue),
                name=f"TexturangWorker-{i}",
                daemon=True,
            )
            p.start()
            self.workers.append(p)

    def _get_queue_for_texture(self, texture_id: str) -> mp.Queue:
        if texture_id not in self._tex_worker_map:
            self._tex_worker_map[texture_id] = self._rr_index % self.num_workers
            self._rr_index += 1
        return self.task_queues[self._tex_worker_map[texture_id]]

    @property
    def is_busy(self) -> bool:
        return len(self.pending_revisions) > 0

    def request_rebuild(
        self,
        graph: TextureGraph,
        fast_preview_first: bool = False,
        palettes: Optional[List[ProjectPalette]] = None,
        subgraphs: Optional[List[TextureGraph]] = None,
        assets: Optional[List[ProjectAsset]] = None,
    ) -> None:
        """Enqueues a non-blocking background rebuild of the given TextureGraph."""
        graph_dict = graph.to_dict()
        graph_dict["fps"] = int(getattr(self, "fps", 30))
        if palettes is not None:
            graph_dict["palettes"] = [p.to_dict() for p in palettes]
        sub_dicts: List[Dict[str, Any]] = []
        if subgraphs is not None:
            sub_dicts = [s.to_dict() for s in subgraphs if getattr(s, "is_subgraph", False)]
            graph_dict["subgraphs"] = sub_dicts
        if assets:
            ref_ids = collect_referenced_asset_ids([graph_dict] + sub_dicts)
            if ref_ids:
                graph_dict["assets"] = [a.to_dict() for a in assets if a.id in ref_ids]
        self.pending_revisions[graph.id] = graph.revision
        q = self._get_queue_for_texture(graph.id)

        if fast_preview_first and (graph.width > 256 or graph.height > 256):
            max_dim = max(1, max(graph.width, graph.height))
            prev_w = max(16, int(round(128.0 * graph.width / max_dim)))
            prev_h = max(16, int(round(128.0 * graph.height / max_dim)))
            q.put(
                RenderJob(
                    texture_id=graph.id,
                    revision=graph.revision,
                    graph_dict=graph_dict,
                    preview_size=56,
                    override_width=prev_w,
                    override_height=prev_h,
                    is_fast_preview=True,
                )
            )

        q.put(
            RenderJob(
                texture_id=graph.id,
                revision=graph.revision,
                graph_dict=graph_dict,
                preview_size=56,
                is_fast_preview=False,
            )
        )

    def poll_results(self) -> List[RenderResult]:
        """Non-blocking poll called once per UI frame."""
        results: List[RenderResult] = []
        while True:
            try:
                res: RenderResult = self.result_queue.get_nowait()
                results.append(res)
                if not res.is_fast_preview:
                    self.last_elapsed_ms = res.elapsed_ms
                    if self.pending_revisions.get(res.texture_id) == res.revision:
                        self.pending_revisions.pop(res.texture_id, None)
            except queue.Empty:
                break
        return results

    def shutdown(self) -> None:
        for q in self.task_queues:
            try:
                q.put_nowait(None)
            except Exception:
                pass
        for p in self.workers:
            if p.is_alive():
                p.join(timeout=0.5)
                if p.is_alive():
                    p.terminate()
        for q in (*self.task_queues, self.result_queue):
            try:
                q.close()
                q.cancel_join_thread()
            except Exception:
                pass
