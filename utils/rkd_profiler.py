import json
import os
import time

import torch


STAGES = (
    "grid_build",
    "neighbor_gather",
    "distance_topk",
    "exact_fallback",
    "rkd_solve",
)


def _percentile(values, quantile):
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * float(quantile)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _summarize(values):
    values = [float(value) for value in values]
    if not values:
        return {
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "total_ms": 0.0,
        }
    return {
        "mean_ms": sum(values) / len(values),
        "p50_ms": _percentile(values, 0.5),
        "p90_ms": _percentile(values, 0.9),
        "total_ms": sum(values),
    }


class RKDKNNProfiler:
    """CUDA-event profiler enabled only for selected RKD iterations."""

    def __init__(
        self,
        max_iterations=50,
        output_path=None,
        collect_candidate_counts=False,
    ):
        self.max_iterations = max(0, int(max_iterations))
        self.output_path = output_path
        self.collect_candidate_counts_enabled = bool(
            collect_candidate_counts
        )
        self.seen_iterations = set()
        self.iterations = []
        self.current = None

    def enabled(self):
        return len(self.iterations) < self.max_iterations

    def should_profile(self, iteration):
        return self.enabled() and int(iteration) not in self.seen_iterations

    def begin(
        self,
        iteration,
        n_total,
        n_active,
        num_queries,
        k,
        knn_mode,
    ):
        iteration = int(iteration)
        if not self.enabled() or iteration in self.seen_iterations:
            return False
        self.seen_iterations.add(iteration)
        self.current = {
            "iteration": iteration,
            "N_total": int(n_total),
            "N_act": int(n_active),
            "M": int(num_queries),
            "K": int(k),
            "knn_mode": knn_mode,
            "events": {stage: [] for stage in STAGES + ("total_knn", "total_rkd")},
            "open_events": {stage: [] for stage in STAGES + ("total_knn", "total_rkd")},
            "stage_peak_mib": {stage: [] for stage in STAGES + ("total_knn",)},
            "counts": {},
            "candidate_counts": [],
            "wall_start": time.perf_counter(),
        }
        self.record_start("total_rkd")
        return True

    def is_active(self):
        return self.current is not None

    def record_start(self, stage):
        if self.current is None:
            return
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.current["open_events"][stage].append(event)

    def record_end(self, stage):
        if self.current is None:
            return
        if not self.current["open_events"][stage]:
            return
        start = self.current["open_events"][stage].pop()
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.current["events"][stage].append((start, end))
        if stage in self.current["stage_peak_mib"]:
            self.current["stage_peak_mib"][stage].append(
                torch.cuda.max_memory_allocated() / (1024 ** 2)
            )

    def add_count(self, name, value):
        if self.current is None:
            return
        self.current["counts"][name] = (
            self.current["counts"].get(name, 0) + int(value)
        )

    def set_count(self, name, value):
        if self.current is None:
            return
        self.current["counts"][name] = int(value)

    def add_candidate_counts(self, counts):
        """Store one candidate-count vector without synchronizing the caller."""
        if self.current is None or not self.collect_candidate_counts_enabled:
            return
        self.current["candidate_counts"].append(
            counts.detach().to(dtype=torch.long).clone()
        )

    def finish(self):
        if self.current is None:
            return
        self.record_end("total_rkd")
        torch.cuda.synchronize()
        current = self.current
        all_events = [
            event
            for pairs in current["events"].values()
            for pair in pairs
            for event in pair
        ]
        for event in all_events:
            event.synchronize()

        stage_ms = {}
        for stage in STAGES + ("total_knn", "total_rkd"):
            stage_ms[stage] = sum(
                start.elapsed_time(end)
                for start, end in current["events"][stage]
            )
        stage_peak_mib = {
            stage: max(values, default=0.0)
            for stage, values in current["stage_peak_mib"].items()
        }
        candidate_counts = (
            torch.cat(current["candidate_counts"]).cpu()
            if current["candidate_counts"]
            else torch.empty(0, dtype=torch.long)
        )
        if candidate_counts.numel():
            candidate_count_summary = {
                "mean": float(candidate_counts.double().mean()),
                "p50": float(torch.quantile(candidate_counts.double(), 0.5)),
                "p90": float(torch.quantile(candidate_counts.double(), 0.9)),
                "p99": float(torch.quantile(candidate_counts.double(), 0.99)),
                "min": int(candidate_counts.min()),
                "max": int(candidate_counts.max()),
                "zero_fraction": float(
                    (candidate_counts == 0).double().mean()
                ),
                "below_k_fraction": float(
                    (candidate_counts < self.current["K"] - 1)
                    .double()
                    .mean()
                ),
            }
        else:
            candidate_count_summary = {
                "mean": 0.0,
                "p50": 0.0,
                "p90": 0.0,
                "p99": 0.0,
                "min": 0,
                "max": 0,
                "zero_fraction": 0.0,
                "below_k_fraction": 0.0,
            }
        record = {
            "iteration": current["iteration"],
            "N_total": current["N_total"],
            "N_act": current["N_act"],
            "M": current["M"],
            "K": current["K"],
            "knn_mode": current["knn_mode"],
            "counts": dict(current["counts"]),
            "exact_fallback_queries": current["counts"].get(
                "exact_fallback_queries", 0
            ),
            "exact_fallback_fraction": (
                current["counts"].get("exact_fallback_queries", 0)
                / current["M"]
                if current["M"] > 0
                else 0.0
            ),
            "stage_ms": stage_ms,
            "stage_peak_allocated_mib": stage_peak_mib,
            "candidate_count": candidate_count_summary,
            "knn_peak_allocated_mib": max(
                (
                    stage_peak_mib[stage]
                    for stage in STAGES + ("total_knn",)
                ),
                default=0.0,
            ),
            "iteration_wall_ms": (
                time.perf_counter() - current["wall_start"]
            )
            * 1000.0,
            "cache_hit_rate": "N/A",
        }
        self.iterations.append(record)
        self.current = None
        if len(self.iterations) >= self.max_iterations:
            self.write()

    def write(self):
        if not self.output_path:
            return
        directory = os.path.dirname(self.output_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        stage_summaries = {}
        stage_peak_max = {}
        for stage in STAGES + ("total_knn", "total_rkd"):
            stage_summaries[stage] = _summarize(
                record["stage_ms"].get(stage, 0.0)
                for record in self.iterations
            )
            stage_peak_max[stage] = max(
                (
                    record["stage_peak_allocated_mib"].get(stage, 0.0)
                    for record in self.iterations
                ),
                default=0.0,
            )
        total_knn_mean = stage_summaries["total_knn"]["mean_ms"]
        stage_share = {
            stage: (
                stage_summaries[stage]["mean_ms"] / total_knn_mean
                if total_knn_mean > 0.0
                else 0.0
            )
            for stage in STAGES
        }
        payload = {
            "enabled": True,
            "max_iterations": self.max_iterations,
            "completed_iterations": len(self.iterations),
            "cache_hit_rate": "N/A",
            "stage_summary": stage_summaries,
            "stage_mean_share_of_total_knn": stage_share,
            "stage_peak_allocated_mib": stage_peak_max,
            "knn_peak_allocated_mib": max(
                (
                    record["knn_peak_allocated_mib"]
                    for record in self.iterations
                ),
                default=0.0,
            ),
            "records": self.iterations,
        }
        temporary = self.output_path + ".tmp"
        with open(temporary, "w") as stream:
            json.dump(payload, stream, indent=2)
        os.replace(temporary, self.output_path)


def configure_rkd_profiler(
    coefficient,
    enabled,
    max_iterations,
    output_path,
):
    if enabled:
        coefficient.rkd_profiler = RKDKNNProfiler(
            max_iterations=max_iterations,
            output_path=output_path,
        )
    return coefficient
