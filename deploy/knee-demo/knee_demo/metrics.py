"""In-memory operational metrics for the physiotherapist-only GET /v1/metrics.

Only route templates (for example /v1/sessions/{identifier}), methods, status codes and
durations are kept. No identifiers, usernames, file names or query strings are stored.
Counters reset when the process restarts; this is a demo-sized monitor, not a time-series store.
"""
import json
import threading
import time
from collections import Counter, deque

LATENCY_WINDOW = 2000


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


class RequestMetrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.time()
        self.by_route = Counter()
        self.by_class = Counter()
        self.latencies = deque(maxlen=LATENCY_WINDOW)

    def record(self, method, route, status, duration_ms):
        with self.lock:
            self.by_route[(method, route, status)] += 1
            self.by_class[f"{status // 100}xx"] += 1
            self.latencies.append(duration_ms)

    def snapshot(self):
        with self.lock:
            latencies = list(self.latencies)
            by_route = dict(self.by_route)
            by_class = dict(self.by_class)
        total = sum(by_class.values())
        return {
            "uptime_seconds": round(time.time() - self.started),
            "total": total,
            "by_status_class": {key: by_class.get(key, 0) for key in ["2xx", "3xx", "4xx", "5xx"]},
            "server_error_rate": round(by_class.get("5xx", 0) / total, 4) if total else 0.0,
            "latency_ms": {"window": len(latencies), "p50": percentile(latencies, 0.50),
                           "p95": percentile(latencies, 0.95), "max": max(latencies) if latencies else None},
            "by_route": [{"method": method, "route": route, "status": status, "count": count}
                         for (method, route, status), count in sorted(by_route.items())],
        }


def job_metrics(repository):
    """Session/job state read from SQLite, so it survives restarts."""
    by_status = {row["status"]: row["n"] for row in
                 repository.all("SELECT status,count(*) AS n FROM sessions GROUP BY status")}
    queue = repository.one("SELECT count(*) AS n FROM sessions WHERE job_state='queued'")["n"]
    running = repository.one("SELECT count(*) AS n FROM sessions WHERE job_state='running'")["n"]
    waits = [row["wait"] for row in repository.all(
        "SELECT run_at-queued_at AS wait FROM sessions WHERE run_at IS NOT NULL AND queued_at IS NOT NULL "
        "ORDER BY run_at DESC LIMIT ?", (LATENCY_WINDOW,))]
    finished = by_status.get("ready", 0) + by_status.get("failed", 0) + by_status.get("rejected", 0)
    return {
        "sessions_by_status": by_status,
        "queue_depth": queue,
        "running": running,
        "finished": finished,
        "failure_rate": round(by_status.get("failed", 0) / finished, 4) if finished else 0.0,
        "queue_wait_seconds": {"p50": round(percentile(waits, 0.50), 3) if waits else None,
                               "p95": round(percentile(waits, 0.95), 3) if waits else None},
    }


RECENT_SESSIONS = 10


def reference_uncertain_rate(release_dir):
    """Share of segments the approved model declined on its held-out test recordings, from the release evidence."""
    try:
        with open(release_dir / "evidence" / "evaluation.json", encoding="utf-8") as handle:
            evidence = json.load(handle)
        coverage = next(value["coverage"] for key, value in evidence.items()
                        if key.startswith("test_") and isinstance(value, dict) and "coverage" in value)
        return round(1 - float(coverage), 4)
    except (OSError, ValueError, StopIteration, KeyError, TypeError):
        return None


def model_behaviour(repository, reference_rate=None, recent=RECENT_SESSIONS):
    """How the model answered on the most recent analysed sessions: no labels exist in use, so watch its behaviour."""
    sessions = [row["id"] for row in repository.all(
        "SELECT id FROM sessions WHERE status='ready' ORDER BY COALESCE(run_at,0) DESC, created_at DESC LIMIT ?", (recent,))]
    mix = Counter()
    uncertain = total = 0
    if sessions:
        marks = ",".join("?" * len(sessions))
        for row in repository.all(f"SELECT payload FROM predictions WHERE session_id IN ({marks})", sessions):
            exercise = json.loads(row["payload"])["exercise"]
            total += 1
            if exercise["status"] == "abstained":
                uncertain += 1
            else:
                mix[exercise["label"]] += 1
    return {"sessions": len(sessions), "segments": total,
            "uncertain_rate": round(uncertain / total, 4) if total else None,
            "reference_uncertain_rate": reference_rate,
            "exercise_mix": dict(sorted(mix.items()))}
