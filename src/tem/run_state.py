from contextlib import contextmanager
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path


@contextmanager
def lock_output(out: Path):
    """Hold one process-level writer for the output directory."""
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / ".tem-run.lock"
    with lock_path.open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another TEM run is writing to {out}.") from exc
        yield lock_path
