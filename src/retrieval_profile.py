from threading import Event, Thread
from time import perf_counter

import psutil


def profile(operation):
    process = psutil.Process()
    peak = process.memory_info().rss
    done = Event()

    def monitor():
        nonlocal peak
        while not done.wait(0.1):
            peak = max(peak, process.memory_info().rss)

    thread = Thread(target=monitor)
    thread.start()
    started = perf_counter()
    try:
        result = operation()
    finally:
        done.set()
        thread.join()
    return result, {"seconds": perf_counter()-started, "peak_rss_bytes": peak}
