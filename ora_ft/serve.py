"""Serve one checkpoint on one GPU to many simulator processes over a local socket, batching their requests.

    CUDA_VISIBLE_DEVICES=0 python -m ora_ft.serve --ckpt <dir> --socket /tmp/ora0.sock

Simulators use `ora_ft/client.py`, which needs only NumPy, so they can run in a benchmark's own environment.
"""

import argparse
import os
import queue
import threading
import time
import traceback
from multiprocessing.connection import Listener

from ora_ft.engine import OraEngine, Request


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--socket", required=True)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--wait-ms", type=float, default=15, help="how long a batch waits for more requests")
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--samples", type=int, default=1, help="chunks drawn and averaged at every step")
    p.add_argument("--medoid", action="store_true", help="take the drawn chunk closest to the others instead of their mean")
    p.add_argument("--adaptive", type=int, choices=(0, 1), default=None, help="raise the temperature while the same codes repeat")
    p.add_argument("--execute", type=int, default=None, help="steps executed before the next prediction (default: the whole chunk)")
    p.add_argument("--ensemble", type=float, default=None, help="average all predictions for a step, weighted exp(-x * age)")
    a = p.parse_args()
    engine = OraEngine(a.ckpt, temperature=a.temperature, max_batch=a.max_batch, samples=a.samples, adaptive=None if a.adaptive is None else bool(a.adaptive), medoid=a.medoid)
    info = dict(native=engine.native, markov=engine.markov, chunk=engine.config.chunk_size, execute=a.execute or engine.config.chunk_size, ensemble=a.ensemble, ckpt=a.ckpt)
    if os.path.exists(a.socket):
        os.unlink(a.socket)
    listener, inbox = Listener(a.socket, "AF_UNIX", backlog=256), queue.Queue()

    def client(conn) -> None:
        sessions = set()
        try:
            while True:
                message = conn.recv()
                if message["op"] == "info":
                    conn.send(info)
                    continue
                sessions.add(message["session"])
                done = threading.Event()
                box = {}
                inbox.put((message, done, box))
                done.wait()
                conn.send(box)
        except (EOFError, ConnectionResetError, BrokenPipeError):
            inbox.put((dict(op="end", sessions=sessions), None, None))

    def accept() -> None:
        while True:
            threading.Thread(target=client, args=(listener.accept(),), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    print(f"serving {a.ckpt} at {a.socket}", flush=True)
    served, batches, busy, t_report = 0, 0, 0.0, time.time()
    while True:
        items = [inbox.get()]
        deadline = time.time() + a.wait_ms / 1000
        while len(items) < a.max_batch:
            try:
                items.append(inbox.get(timeout=max(0.0, deadline - time.time())))
            except queue.Empty:
                break
        for message, done, _ in items:
            if done is None:
                for s in message["sessions"]:
                    engine.end(s)
        work = [i for i in items if i[1] is not None]
        if not work:
            continue
        t0 = time.time()
        try:
            answers = engine.step([Request(**{k: v for k, v in m.items() if k != "op"}) for m, _, _ in work])
            for (_, done, box), (chunk, codes) in zip(work, answers, strict=True):
                box.update(chunk=chunk, codes=codes)
                done.set()
        except Exception as error:
            traceback.print_exc()
            for _, done, box in work:
                box.update(error=f"{type(error).__name__}: {error}")
                done.set()
        served, batches, busy = served + len(work), batches + 1, busy + time.time() - t0
        if time.time() - t_report > 60:
            print(f"{served} steps, mean batch {served / batches:.1f}, {busy / batches:.2f}s per batch, busy {100 * busy / (time.time() - t_report):.0f}%", flush=True)
            served, batches, busy, t_report = 0, 0, 0.0, time.time()


if __name__ == "__main__":
    main()
