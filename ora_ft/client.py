"""Client of `ora_ft.serve`. Standard library and NumPy only; loadable by path from any Python 3.8+ environment."""

import time
import uuid
from multiprocessing.connection import Client

import numpy as np


def combine(plans, t, execute, ensemble):
    """The next `execute` actions from step t on. `plans` holds (first step, chunk), newest last; with `ensemble` every action is
    the mean of all chunks that cover its step, weighted exp(-ensemble * age)."""
    out = []
    for step in range(t, t + execute):
        if ensemble is None:
            out.append(plans[-1][1][step - plans[-1][0]])
            continue
        own = [(step - s, c[step - s]) for s, c in plans if step - s < len(c)]
        weights = np.exp(-ensemble * np.array([age for age, _ in own]))
        out.append((weights[:, None] * np.stack([a for _, a in own])).sum(0) / weights.sum())
    return np.stack(out)


class OraClient:
    """Asks the server for actions. The caller executes all actions it gets before it asks again (`info["execute"]` steps)."""

    def __init__(self, socket, wait=600):
        deadline = time.time() + wait
        while True:
            try:
                self.conn = Client(socket, "AF_UNIX")
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.time() > deadline:
                    raise
                time.sleep(2)
        self.conn.send({"op": "info"})
        self.info = self.conn.recv()
        self.session = uuid.uuid4().hex
        self.reset()

    def reset(self):
        self.fresh, self.plans, self.t = True, [], 0

    def act(self, obs, task, forced=None, seed=None):
        """`obs` is LIBERO's observation dictionary. Returns the actions to execute and the action codes of this step."""
        return self.request([obs[k][::-1, ::-1] for k in ("agentview_image", "robot0_eye_in_hand_image")], libero_state(obs), task, forced, seed)

    def request(self, images, state, task, forced=None, seed=None):
        """Any benchmark: images (H, W, 3) uint8 in the order and orientation of the training data's cameras."""
        self.conn.send(dict(op="act", session=self.session, reset=self.fresh, task=task, forced=forced, seed=seed,
                            images=tuple(np.ascontiguousarray(i) for i in images), state=np.asarray(state, dtype=np.float32)))
        self.fresh = False
        answer = self.conn.recv()
        if "error" in answer:
            raise RuntimeError("policy server: " + answer["error"])
        chunk, execute = np.asarray(answer["chunk"]), self.info["execute"]
        self.plans = [(s, c) for s, c in self.plans if s + len(c) > self.t] + [(self.t, chunk)]
        actions = combine(self.plans, self.t, execute, self.info["ensemble"])
        self.t += execute
        return actions, list(answer["codes"])


def libero_state(obs):
    quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float64)
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = np.sqrt(1.0 - w * w)
    rotation = np.zeros(3) if np.isclose(den, 0.0) else quat[:3] * 2.0 * np.arccos(w) / den
    return np.concatenate([obs["robot0_eef_pos"], rotation, obs["robot0_gripper_qpos"]]).astype(np.float32)
