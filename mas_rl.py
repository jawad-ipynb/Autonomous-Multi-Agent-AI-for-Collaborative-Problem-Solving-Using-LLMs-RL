import json, random
import numpy as np

ACTIONS = ["ACCEPT_AND_FINISH", "RETRY_SOLVER", "REPLAN_THEN_SOLVE", "STOP_FAILURE"]
ACCEPT, RETRY, REPLAN, STOP = 0, 1, 2, 3
STATUSES = ["PASS", "WRONG", "RUNTIME", "SYNTAX", "TIMEOUT"]
REVIEWS = ["APPROVE", "REJECT"]


def valid_actions(state, max_retries):
    # state = (reviewer_verdict, test_status, retries_used)
    review, status, retries = state
    if status == "PASS":
        return [ACCEPT]
    if retries >= max_retries:
        return [STOP]
    return [RETRY, REPLAN, STOP]


def eps_decay_for(n_episodes, eps_start=1.0, eps_min=0.05, reach_fraction=0.7):
    # multiplicative decay so that epsilon reaches eps_min after reach_fraction of the episodes
    steps = max(1, int(reach_fraction * n_episodes))
    return (eps_min / eps_start) ** (1.0 / steps)


class QLearningController:
    # Tabular Q-Learning:  Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max_a' Q(s',a') - Q(s,a) ]
    def __init__(self, alpha=0.10, gamma=0.90, eps_start=1.0, eps_min=0.05, eps_decay=0.995,
                 max_retries=3, seed=42):
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_min, self.eps_decay = eps_start, eps_min, eps_decay
        self.epsilon = eps_start
        self.max_retries = max_retries
        self.seed = seed
        self.rng = random.Random(seed)
        self.q = {}
        self.visits = {}
        self.n_updates = 0

    def _row(self, s):
        if s not in self.q:
            self.q[s] = np.zeros(len(ACTIONS))
            self.visits[s] = np.zeros(len(ACTIONS), dtype=int)
        return self.q[s]

    def q_values(self, s):
        return self._row(s).copy()

    def best_action(self, s, valid):
        row = self._row(s)
        # ties are broken in favour of the lower action id (ACCEPT < RETRY < REPLAN < STOP)
        return max(valid, key=lambda a: (row[a], -a))

    def select(self, s, valid, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return self.rng.choice(valid)
        return self.best_action(s, valid)

    def update(self, s, a, r, s2, done, valid2):
        row = self._row(s)
        target = r
        if not done and valid2:
            row2 = self._row(s2)
            target = r + self.gamma * max(row2[v] for v in valid2)
        row[a] += self.alpha * (target - row[a])
        self.visits[s][a] += 1
        self.n_updates += 1

    def decay(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    # ------------------------------------------------------------ persistence
    def save(self, path):
        data = {"meta": dict(alpha=self.alpha, gamma=self.gamma, eps_start=self.eps_start,
                             eps_min=self.eps_min, eps_decay=self.eps_decay, max_retries=self.max_retries,
                             seed=self.seed, n_updates=self.n_updates),
                "actions": ACTIONS,
                "q": {"|".join(map(str, k)): [float(x) for x in v] for k, v in self.q.items()},
                "visits": {"|".join(map(str, k)): [int(x) for x in v] for k, v in self.visits.items()}}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            data = json.load(f)
        m = data["meta"]
        c = cls(alpha=m["alpha"], gamma=m["gamma"], eps_start=m["eps_start"], eps_min=m["eps_min"],
                eps_decay=m["eps_decay"], max_retries=m["max_retries"], seed=m["seed"])
        c.n_updates = m.get("n_updates", 0)
        for k, v in data["q"].items():
            r, st, n = k.split("|")
            key = (r, st, int(n))
            c.q[key] = np.array(v, dtype=float)
            c.visits[key] = np.array(data["visits"].get(k, [0] * len(ACTIONS)), dtype=int)
        c.epsilon = c.eps_min          # a loaded controller is used for inference
        return c
