import time, random
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import mas_agents as ag
from mas_agents import parse_verdict
from mas_sandbox import run_tests, extract_code
from mas_rl import ACTIONS, ACCEPT, RETRY, REPLAN, STOP, valid_actions

# coefficients used for the *reported* reward so that all systems are scored identically
STD_PASS, STD_CALL, STD_TIMEOUT = 10.0, 0.5, 2.0


def fmt_test(res):
    s = "%s (%d/%d tests passed)" % (res["status"], res["passed"], res["total"])
    return s + (" - " + res["error"] if res.get("error") else "")


def describe_feedback(res):
    # Short failure description for the Solver. It never contains the assert statements.
    st = res["status"]
    if st == "PASS":
        return "All tests passed."
    if st == "SYNTAX":
        return "The code has a syntax error: " + res.get("error", "")
    if st == "RUNTIME":
        return "The code raised an exception while running: " + res.get("error", "")
    if st == "TIMEOUT":
        return "The code exceeded the time limit (possible infinite loop or an algorithm that is too slow)."
    return "The code runs but returns wrong results: %d of %d hidden tests passed." % (res["passed"], res["total"])


class Workflow:
    # The ORCHESTRATOR (plain Python, not an LLM).
    # reset(task)  -> Planner -> Solver -> Test -> Reviewer  (first pass, 3 LLM calls)
    # step(action) -> one corrective action chosen by a policy (fixed rule or Q-Learning)
    def __init__(self, llm, max_retries=3, call_cost=0.5, timeout_cost=2.0, pass_reward=10.0,
                 per_test_timeout=2.0):
        self.llm, self.max_retries = llm, max_retries
        self.call_cost, self.timeout_cost, self.pass_reward = call_cost, timeout_cost, pass_reward
        self.per_test_timeout = per_test_timeout

    # ---------------------------------------------------------------- bookkeeping helpers
    def _log(self, agent, text, seconds=0.0):
        self.trace.append({"agent": agent, "text": text, "seconds": seconds})

    def _tick(self, latency):
        self.calls += 1
        self.llm_time += latency

    def _plan(self, prev_plan=None, feedback=None):
        text, lat = ag.run_planner(self.llm, self.task, prev_plan, feedback)
        self._tick(lat); self._log("Planner", text, lat)
        return text

    def _solve(self, plan, prev_code=None, feedback=None, review=None):
        text, lat = ag.run_solver(self.llm, self.task, plan, prev_code, feedback, review)
        self._tick(lat)
        code = extract_code(text)
        self._log("Solver", code, lat)
        return code

    def _test(self, code):
        res = run_tests(code, self.task["tests"], self.task.get("setup", ""), self.per_test_timeout)
        self.exec_time += res["seconds"]
        self.timeouts += res["timeouts"]
        self._log("Test runner", fmt_test(res), res["seconds"])
        return res

    def _review(self, plan, code):
        text, lat = ag.run_reviewer(self.llm, self.task, plan, code)
        self._tick(lat)
        self.review_text = text
        self._log("Reviewer", text, lat)
        return parse_verdict(text)

    # ---------------------------------------------------------------- environment interface
    def reset(self, task):
        self.task = task
        self.calls, self.llm_time, self.exec_time, self.timeouts = 0, 0.0, 0.0, 0
        self.retries, self.actions, self.trace, self.done = 0, [], [], False
        self.plan = self._plan()
        self.code = self._solve(self.plan)
        self.test = self._test(self.code)
        self.verdict = self._review(self.plan, self.code)
        self.first = {"success": self.test["status"] == "PASS"}
        self.calls_first = self.calls
        self.reward = -self.timeout_cost * self.timeouts     # first-pass timeouts: same for every policy
        return self.state()

    def state(self):
        return (self.verdict, self.test["status"], self.retries)

    def valid(self):
        return valid_actions(self.state(), self.max_retries)

    def step(self, action):
        assert action in self.valid(), "invalid action %s in state %s" % (ACTIONS[action], self.state())
        self.actions.append(ACTIONS[action])
        if action in (ACCEPT, STOP):
            P = self.test["passed"] / max(1, self.test["total"])
            r = self.pass_reward * P
            self.reward += r
            self.done = True
            self._log("Orchestrator", "%s -> final result: %s" % (ACTIONS[action], fmt_test(self.test)))
            return r, True, self.state()
        c0, t0 = self.calls, self.timeouts
        self.retries += 1
        fb = describe_feedback(self.test)
        if action == REPLAN:
            self.plan = self._plan(prev_plan=self.plan, feedback=fb)
        self.code = self._solve(self.plan, prev_code=self.code, feedback=fb, review=self.review_text)
        self.test = self._test(self.code)
        self.verdict = self._review(self.plan, self.code)
        r = -self.call_cost * (self.calls - c0) - self.timeout_cost * (self.timeouts - t0)
        self.reward += r
        return r, False, self.state()

    def summary(self):
        P = self.test["passed"] / max(1, self.test["total"])
        extra = self.calls - self.calls_first
        return {"task_id": self.task["task_id"], "success": self.test["status"] == "PASS",
                "first_pass_success": self.first["success"], "final_status": self.test["status"],
                "passed": self.test["passed"], "total": self.test["total"],
                "calls": self.calls, "time_s": self.llm_time + self.exec_time,
                "timeouts": self.timeouts, "retries": self.retries, "actions": ">".join(self.actions),
                "reward": self.reward,                                   # with this workflow's coefficients
                "reward_std": STD_PASS * P - STD_CALL * extra - STD_TIMEOUT * self.timeouts}


# ------------------------------------------------------------------- policies
def fixed_policy(state, valid):
    # Experiment B: accept when tests pass, otherwise always send the code back to the Solver, then stop.
    if ACCEPT in valid: return ACCEPT
    if RETRY in valid: return RETRY
    return STOP


class QPolicy:
    # Experiment C: greedy policy read from the learned Q-table.
    def __init__(self, ctrl, greedy=True):
        self.ctrl, self.greedy, self.last_note = ctrl, greedy, ""

    def __call__(self, state, valid):
        a = self.ctrl.select(state, valid, greedy=self.greedy)
        row = self.ctrl.q_values(state)
        self.last_note = "Q-values: " + ", ".join("%s=%.2f" % (ACTIONS[i], row[i]) for i in valid)
        return a


def run_episode(wf, task, choose, on_transition=None):
    s = wf.reset(task)
    while True:
        valid = valid_actions(s, wf.max_retries)
        a = choose(s, valid)
        wf._log("Controller", "state=%s | %s | action=%s" % (s, getattr(choose, "last_note", ""), ACTIONS[a]))
        r, done, s2 = wf.step(a)
        valid2 = [] if done else valid_actions(s2, wf.max_retries)
        if on_transition:
            on_transition(s, a, r, s2, done, valid2)
        s = s2
        if done:
            return wf.summary()


# ------------------------------------------------------------------- training / evaluation loops
def train_controller(ctrl, wf, tasks, episodes, seed=42, desc="training"):
    rng = random.Random(seed)
    order, logs = [], []
    for ep in tqdm(range(episodes), desc=desc):
        if not order:
            order = list(range(len(tasks)))
            rng.shuffle(order)
        task = tasks[order.pop()]
        eps_used = ctrl.epsilon
        res = run_episode(wf, task, lambda s, v: ctrl.select(s, v),
                          on_transition=lambda s, a, r, s2, d, v2: ctrl.update(s, a, r, s2, d, v2))
        ctrl.decay()
        logs.append({"episode": ep + 1, "task_id": res["task_id"], "reward": res["reward"],
                     "reward_std": res["reward_std"], "success": res["success"],
                     "first_pass_success": res["first_pass_success"], "calls": res["calls"],
                     "epsilon": eps_used})
        if (ep + 1) % 25 == 0:
            wf.llm.save_cache()
    wf.llm.save_cache()
    return pd.DataFrame(logs)


def evaluate_policy(wf, tasks, choose, desc="evaluating"):
    rows = [run_episode(wf, t, choose) for t in tqdm(tasks, desc=desc)]
    wf.llm.save_cache()
    return pd.DataFrame(rows)


def run_single_solver(llm, task, per_test_timeout=2.0):
    # Experiment A: the Solver alone - no plan, no review, no correction.
    text, lat = ag.run_solver(llm, task, plan=None)
    code = extract_code(text)
    res = run_tests(code, task["tests"], task.get("setup", ""), per_test_timeout)
    P = res["passed"] / max(1, res["total"])
    r = STD_PASS * P - STD_TIMEOUT * res["timeouts"]
    return {"task_id": task["task_id"], "success": res["status"] == "PASS",
            "first_pass_success": res["status"] == "PASS", "final_status": res["status"],
            "passed": res["passed"], "total": res["total"], "calls": 1, "time_s": lat + res["seconds"],
            "timeouts": res["timeouts"], "retries": 0, "actions": "SOLVER_ONLY",
            "reward": r, "reward_std": r}


def evaluate_single(llm, tasks, per_test_timeout=2.0, desc="single Qwen"):
    rows = [run_single_solver(llm, t, per_test_timeout) for t in tqdm(tasks, desc=desc)]
    llm.save_cache()
    return pd.DataFrame(rows)


def summarize(df, name):
    return {"system": name, "n_tasks": len(df),
            "success_rate_%": 100.0 * df["success"].mean(),
            "first_pass_success_%": 100.0 * df["first_pass_success"].mean(),
            "test_pass_rate_%": 100.0 * df["passed"].sum() / max(1, df["total"].sum()),
            "avg_reward": df["reward_std"].mean(),
            "avg_time_s": df["time_s"].mean(),
            "avg_llm_calls": df["calls"].mean()}


# ------------------------------------------------------------------- batched cache warm-up (speed only)
def warm_first_pass(llm, tasks, batch_size=6):
    # Pre-compute Planner -> Solver -> Reviewer outputs for many tasks in batches. Uses exactly the same
    # prompts as Workflow.reset, so the workflow later hits the cache.
    mnt = ag.MAX_NEW_TOKENS
    pm = [ag.planner_messages(t) for t in tasks]
    llm.prefill("planner", pm, mnt["planner"], batch_size)
    plans = [llm.chat("planner", m, mnt["planner"])[0] for m in pm]
    sm = [ag.solver_messages(t, p) for t, p in zip(tasks, plans)]
    llm.prefill("solver", sm, mnt["solver"], batch_size)
    codes = [extract_code(llm.chat("solver", m, mnt["solver"])[0]) for m in sm]
    rm = [ag.reviewer_messages(t, p, c) for t, p, c in zip(tasks, plans, codes)]
    llm.prefill("reviewer", rm, mnt["reviewer"], batch_size)


def warm_single(llm, tasks, batch_size=6):
    sm = [ag.solver_messages(t, None) for t in tasks]
    llm.prefill("solver", sm, ag.MAX_NEW_TOKENS["solver"], batch_size)
