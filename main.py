# Multi-Agent LLM + Q-Learning on MBPP (converted from the notebook)
# Run the whole file:  python main.py
# Or run cell by cell with "Run Cell" above each "# %%" (needs the Python + Jupyter extensions).

# %% Setup
import sys
import matplotlib
if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")        # plain terminal run: save figures without pausing on windows
try:
    from IPython.display import display
except ImportError:
    display = print
if "ipykernel" not in sys.modules:
    display = lambda obj: print(obj.to_string() if hasattr(obj, "to_string") else obj)

# %% 1–2. Environment, GPU check and configuration
import os
os.environ.setdefault("USE_TF", "0")      # transformers: ignore TensorFlow (not used here; avoids protobuf conflicts)
os.environ.setdefault("USE_TORCH", "1")
import os, sys, json, random, time, gc
import numpy as np
import torch

# ---------------------------------------------------------------- hardware
print("PyTorch:", torch.__version__)
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    GPU_GB = props.total_memory / 1024**3
    print(f"GPU: {props.name} | memory: {GPU_GB:.1f} GB")
else:
    GPU_GB = 0.0
    print("WARNING: no CUDA GPU detected. Install the CUDA build of PyTorch (see README). CPU inference is far too slow.")

# ---------------------------------------------------------------- run size
RUN_MODE = "smoke"      # "smoke" (pipeline check) | "demo" (meaningful, hours) | "full" (everything)
SIZES = {
    "smoke": dict(train=10,  eval=8,  test=10,  episodes=60),
    "demo":  dict(train=100, eval=40, test=100, episodes=400),
    "full":  dict(train=374, eval=90, test=500, episodes=2000),
}
SIZE = SIZES[RUN_MODE]

# ---------------------------------------------------------------- reproducibility
SEED = 42
def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
set_seed()

# ---------------------------------------------------------------- Q-learning / reward settings (initial values from the brief)
ALPHA, GAMMA = 0.10, 0.90
EPS_START, EPS_MIN = 1.00, 0.05
MAX_RETRIES = 3
PASS_REWARD, CALL_COST, TIMEOUT_COST = 10.0, 0.5, 2.0     # R = 10*P - 0.5*C - 2*T

# ---------------------------------------------------------------- LLM / sandbox settings
SHOW_EXAMPLE_TEST = False     # True = also show the first assert to the agents (standard MBPP protocol)
USE_4BIT = "auto"             # "auto" -> 4-bit only if GPU memory < 10 GB; or True / False
BATCH_SIZE = 1               # batched generation for the first pass
PER_TEST_TIMEOUT = 2.0        # seconds per assert

# ---------------------------------------------------------------- storage
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
CACHE_PATH = os.path.join(RESULTS_DIR, "llm_cache.json")
print(f"RUN_MODE={RUN_MODE} -> {SIZE}\nResults dir: {RESULTS_DIR}")

# %% 3. Backend code (written to `.py` modules)
import mas_agents
from mas_sandbox import run_tests, extract_code, infer_function_name
from mas_rl import (QLearningController, ACTIONS, ACCEPT, RETRY, REPLAN, STOP, valid_actions,
                    eps_decay_for, STATUSES, REVIEWS)
from mas_workflow import (Workflow, fixed_policy, QPolicy, run_episode, train_controller, evaluate_policy,
                          evaluate_single, summarize, warm_first_pass, warm_single)
mas_agents.CONFIG["show_example_test"] = SHOW_EXAMPLE_TEST
print("Backend modules imported.")

# %% 3b. Test the code evaluator first
import pandas as pd
T = ["assert add(1,2)==3", "assert add(2,2)==4"]
cases = [
    ("PASS",    "def add(a,b):\n    return a+b"),
    ("WRONG",   "def add(a,b):\n    return a-b"),
    ("WRONG",   "def add(a,b):\n    return 3"),                      # passes 1 of 2 tests
    ("SYNTAX",  "def add(a,b) return a+b"),
    ("RUNTIME", "def add(a,b):\n    return a+undefined_name"),
    ("TIMEOUT", "def add(a,b):\n    while True: pass"),
    ("RUNTIME", "x = input()\ndef add(a,b): return a+b"),             # no stdin
]
rows = []
for expected, code in cases:
    r = run_tests(code, T, "", PER_TEST_TIMEOUT)
    rows.append({"expected": expected, "got": r["status"], "passed": f'{r["passed"]}/{r["total"]}',
                 "timeouts": r["timeouts"], "seconds": round(r["seconds"], 2), "error": r["error"]})
    assert r["status"] == expected, f"Evaluator mismatch: expected {expected}, got {r}"
display(pd.DataFrame(rows))
print("Evaluator self-test passed.")

# %% 4. Load MBPP
from datasets import load_dataset
ds = load_dataset("google-research-datasets/mbpp", "full")
print(ds)
VAL_KEY = "validation" if "validation" in ds else "evaluation"     # the brief says "evaluation"; the hub says "validation"
expected = {"train": 374, VAL_KEY: 90, "test": 500, "prompt": 10}
print()
for name, n in expected.items():
    got = len(ds[name])
    print(f"{name:11s} expected {n:4d} | got {got:4d} | {'OK' if got == n else 'MISMATCH'}")
print("Total:", sum(len(ds[k]) for k in ds))
print("Columns:", ds["train"].column_names)

# %% 5. Data preprocessing
import pandas as pd

frames = {name: ds[name].to_pandas() for name in ds}

print("=== missing values per split ===")
print(pd.DataFrame({n: f.isna().sum() for n, f in frames.items()}))

print("\n=== duplicates ===")
for n, f in frames.items():
    print(f"{n:11s} duplicate task_id: {f.duplicated('task_id').sum()} | duplicate text: {f.duplicated('text').sum()}")

ids = {n: set(f["task_id"]) for n, f in frames.items()}
names = list(ids)
overlaps = {(a, b): len(ids[a] & ids[b]) for i, a in enumerate(names) for b in names[i+1:]}
print("\nsplit overlaps (must all be 0):", overlaps)
assert all(v == 0 for v in overlaps.values())

REFERENCE = {}      # reference solutions: NEVER given to the agents

def build_tasks(df):
    tasks, dropped = [], 0
    for row in df.itertuples():
        tests = [str(t) for t in list(row.test_list) if str(t).strip()]
        text = str(row.text).strip()
        if not text or not tests:
            dropped += 1
            continue
        REFERENCE[int(row.task_id)] = str(row.code)
        tasks.append({"task_id": int(row.task_id), "text": text,
                      "fname": infer_function_name(tests, str(row.code)),
                      "tests": tests,
                      "setup": str(row.test_setup_code or "")})
    return tasks, dropped

ALL_TRAIN, d1 = build_tasks(frames["train"])
ALL_EVAL,  d2 = build_tasks(frames[VAL_KEY])
ALL_TEST,  d3 = build_tasks(frames["test"])
print(f"\nvalid tasks -> train {len(ALL_TRAIN)} | eval {len(ALL_EVAL)} | test {len(ALL_TEST)} | dropped {d1+d2+d3}")
print("tasks without an inferred function name:", sum(t['fname'] is None for t in ALL_TRAIN + ALL_EVAL + ALL_TEST))

def subsample(tasks, n, seed=SEED):
    if n >= len(tasks):
        return list(tasks)
    return sorted(random.Random(seed).sample(tasks, n), key=lambda t: t["task_id"])

TRAIN = subsample(ALL_TRAIN, SIZE["train"])
EVAL  = subsample(ALL_EVAL,  SIZE["eval"])
TEST  = subsample(ALL_TEST,  SIZE["test"])
print(f"RUN_MODE={RUN_MODE}: using train {len(TRAIN)} | eval {len(EVAL)} | test {len(TEST)}")

ex = TRAIN[0]
print("\nExample task passed to the agents (note: no reference code):")
print(json.dumps({k: ex[k] for k in ("task_id", "text", "fname")}, indent=2))
print("hidden tests:", len(ex["tests"]))

# %% 5. Data preprocessing
# (a) Evaluator sanity check on the dataset: reference solutions should (almost always) pass their own tests.
sample = random.Random(SEED).sample(ALL_TRAIN, min(25, len(ALL_TRAIN)))
ok = 0
for t in sample:
    r = run_tests(REFERENCE[t["task_id"]], t["tests"], t["setup"], PER_TEST_TIMEOUT)
    ok += r["status"] == "PASS"
print(f"Reference solutions passing their own tests: {ok}/{len(sample)}  (a few failures in MBPP are normal)")

# (b) Prompt formatting + Qwen tokenisation statistics
from transformers import AutoTokenizer
_tok = AutoTokenizer.from_pretrained(mas_agents.MODEL_ID)
lens = []
for t in TRAIN[:50]:
    msgs = mas_agents.solver_messages(t, plan="1. plan placeholder")
    prompt_text = _tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    lens.append(len(_tok(prompt_text)["input_ids"]))
print(f"Solver prompt length in Qwen tokens (first {len(lens)} tasks): "
      f"mean {np.mean(lens):.0f} | max {np.max(lens)}")
del _tok

# (c) State space used by Q-Learning
n_states = len(REVIEWS) * len(STATUSES) * (MAX_RETRIES + 1)
print(f"Q-Learning state = (reviewer verdict, test status, retries): {n_states} possible states, {len(ACTIONS)} actions")

# %% 6. Load Qwen2.5-3B-Instruct (one shared model)
t0 = time.time()
llm = mas_agents.QwenLLM(mas_agents.MODEL_ID, use_4bit=USE_4BIT, cache_path=CACHE_PATH)
print(f"Loaded in {time.time()-t0:.0f}s | 4-bit: {llm.use_4bit} | device: {llm.model.device}")
txt, lat = llm.chat("solver", [{"role": "user", "content": "Reply with one short sentence: what is 2+2?"}], 30)
print("Smoke test:", txt, f"({lat:.1f}s)")
if torch.cuda.is_available():
    print(f"GPU memory in use: {torch.cuda.memory_allocated()/1024**3:.1f} GB")

# %% 7–9. The three agents on one problem
demo_task = EVAL[0]
print("PROBLEM:", demo_task["text"], f"\n(function name: {demo_task['fname']})\n")

plan, _ = mas_agents.run_planner(llm, demo_task)
print("=== PLANNER ===\n" + plan + "\n")

solver_text, _ = mas_agents.run_solver(llm, demo_task, plan)
code = extract_code(solver_text)
print("=== SOLVER ===\n" + code + "\n")

review, _ = mas_agents.run_reviewer(llm, demo_task, plan, code)
print("=== REVIEWER ===\n" + review + "\n")

res = run_tests(code, demo_task["tests"], demo_task["setup"], PER_TEST_TIMEOUT)
print("=== AUTOMATED TESTS ===\n", res)

# %% 10. Orchestrator
wf_demo = Workflow(llm, max_retries=MAX_RETRIES, call_cost=CALL_COST, timeout_cost=TIMEOUT_COST,
                   pass_reward=PASS_REWARD, per_test_timeout=PER_TEST_TIMEOUT)
summary = run_episode(wf_demo, demo_task, fixed_policy)
for ev in wf_demo.trace:
    print(f"--- {ev['agent']} ({ev['seconds']:.1f}s) ---\n{ev['text'][:700]}\n")
print("SUMMARY:", summary)

# %% 11. Pre-compute first-pass outputs in batches (speed-up only)
t0 = time.time()
warm_first_pass(llm, TRAIN + EVAL, BATCH_SIZE)
print(f"First-pass outputs for {len(TRAIN)} train + {len(EVAL)} eval tasks ready in {time.time()-t0:.0f}s "
      f"| cache size {len(llm.cache)} | real generations {llm.real_calls}")

# %% 12. Q-Learning: hyper-parameter / reward tuning on the **evaluation** split
import pandas as pd
N_TUNE = max(40, SIZE["episodes"] // 2)
TUNE_GRID = [
    dict(alpha=0.10, call_cost=0.50),     # initial values from the brief
    dict(alpha=0.30, call_cost=0.50),
    dict(alpha=0.10, call_cost=1.00),
    dict(alpha=0.10, call_cost=0.25),
]

# reference point: the fixed workflow on the evaluation tasks
wf_eval_ref = Workflow(llm, max_retries=MAX_RETRIES, per_test_timeout=PER_TEST_TIMEOUT)
df_fixed_eval = evaluate_policy(wf_eval_ref, EVAL, fixed_policy, desc="fixed policy on eval")
ref = summarize(df_fixed_eval, "fixed (reference)")

rows = [dict(config="fixed workflow (reference)", alpha=None, call_cost=None,
             eval_success=ref["success_rate_%"], eval_calls=ref["avg_llm_calls"], eval_reward=ref["avg_reward"])]
tuned = {}
for i, cfg in enumerate(TUNE_GRID):
    ctrl_t = QLearningController(alpha=cfg["alpha"], gamma=GAMMA, eps_start=EPS_START, eps_min=EPS_MIN,
                                 eps_decay=eps_decay_for(N_TUNE, EPS_START, EPS_MIN),
                                 max_retries=MAX_RETRIES, seed=SEED)
    wf_t = Workflow(llm, max_retries=MAX_RETRIES, call_cost=cfg["call_cost"], timeout_cost=TIMEOUT_COST,
                    pass_reward=PASS_REWARD, per_test_timeout=PER_TEST_TIMEOUT)
    train_controller(ctrl_t, wf_t, TRAIN, N_TUNE, seed=SEED, desc=f"tune cfg {i+1}/{len(TUNE_GRID)}")
    df_e = evaluate_policy(wf_t, EVAL, QPolicy(ctrl_t, greedy=True), desc="eval greedy")
    s = summarize(df_e, "q")
    rows.append(dict(config=f"Q cfg {i+1}", alpha=cfg["alpha"], call_cost=cfg["call_cost"],
                     eval_success=s["success_rate_%"], eval_calls=s["avg_llm_calls"], eval_reward=s["avg_reward"]))
    tuned[i] = cfg

tune_df = pd.DataFrame(rows)
display(tune_df.round(3))
tune_df.to_csv(os.path.join(RESULTS_DIR, "tuning_results.csv"), index=False)

q_rows = tune_df.iloc[1:]
best_i = int(q_rows.sort_values(["eval_reward", "eval_calls"], ascending=[False, True]).index[0]) - 1
BEST = TUNE_GRID[best_i]
print("Selected configuration (best evaluation-split reward, ties -> fewer calls):", BEST)
print("NOTE: with few evaluation tasks, differences between configs can be pure noise. Do not over-interpret them.")

# %% 13. Train the Q-Learning controller (train split only)
import matplotlib.pyplot as plt
import pandas as pd

N_EP = SIZE["episodes"]
ctrl = QLearningController(alpha=BEST["alpha"], gamma=GAMMA, eps_start=EPS_START, eps_min=EPS_MIN,
                           eps_decay=eps_decay_for(N_EP, EPS_START, EPS_MIN), max_retries=MAX_RETRIES, seed=SEED)
wf_train = Workflow(llm, max_retries=MAX_RETRIES, call_cost=BEST["call_cost"], timeout_cost=TIMEOUT_COST,
                    pass_reward=PASS_REWARD, per_test_timeout=PER_TEST_TIMEOUT)
t0 = time.time()
train_log = train_controller(ctrl, wf_train, TRAIN, N_EP, seed=SEED, desc="training Q-controller")
print(f"Training finished in {time.time()-t0:.0f}s | Q-updates: {ctrl.n_updates} | final epsilon: {ctrl.epsilon:.3f}")
train_log.to_csv(os.path.join(RESULTS_DIR, "training_log.csv"), index=False)
ctrl.save(os.path.join(RESULTS_DIR, "q_table.json"))

# ---- learning curve
w = max(5, N_EP // 20)
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(train_log["episode"], train_log["reward"], alpha=0.25, label="episode reward")
ax[0].plot(train_log["episode"], train_log["reward"].rolling(w, min_periods=1).mean(), lw=2, label=f"moving average ({w})")
ax[0].set_xlabel("Training episode"); ax[0].set_ylabel("Episode reward"); ax[0].set_title("Q-Learning: reward per training episode")
ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].plot(train_log["episode"], train_log["calls"].rolling(w, min_periods=1).mean(), label="avg LLM calls (moving avg)")
ax[1].set_xlabel("Training episode"); ax[1].set_ylabel("LLM calls per episode")
ax2 = ax[1].twinx(); ax2.plot(train_log["episode"], train_log["epsilon"], color="tab:red", ls="--", label="epsilon")
ax2.set_ylabel("epsilon"); ax[1].set_title("Cost and exploration during training"); ax[1].grid(alpha=0.3)
ax[1].legend(loc="upper left"); ax2.legend(loc="upper right")
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, "fig_learning_curve.png"), dpi=150); plt.show()

# ---- the learned Q-table (only states that were actually visited)
qrows = []
for s, row in sorted(ctrl.q.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
    r = {"state (review, tests, retries)": str(s)}
    for i, a in enumerate(ACTIONS):
        r[a] = round(float(row[i]), 3)
        r["n_" + a] = int(ctrl.visits[s][i])
    qrows.append(r)
q_df = pd.DataFrame(qrows)
display(q_df)
print("Entries equal to 0.0 with 0 visits mean 'never tried' (or action invalid in that state).")

# %% 14–16. Final comparison on the held-out **test** split
import pandas as pd
t0 = time.time()
warm_first_pass(llm, TEST, BATCH_SIZE)       # batched first pass for B and C
warm_single(llm, TEST, BATCH_SIZE)           # batched generation for A

wf_test = Workflow(llm, max_retries=MAX_RETRIES, call_cost=CALL_COST, timeout_cost=TIMEOUT_COST,
                   pass_reward=PASS_REWARD, per_test_timeout=PER_TEST_TIMEOUT)

df_A = evaluate_single(llm, TEST, PER_TEST_TIMEOUT, desc="A: single Qwen")
df_B = evaluate_policy(wf_test, TEST, fixed_policy, desc="B: fixed multi-agent")
df_C = evaluate_policy(wf_test, TEST, QPolicy(ctrl, greedy=True), desc="C: Q-learning multi-agent")

NAMES = {"A": "A: Single Qwen", "B": "B: Fixed multi-agent", "C": "C: Q-Learning multi-agent"}
df_A["system"], df_B["system"], df_C["system"] = NAMES["A"], NAMES["B"], NAMES["C"]
results_df = pd.concat([df_A, df_B, df_C], ignore_index=True)
summary_df = pd.DataFrame([summarize(df_A, NAMES["A"]), summarize(df_B, NAMES["B"]), summarize(df_C, NAMES["C"])])

results_df.to_csv(os.path.join(RESULTS_DIR, "results_per_task.csv"), index=False)
summary_df.to_csv(os.path.join(RESULTS_DIR, "summary_metrics.csv"), index=False)
print(f"Evaluation finished in {time.time()-t0:.0f}s on {len(TEST)} test tasks")
display(summary_df.round(3))

print("\nActions chosen by the Q-controller on the test tasks:")
display(df_C["actions"].value_counts().rename("count").to_frame())

# %% 17. Graphs (from the real results above)
import matplotlib.pyplot as plt

colors = ["#8c8c8c", "#4c72b0", "#dd8452"]
labels = [NAMES["A"], NAMES["B"], NAMES["C"]]
labels_short = ["A: Single\nQwen", "B: Fixed\nmulti-agent", "C: Q-Learning\nmulti-agent"]

def bar(metric, ylabel, title, fname):
    vals = summary_df.set_index("system").loc[labels, metric].values
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(labels_short, vals, color=colors)
    ax.bar_label(bars, fmt="%.2f", padding=2)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, max(vals) * 1.15 if max(vals) > 0 else 1)
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, fname), dpi=150); plt.show()

bar("success_rate_%", "Task success rate (%)", f"Problems fully solved (n={len(TEST)} test tasks)", "fig_success_rate.png")
bar("first_pass_success_%", "First-pass success (%)", "Success before any correction", "fig_first_pass.png")
bar("test_pass_rate_%", "Test pass rate (%)", "Share of individual test cases passed", "fig_test_pass_rate.png")
bar("avg_time_s", "Seconds per problem", "Average execution time (LLM latency + test time)", "fig_avg_time.png")
bar("avg_llm_calls", "LLM calls per problem", "Average number of LLM calls", "fig_avg_calls.png")
bar("avg_reward", "Average reward", "Average reward  (10P - 0.5C - 2T)", "fig_avg_reward.png")

# ---------------------------------------------------------------- uncertainty: paired bootstrap
def paired_boot(a, b, n=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(axis=1)
    return a.mean() - b.mean(), np.percentile(d, [2.5, 97.5])

def aligned(x, y, col):
    m = x.merge(y, on="task_id", suffixes=("_x", "_y"))
    return m[col + "_x"].astype(float), m[col + "_y"].astype(float)

print("Paired bootstrap, mean difference with 95% CI (an interval that contains 0 means no clear difference):\n")
for (n1, d1), (n2, d2) in [(("C", df_C), ("B", df_B)), (("B", df_B), ("A", df_A)), (("C", df_C), ("A", df_A))]:
    for col, nm in [("success", "success rate"), ("calls", "LLM calls"), ("reward_std", "reward")]:
        a, b = aligned(d1, d2, col)
        diff, ci = paired_boot(a, b)
        scale = 100 if col == "success" else 1
        unit = " pp" if col == "success" else ""
        print(f"{n1} - {n2} | {nm:13s}: {diff*scale:+.2f}{unit}  95% CI [{ci[0]*scale:+.2f}, {ci[1]*scale:+.2f}]")
    print()

m = df_C.merge(df_B, on="task_id", suffixes=("_C", "_B"))
print("Tasks solved by C but not B:", int((m.success_C & ~m.success_B).sum()),
      "| by B but not C:", int((~m.success_C & m.success_B).sum()))
print("\nINTERPRETATION RULE: only claim that Q-Learning helps if the C-vs-B interval clearly excludes 0 "
      "(or if it reaches the same success with clearly fewer calls). Otherwise report it honestly as 'no clear improvement'.")

# %% 18. Save all artifacts
import shutil
config = dict(run_mode=RUN_MODE, sizes=SIZE, seed=SEED, model=mas_agents.MODEL_ID, use_4bit=llm.use_4bit,
              alpha=BEST["alpha"], call_cost_used_in_training=BEST["call_cost"], gamma=GAMMA,
              eps_start=EPS_START, eps_min=EPS_MIN, max_retries=MAX_RETRIES,
              pass_reward=PASS_REWARD, timeout_cost=TIMEOUT_COST, show_example_test=SHOW_EXAMPLE_TEST,
              n_train=len(TRAIN), n_eval=len(EVAL), n_test=len(TEST), tuning_grid=TUNE_GRID)
with open(os.path.join(RESULTS_DIR, "config.json"), "w") as f:
    json.dump(config, f, indent=2)
ctrl.save(os.path.join(RESULTS_DIR, "q_table.json"))
llm.save_cache()
print("Saved files:")
for fn in sorted(os.listdir(RESULTS_DIR)):
    print(f"  {fn:28s} {os.path.getsize(os.path.join(RESULTS_DIR, fn))/1024:9.1f} KB")
zip_path = shutil.make_archive(os.path.join(os.path.dirname(RESULTS_DIR), "mas_results"), "zip", RESULTS_DIR)
print("Results zipped at:", os.path.abspath(zip_path))
