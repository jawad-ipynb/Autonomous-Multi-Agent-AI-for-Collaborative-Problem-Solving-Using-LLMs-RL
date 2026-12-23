import os, time
import streamlit as st
import mas_agents as ag
from mas_agents import QwenLLM
from mas_rl import QLearningController
from mas_sandbox import infer_function_name
from mas_workflow import Workflow, run_episode, fixed_policy, QPolicy

RES = os.environ.get("MAS_RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
st.set_page_config(page_title="Multi-Agent Code Solver", layout="wide")
st.title("Autonomous Multi-Agent Code Solver (Qwen2.5-3B + Q-Learning)")

@st.cache_resource(show_spinner="Loading Qwen2.5-3B-Instruct ...")
def load_llm():
    return QwenLLM(ag.MODEL_ID, cache_path=None)

@st.cache_resource
def load_ctrl():
    p = os.path.join(RES, "q_table.json")
    return QLearningController.load(p) if os.path.exists(p) else None

llm, ctrl = load_llm(), load_ctrl()
c1, c2 = st.columns([3, 2])
with c1:
    problem = st.text_area("Programming problem", "Write a python function to find the largest number in a list.", height=120)
    tests_txt = st.text_area("Test cases (one assert per line, used as automated tests)",
                             "assert largest([1, 5, 3]) == 5\nassert largest([-2, -9]) == -2\nassert largest([7]) == 7", height=120)
with c2:
    tests = [t.strip() for t in tests_txt.splitlines() if t.strip()]
    fname = st.text_input("Function name", infer_function_name(tests) or "")
    options = ["Fixed workflow"] + (["Q-Learning controller (trained)"] if ctrl else [])
    mode = st.radio("Corrective-action policy", options)
    max_retries = st.slider("Max retries", 0, 5, ctrl.max_retries if ctrl else 3)
    if not ctrl:
        st.info("No q_table.json found in %s - run the training cells first to enable the Q-Learning policy." % RES)

if st.button("Start solving", type="primary") and problem.strip() and tests:
    task = {"task_id": "user", "text": problem.strip(), "fname": fname or None, "tests": tests, "setup": ""}
    wf = Workflow(llm, max_retries=max_retries)
    choose = QPolicy(ctrl, greedy=True) if mode.startswith("Q") and ctrl else fixed_policy
    t0 = time.time()
    with st.spinner("Agents are working ..."):
        res = run_episode(wf, task, choose)
    wall = time.time() - t0
    st.subheader("Result: " + ("SOLVED" if res["success"] else "NOT SOLVED (%s)" % res["final_status"]))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("LLM calls", res["calls"]); m2.metric("Wall time (s)", "%.1f" % wall)
    m3.metric("Tests passed", "%d/%d" % (res["passed"], res["total"])); m4.metric("Reward", "%.2f" % res["reward_std"])
    st.caption("Controller actions: " + (res["actions"] or "-"))
    st.markdown("**Final code**"); st.code(wf.code, language="python")
    st.markdown("**Agent activity log**")
    for ev in wf.trace:
        with st.expander("%s  (%.1fs)" % (ev["agent"], ev["seconds"])):
            if ev["agent"] == "Solver":
                st.code(ev["text"], language="python")
            else:
                st.text(ev["text"])
