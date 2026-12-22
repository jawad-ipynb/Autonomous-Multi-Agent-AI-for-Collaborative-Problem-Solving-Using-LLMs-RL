# Multi-Agent LLM + Q-Learning (MBPP)

## Setup
1. Unzip, then in VS Code: File > Open Folder > `multi_agent_vscode`. Install the recommended extensions.
2. Open a terminal (Terminal > New Terminal) and create an environment:

       python -m venv .venv
       .venv\Scripts\activate            (Windows)
       source .venv/bin/activate         (Linux / macOS)

3. With an NVIDIA GPU, install the CUDA build of PyTorch FIRST, using the command from https://pytorch.org/get-started/locally/
   (a plain `pip install torch` on Windows gives a CPU-only build).
4. `pip install -r requirements.txt`
   Optional, for 4-bit loading on GPUs under 10 GB: `pip install bitsandbytes`
5. Ctrl+Shift+P > "Python: Select Interpreter" > choose `.venv`.

## Run
- Experiment: `python main.py` (or F5 > "Run experiment"), or run the `# %%` cells one by one.
- Web app (after a run has produced `results/q_table.json`): `streamlit run app.py`
- `RUN_MODE` in `main.py`: start with "smoke", then use "demo" or "full" for report numbers.

The first run downloads Qwen2.5-3B-Instruct and MBPP, so it needs internet and several GB of disk.

## Files
| File | Contents |
|---|---|
| main.py | configuration, data, tuning, training, evaluation, graphs |
| mas_agents.py | Qwen wrapper and the three agent prompts |
| mas_workflow.py | orchestrator and training / evaluation loops |
| mas_rl.py | Q-Learning controller |
| mas_sandbox.py, mas_runner.py | run generated code against tests |
| app.py | Streamlit interface |

## Note
Generated code runs on your own computer with timeouts only, not a secure sandbox. On Windows only the
overall timeout applies (no per-test timeout), so an infinite loop takes longer to be caught.
