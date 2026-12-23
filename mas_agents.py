import os
os.environ.setdefault("USE_TF", "0")      # transformers: ignore TensorFlow (not used here; avoids protobuf conflicts)
os.environ.setdefault("USE_TORCH", "1")
import os, json, time, hashlib, re
os.environ["USE_HUB_KERNELS"] = "0"
from mas_sandbox import extract_code

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
CONFIG = {"show_example_test": False}
MAX_NEW_TOKENS = {"planner": 300, "solver": 600, "reviewer": 300}

PLANNER_SYS = ("You are the Planner Agent in a team of programming agents. You do NOT write code. "
               "Read the programming problem and reply with a short numbered plan covering: "
               "(1) the inputs, (2) the expected output, (3) tricky edge cases, (4) the algorithm steps. "
               "Be concise.")

SOLVER_SYS = ("You are the Solver Agent in a team of programming agents. You write correct, complete Python 3 code. "
              "Reply with exactly ONE ```python code block``` that contains all needed imports and the full solution. "
              "Define the required function with the exact name given. Do not read input, do not print, "
              "do not include tests or example usage, and do not write explanations outside the code block.")

REVIEWER_SYS = ("You are the Reviewer Agent in a team of programming agents. You cannot run code. "
                "Read the problem, the plan and the code, and look for logical errors, syntax errors, "
                "wrong return types and missed edge cases. "
                "Your first line MUST be exactly `VERDICT: APPROVE` or `VERDICT: REJECT`. "
                "Then give at most 4 short bullet points with concrete issues or suggested fixes.")


def problem_block(task):
    s = "Problem:\n" + task["text"].strip()
    if task.get("fname"):
        s += "\n\nThe main function must be named `%s`." % task["fname"]
    if CONFIG["show_example_test"] and task.get("tests"):
        s += "\n\nExample usage the function must satisfy:\n" + task["tests"][0]
    return s


def planner_messages(task, prev_plan=None, feedback=None):
    user = problem_block(task)
    if prev_plan:
        user += ("\n\nA previous plan led to code that failed.\nPrevious plan:\n" + prev_plan +
                 "\n\nFeedback:\n" + (feedback or "") +
                 "\n\nWrite a NEW plan that fixes the misunderstanding. Do not repeat the previous plan.")
    else:
        user += "\n\nWrite the plan."
    return [{"role": "system", "content": PLANNER_SYS}, {"role": "user", "content": user}]


def solver_messages(task, plan=None, prev_code=None, feedback=None, review=None):
    user = problem_block(task)
    if plan:
        user += "\n\nPlan from the Planner Agent:\n" + plan
    if prev_code:
        user += "\n\nYour previous attempt:\n```python\n" + prev_code + "\n```"
        user += "\n\nTest feedback:\n" + (feedback or "")
        if review:
            user += "\n\nReviewer comments:\n" + review
        user += "\n\nFix the code."
    else:
        user += "\n\nWrite the solution."
    return [{"role": "system", "content": SOLVER_SYS}, {"role": "user", "content": user}]


def reviewer_messages(task, plan, code):
    user = (problem_block(task) + "\n\nPlan:\n" + (plan or "(none)") +
            "\n\nCode to review:\n```python\n" + code + "\n```")
    return [{"role": "system", "content": REVIEWER_SYS}, {"role": "user", "content": user}]


def parse_verdict(text):
    m = re.search(r"VERDICT:\s*(APPROVE|REJECT)", text or "", flags=re.I)
    return m.group(1).upper() if m else "REJECT"      # unparsable review is treated as a rejection


def run_planner(llm, task, prev_plan=None, feedback=None):
    return llm.chat("planner", planner_messages(task, prev_plan, feedback), MAX_NEW_TOKENS["planner"])

def run_solver(llm, task, plan=None, prev_code=None, feedback=None, review=None):
    return llm.chat("solver", solver_messages(task, plan, prev_code, feedback, review), MAX_NEW_TOKENS["solver"])

def run_reviewer(llm, task, plan, code):
    return llm.chat("reviewer", reviewer_messages(task, plan, code), MAX_NEW_TOKENS["reviewer"])


class QwenLLM:
    # ONE shared Qwen model for all three agents + an on-disk cache of (prompt -> output, latency).
    # Greedy decoding is deterministic, so a cached answer equals what a fresh call would produce.
    def __init__(self, model_id=MODEL_ID, use_4bit="auto", cache_path=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        self.torch = torch
        if use_4bit == "auto":
            use_4bit = torch.cuda.is_available() and (
                torch.cuda.get_device_properties(0).total_memory / 1024**3 < 10)
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        kw = {"device_map": "auto"}
        if use_4bit:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16)
        else:
            kw["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
        self.model.eval()
        gc = self.model.generation_config
        gc.do_sample, gc.temperature, gc.top_p, gc.top_k = False, None, None, None
        self.use_4bit = bool(use_4bit)
        self.cache_path = cache_path
        self.cache = {}
        self.real_calls = 0
        self.cache_hits = 0
        if cache_path and os.path.exists(cache_path):
            with open(cache_path) as f:
                self.cache = json.load(f)
            print("Loaded %d cached LLM outputs from %s" % (len(self.cache), cache_path))

    # ---------------------------------------------------------------- core generation
    def _generate_now(self, batch_messages, max_new_tokens):
        torch = self.torch
        texts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                 for m in batch_messages]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=True).strip() for g in gen]

    @staticmethod
    def _key(role, messages, max_new_tokens):
        raw = json.dumps([role, messages, max_new_tokens], sort_keys=True)
        return hashlib.sha1(raw.encode()).hexdigest()

    def chat(self, role, messages, max_new_tokens):
        # returns (text, latency_seconds). Cached calls return the originally measured latency.
        k = self._key(role, messages, max_new_tokens)
        if k in self.cache:
            self.cache_hits += 1
            e = self.cache[k]
            return e["text"], e["latency"]
        t0 = time.time()
        text = self._generate_now([messages], max_new_tokens)[0]
        lat = time.time() - t0
        self.cache[k] = {"text": text, "latency": lat}
        self.real_calls += 1
        return text, lat

    def prefill(self, role, batch_messages, max_new_tokens, batch_size=6, progress=True):
        # Batched generation for many prompts at once (fills the cache; much faster than one-by-one).
        from tqdm.auto import tqdm
        todo = {}
        for m in batch_messages:
            k = self._key(role, m, max_new_tokens)
            if k not in self.cache and k not in todo:
                todo[k] = m
        items = sorted(todo.items(), key=lambda kv: len(json.dumps(kv[1])))
        pbar = tqdm(total=len(items), desc="batch " + role, disable=not progress)
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            t0 = time.time()
            try:
                outs = self._generate_now([m for _, m in chunk], max_new_tokens)
            except Exception as e:
                if "out of memory" in str(e).lower():
                    self.torch.cuda.empty_cache()
                    outs = [self._generate_now([m], max_new_tokens)[0] for _, m in chunk]
                else:
                    raise
            lat = (time.time() - t0) / len(chunk)
            for (k, _), o in zip(chunk, outs):
                self.cache[k] = {"text": o, "latency": lat}
            self.real_calls += len(chunk)
            pbar.update(len(chunk))
            if (i // batch_size) % 10 == 9:
                self.save_cache()
        pbar.close()
        self.save_cache()

    def save_cache(self):
        if not self.cache_path:
            return
        tmp = self.cache_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.cache, f)
        os.replace(tmp, self.cache_path)
