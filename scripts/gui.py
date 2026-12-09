"""Desktop playground for the trained GPT model.

Type a prompt, adjust the sampling settings, and watch the text appear token by token. Click any generated
token to see the tokens the model considered at that point, with their probabilities before and after the
settings. Settings take effect immediately, even in the middle of a generation.

    python scripts/gui.py                                   # or double-click LLM_Playground.bat
    python scripts/gui.py --checkpoint models/gpt124m/best.pt

Keys: Ctrl+Enter generates, Esc stops.
"""
import argparse
import ctypes
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tkinter import filedialog, font as tkfont, messagebox, ttk
from typing import Literal

from generate import MODELS_DIR, Generation, LoadedModel, Settings, Step, find_checkpoints, generate, load_model

PROJECT_DIR = MODELS_DIR.parent
# Reference-palette inks, plus light tints of its blue and orange for alternating token backgrounds.
INK, INK_2 = "#191919", "#666666"
TOKEN_TINTS = ("#cce3fd", "#fde0cc")
SELECTED = "#84b9f3"

type Event = tk.Event[tk.Misc]  # evaluated lazily: tk.Event cannot be subscripted at run time


@dataclass(frozen=True)
class Slider:
    attr: str                         # the Settings field it controls
    label: str
    low: float
    high: float
    step: float
    show: Callable[[float], str]      # how the current value is shown
    hint: str                         # one line under the slider
    explanation: str                  # shown on hover


SLIDERS = [
    Slider("temperature", "Temperature", 0.0, 2.0, 0.05, lambda v: "greedy" if v == 0 else f"{v:.2f}",
           "Lower is safer, higher more varied; 0 = greedy",
           "Divides the model's scores before they become probabilities. Below 1 the likeliest tokens get even "
           "likelier; above 1 the distribution flattens and rarer tokens appear. 0 always takes the likeliest token."),
    Slider("top_k", "Top-k", 0, 200, 1, lambda v: "off" if v == 0 else str(int(v)),
           "Sample from the k likeliest tokens only; 0 = no limit",
           "Before sampling, every token outside the k most likely is removed. Small values keep the text on "
           "safe ground; 0 turns the limit off."),
    Slider("top_p", "Top-p", 0.05, 1.0, 0.01, lambda v: "off" if v >= 1 else f"{v:.2f}",
           "Fewest likeliest tokens reaching p; 1 = no limit",
           "Nucleus sampling: keeps the smallest set of most likely tokens whose probabilities add up to p, and "
           "removes the rest. Unlike top-k, the number kept adapts: few when the model is sure, many when it isn't."),
    Slider("repetition_penalty", "Repetition penalty", 1.0, 2.0, 0.05, lambda v: "off" if v == 1 else f"{v:.2f}",
           "Above 1, tokens already in the text get less likely",
           "Lowers the score of every token that already appears in the text, which helps small models that "
           "fall into loops. 1 = off."),
]


def show_token(text: str) -> str:
    """A token's text with its whitespace made visible."""
    return text.replace(" ", "\u00b7").replace("\n", "\\n").replace("\t", "\\t") or "(empty)"


def percent(p: float) -> str:
    return "0%" if p == 0 else "<0.1%" if p < 0.001 else f"{p:.1%}"


class Tooltip:
    """A short explanation shown next to a widget while the pointer rests on it."""

    def __init__(self, widget: tk.Widget, text: str, font: tkfont.Font):
        self.widget, self.text, self.font = widget, text, font
        self.tip: tk.Toplevel | None = None
        self.job: str | None = None     # the pending after() call that will show the tip
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _event: Event) -> None:
        self.job = self.widget.after(400, self._show)

    def _show(self) -> None:
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.wm_geometry(f"+{self.widget.winfo_rootx()}+{self.widget.winfo_rooty() + self.widget.winfo_height() + 4}")
        tk.Label(self.tip, text=self.text, justify="left", wraplength=320, font=self.font, background="#ffffff",
                 foreground=INK, relief="solid", borderwidth=1, padx=8, pady=5).pack()

    def _hide(self, _event: Event | None = None) -> None:
        if self.job:
            self.widget.after_cancel(self.job)
            self.job = None
        if self.tip:
            self.tip.destroy()
            self.tip = None


class Playground(tk.Tk):
    def __init__(self, checkpoint: Path | None = None):
        super().__init__()
        self.title("GPT Playground")
        self.geometry(f"{min(1220, self.winfo_screenwidth() - 40)}x{min(860, self.winfo_screenheight() - 80)}")
        self.minsize(980, 640)
        self.settings = Settings()
        self.lm: LoadedModel | None = None
        # Worker threads must not touch widgets: they queue calls that the UI thread makes in _poll.
        self.events: queue.Queue[Callable[[], None]] = queue.Queue()
        self.stop_event = threading.Event()
        self.busy: Literal["loading", "generating"] | None = None
        self.steps: dict[str, Step] = {}     # text tag of a generated token -> its Step
        self.vars: dict[str, tk.DoubleVar] = {}  # Settings field -> its slider's variable
        self.n_tokens = 0
        self.last_seed: int | None = None
        self.gen_start = 0.0
        self.gen_count = 0

        self.text_font = tkfont.Font(family="Segoe UI", size=11)
        self.small_font = tkfont.Font(family="Segoe UI", size=8)
        self.tip_font = tkfont.Font(family="Segoe UI", size=9)
        ttk.Style(self).configure("Treeview", rowheight=tkfont.nametofont("TkDefaultFont").metrics("linespace") + 6)
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.bind_all("<Escape>", lambda e: self._stop())
        self.after(30, self._poll)

        initial = checkpoint or next(iter(find_checkpoints()), None)
        if initial:
            self._load(Path(initial))
        else:
            self.status.set("No trained model found under models/. Train one with scripts/train.py, "
                            "or click Browse to pick a checkpoint.")
        self._update_buttons()

    # ---------- layout ----------
    def _build(self) -> None:
        top = ttk.LabelFrame(self, text="Model", padding=8)
        top.pack(fill="x", padx=10, pady=(10, 4))
        self.ckpt_var = tk.StringVar()
        self.ckpt_box = ttk.Combobox(top, textvariable=self.ckpt_var, values=self._checkpoint_choices())
        self.ckpt_box.grid(row=0, column=0, sticky="ew")
        self.ckpt_box.bind("<<ComboboxSelected>>", lambda e: self._load(self._resolve(self.ckpt_var.get())))
        self.browse_btn = ttk.Button(top, text="Browse\u2026", command=self._browse)
        self.browse_btn.grid(row=0, column=1, padx=(6, 0))
        self.load_btn = ttk.Button(top, text="Load", command=lambda: self._load(self._resolve(self.ckpt_var.get())))
        self.load_btn.grid(row=0, column=2, padx=(6, 0))
        self.model_info = ttk.Label(top, text="No model loaded", foreground=INK_2)
        self.model_info.grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 0))
        top.columnconfigure(0, weight=1)

        self.status = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.status, anchor="w", foreground=INK_2,
                  padding=(12, 4)).pack(side="bottom", fill="x")

        panes = ttk.PanedWindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=10, pady=(4, 0))
        left = ttk.Frame(panes, padding=(0, 0, 8, 0))
        right = ttk.Frame(panes, width=340)
        # typeshed leaves add()'s extra options untyped, hence the ignores.
        panes.add(left, weight=1)  # pyright: ignore[reportUnknownMemberType]
        panes.add(right, weight=0)  # pyright: ignore[reportUnknownMemberType]
        self._build_left(left)
        self._build_right(right)

    def _build_left(self, left: ttk.Frame) -> None:
        ttk.Label(left, text="Prompt").pack(anchor="w")
        self.prompt = tk.Text(left, height=4, wrap="word", font=self.text_font, undo=True, relief="solid",
                              borderwidth=1, padx=8, pady=6, highlightthickness=0)
        self.prompt.pack(fill="x", pady=(2, 6))
        self.prompt.insert("1.0", "The history of the city")
        self.prompt.bind("<Control-Return>", lambda e: (self._start(), "break")[1])

        row = ttk.Frame(left)
        row.pack(fill="x")
        self.gen_btn = ttk.Button(row, text="Generate  (Ctrl+Enter)", command=self._start)
        self.cont_btn = ttk.Button(row, text="Continue", command=lambda: self._start(continue_output=True))
        self.stop_btn = ttk.Button(row, text="Stop  (Esc)", command=self._stop)
        self.clear_btn = ttk.Button(row, text="Clear", command=self._clear_output)
        self.copy_btn = ttk.Button(row, text="Copy text", command=self._copy_output)
        for b in (self.gen_btn, self.cont_btn, self.stop_btn, self.clear_btn, self.copy_btn):
            b.pack(side="left", padx=(0, 6))
        Tooltip(self.cont_btn, "Generate more, using everything in the output as the prompt.", self.tip_font)

        row = ttk.Frame(left)
        row.pack(fill="x", pady=(8, 8))
        label = ttk.Label(row, text="Max new tokens")
        label.pack(side="left")
        self.max_var = tk.StringVar(value=str(self.settings.max_new_tokens))
        ttk.Spinbox(row, from_=1, to=4096, increment=10, width=6, textvariable=self.max_var).pack(side="left", padx=(6, 16))
        self.max_var.trace_add("write", self._max_changed)
        Tooltip(label, "The most tokens to generate. Lowering it mid-generation ends the text sooner.", self.tip_font)
        label = ttk.Label(row, text="Seed")
        label.pack(side="left")
        self.seed_var = tk.StringVar()
        ttk.Entry(row, textvariable=self.seed_var, width=18).pack(side="left", padx=(6, 4))
        last = ttk.Button(row, text="Last", width=5, command=self._use_last_seed)
        last.pack(side="left", padx=(0, 16))
        Tooltip(label, "Empty = a new random seed each time. The same seed, prompt and settings repeat the same "
                       "text.", self.tip_font)
        Tooltip(last, "Fill in the seed of the previous generation, to repeat it.", self.tip_font)
        self.eot_var = tk.BooleanVar(value=self.settings.stop_at_end_of_text)
        self.eot_var.trace_add("write", self._eot_changed)
        check = ttk.Checkbutton(row, text="Stop at end of text", variable=self.eot_var)
        check.pack(side="left")
        Tooltip(check, "Stop when the model produces <|endoftext|>, the token that separated articles in "
                       "training. Off: show it and keep going.", self.tip_font)

        head = ttk.Frame(left)
        head.pack(fill="x")
        ttk.Label(head, text="Output").pack(side="left")
        ttk.Label(head, text="gray: prompt; click a generated token to inspect it", foreground=INK_2,
                  font=self.small_font).pack(side="left", padx=8)
        self.bounds_var = tk.BooleanVar(value=True)
        self.bounds_var.trace_add("write", self._show_boundaries)
        ttk.Checkbutton(head, text="Show token boundaries", variable=self.bounds_var).pack(side="right")

        box = ttk.Frame(left)
        box.pack(fill="both", expand=True, pady=(2, 8))
        self.output = tk.Text(box, wrap="word", font=self.text_font, state="disabled", cursor="arrow",
                              relief="solid", borderwidth=1, padx=8, pady=6, spacing1=2, spacing3=2,
                              highlightthickness=0)
        # typeshed leaves yview()'s arguments untyped, hence the ignore.
        scroll = ttk.Scrollbar(box, command=self.output.yview)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        self.output.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.output.pack(side="left", fill="both", expand=True)
        self.output.tag_configure("prompt", foreground=INK_2)
        self.output.tag_configure("generated", foreground=INK)
        self.output.tag_configure("marker", foreground=INK_2, font=self.small_font)
        self.output.tag_configure("selected", background=SELECTED)
        self.output.tag_bind("token", "<Button-1>", self._on_token_click)
        self.output.tag_bind("token", "<Enter>", lambda e: self.output.configure(cursor="hand2"))
        self.output.tag_bind("token", "<Leave>", lambda e: self.output.configure(cursor="arrow"))
        self._show_boundaries()

    def _build_right(self, right: ttk.Frame) -> None:
        box = ttk.LabelFrame(right, text="Sampling settings (apply immediately)", padding=(10, 6))
        box.pack(fill="x")
        box.columnconfigure(0, weight=1)
        for i, spec in enumerate(SLIDERS):
            self._slider(box, 3 * i, spec)
        ttk.Button(box, text="Reset settings", command=self._reset_settings).grid(row=12, column=0, sticky="w")

        cand = ttk.LabelFrame(right, text="Next-token candidates", padding=(10, 6))
        cand.pack(fill="both", expand=True, pady=(8, 8))
        self.cand_title = ttk.Label(cand, text="Shows the newest token while generating; click a token to inspect it.",
                                    foreground=INK_2, wraplength=310)
        self.cand_title.pack(anchor="w", pady=(0, 6))
        ttk.Label(cand, text="Model: the model's own probability. After settings: the probability the token "
                             "was drawn with. Highlighted: the token drawn.",
                  foreground=INK_2, font=self.small_font, wraplength=310).pack(side="bottom", anchor="w", pady=(6, 0))
        self.cand_tree = ttk.Treeview(cand, columns=("token", "model", "sampled"), show="headings", height=9,
                                      selectmode="none")
        columns: list[tuple[str, str, int, Literal["w", "e"]]] = [
            ("token", "Token", 120, "w"), ("model", "Model", 70, "e"), ("sampled", "After settings", 100, "e")]
        for col, text, width, anchor in columns:
            self.cand_tree.heading(col, text=text, anchor=anchor)
            self.cand_tree.column(col, width=width, anchor=anchor, stretch=col == "token")
        self.cand_tree.tag_configure("chosen", background=TOKEN_TINTS[0])
        self.cand_tree.pack(fill="both", expand=True)

    def _slider(self, parent: ttk.LabelFrame, row: int, spec: Slider) -> None:
        name = ttk.Label(parent, text=spec.label)
        name.grid(row=row, column=0, sticky="w")
        Tooltip(name, spec.explanation, self.tip_font)
        value = ttk.Label(parent, width=7, anchor="e")
        value.grid(row=row, column=1, sticky="e")
        var = tk.DoubleVar(value=getattr(self.settings, spec.attr))
        is_int = isinstance(getattr(Settings(), spec.attr), int)

        def changed(*_: object) -> None:
            v = round(round(var.get() / spec.step) * spec.step, 4)
            setattr(self.settings, spec.attr, int(v) if is_int else v)  # generate() reads settings before every token
            value.configure(text=spec.show(v))

        var.trace_add("write", changed)
        ttk.Scale(parent, from_=spec.low, to=spec.high, variable=var).grid(
            row=row + 1, column=0, columnspan=2, sticky="ew")
        ttk.Label(parent, text=spec.hint, foreground=INK_2, font=self.small_font).grid(
            row=row + 2, column=0, columnspan=2, sticky="w", pady=(0, 6))
        changed()
        self.vars[spec.attr] = var

    # ---------- model loading ----------
    def _checkpoint_choices(self) -> list[str]:
        return [p.relative_to(PROJECT_DIR).as_posix() if p.is_relative_to(PROJECT_DIR) else str(p)
                for p in find_checkpoints()]

    def _resolve(self, text: str) -> Path:
        path = Path(text.strip())
        return path if path.is_absolute() else PROJECT_DIR / path

    def _browse(self) -> None:
        path = filedialog.askopenfilename(title="Choose a checkpoint", initialdir=MODELS_DIR,
                                          filetypes=[("PyTorch checkpoint", "*.pt"), ("All files", "*.*")])
        if path:
            self._load(Path(path))

    def _load(self, path: Path) -> None:
        if self.busy:
            return
        if not path.is_file():
            messagebox.showerror("Checkpoint not found", f"No file at\n{path}")
            return
        shown = path.relative_to(PROJECT_DIR).as_posix() if path.is_relative_to(PROJECT_DIR) else str(path)
        self.ckpt_var.set(shown)
        self.lm = None
        self.busy = "loading"
        self.status.set(f"Loading {shown}\u2026")
        self.model_info.configure(text="Loading\u2026")
        self._update_buttons()
        threading.Thread(target=self._load_worker, args=(path,), daemon=True).start()

    def _load_worker(self, path: Path) -> None:
        try:
            self.events.put(partial(self._on_loaded, load_model(path)))
        except Exception:
            self.events.put(partial(self._on_error, traceback.format_exc()))

    # ---------- generation ----------
    def _start(self, continue_output: bool = False) -> None:
        lm = self.lm
        if self.busy or lm is None:
            return
        seed_text = self.seed_var.get().strip()
        try:
            self.settings.seed = int(seed_text) if seed_text else None
        except ValueError:
            messagebox.showerror("Seed", "The seed must be a whole number, or empty for a random seed.")
            return
        if continue_output:
            self._remove_end_marker()
            prompt = self.output.get("1.0", "end-1c")
        else:
            prompt = self.prompt.get("1.0", "end-1c")
            self._clear_output()
            self._insert(prompt, ("prompt",))
        self.stop_event.clear()
        self.busy = "generating"
        self.gen_start, self.gen_count = time.perf_counter(), 0
        self._update_buttons()
        self.status.set("Generating\u2026")
        record = Generation()
        threading.Thread(target=self._generate_worker, args=(lm, prompt, record), daemon=True).start()

    def _generate_worker(self, lm: LoadedModel, prompt: str, record: Generation) -> None:
        try:
            for step in generate(lm, prompt, self.settings, stop=self.stop_event, record=record):
                self.events.put(partial(self._on_token, step))
            self.events.put(partial(self._on_done, record))
        except Exception:
            self.events.put(partial(self._on_error, traceback.format_exc()))

    def _stop(self) -> None:
        if self.busy == "generating":
            self.stop_event.set()

    # ---------- events from the worker threads ----------
    def _poll(self) -> None:
        try:
            for _ in range(500):
                self.events.get_nowait()()
        except queue.Empty:
            pass
        self.after(30, self._poll)

    def _on_loaded(self, lm: LoadedModel) -> None:
        self.lm = lm
        self.busy = None
        self.model_info.configure(text=lm.describe())
        self.title(f"GPT Playground \u2014 {lm.path.parent.name}/{lm.path.name}")
        self.ckpt_box.configure(values=self._checkpoint_choices())
        self.status.set("Ready. Type a prompt and press Generate.")
        self._update_buttons()

    def _on_token(self, step: Step) -> None:
        self.gen_count += 1
        index = self.n_tokens
        self.n_tokens += 1
        tag = f"t{index}"
        self.steps[tag] = step
        # Tint everything but line breaks: a tinted line break would color the rest of its line.
        for part in re.split(r"(\n)", step.text):
            if part:
                tags = ("generated", "token", tag)
                self._insert(part, tags if part == "\n" else tags + (f"tint{index % 2}",))
        self._show_candidates(tag)
        elapsed = time.perf_counter() - self.gen_start
        self.status.set(f"Generating\u2026 {self.gen_count} tokens, {self.gen_count / max(elapsed, 1e-6):.1f} tokens/s")

    def _on_done(self, record: Generation) -> None:
        elapsed = time.perf_counter() - self.gen_start
        n = len(record.steps)
        self.last_seed = record.seed
        if record.steps and record.steps[-1].end_of_text and self.settings.stop_at_end_of_text:
            self._insert("  [end of text]", ("marker",))
        self.busy = None
        self._update_buttons()
        self.status.set(f"{n} tokens in {elapsed:.1f} s ({n / max(elapsed, 1e-6):.1f} tokens/s) \u00b7 "
                        f"seed {record.seed} \u00b7 ended: {record.end_reason}")

    def _on_error(self, details: str) -> None:
        was = self.busy
        self.busy = None
        self._update_buttons()
        if was == "loading":
            self.model_info.configure(text="No model loaded")
        self.status.set(f"Error while {was or 'working'}: {details.strip().splitlines()[-1]}")
        messagebox.showerror("Error", details[-3000:])

    # ---------- output and candidates ----------
    def _insert(self, text: str, tags: tuple[str, ...]) -> None:
        self.output.configure(state="normal")
        self.output.insert("end", text, tags)
        self.output.configure(state="disabled")
        self.output.see("end")

    def _clear_output(self) -> None:
        if self.busy == "generating":
            return
        self.output.configure(state="normal")
        self.output.delete("1.0", "end")
        self.output.configure(state="disabled")
        for tag in self.steps:
            self.output.tag_delete(tag)
        self.steps.clear()
        self.n_tokens = 0
        self.cand_tree.delete(*self.cand_tree.get_children())
        self.cand_title.configure(text="Shows the newest token while generating; click a token to inspect it.")
        self._update_buttons()

    def _remove_end_marker(self) -> None:
        ranges = self.output.tag_ranges("marker")
        if ranges:
            self.output.configure(state="normal")
            self.output.delete(ranges[0], ranges[-1])
            self.output.configure(state="disabled")

    def _copy_output(self) -> None:
        self.clipboard_clear()
        self.clipboard_append(self.output.get("1.0", "end-1c"))
        self.status.set("Output copied to the clipboard.")

    def _on_token_click(self, event: Event) -> None:
        for tag in self.output.tag_names(f"@{event.x},{event.y}"):
            if tag in self.steps:
                self._show_candidates(tag)
                return

    def _show_candidates(self, tag: str) -> None:
        step = self.steps[tag]
        self.output.tag_remove("selected", "1.0", "end")
        ranges = self.output.tag_ranges(tag)
        if ranges:
            self.output.tag_add("selected", ranges[0], ranges[1])
            self.output.tag_raise("selected")
        label = "<|endoftext|> (end of text)" if step.end_of_text else f"\u201c{show_token(step.text)}\u201d"
        self.cand_title.configure(text=f"Token {int(tag[1:]) + 1}: {label}, drawn with probability "
                                       f"{percent(step.probability)}")
        self.cand_tree.delete(*self.cand_tree.get_children())
        for token_id, text, model_p, final_p in step.candidates:
            self.cand_tree.insert("", "end", values=(show_token(text), percent(model_p), percent(final_p)),
                                  tags=("chosen",) if token_id == step.token_id else ())

    def _show_boundaries(self, *_: object) -> None:
        on = self.bounds_var.get()
        for i, tint in enumerate(TOKEN_TINTS):
            self.output.tag_configure(f"tint{i}", background=tint if on else "")
        self.output.tag_raise("selected")

    # ---------- settings ----------
    def _max_changed(self, *_: object) -> None:
        try:
            self.settings.max_new_tokens = max(1, int(self.max_var.get()))
        except ValueError:
            pass  # mid-edit; keep the previous value

    def _eot_changed(self, *_: object) -> None:
        self.settings.stop_at_end_of_text = self.eot_var.get()

    def _use_last_seed(self) -> None:
        if self.last_seed is not None:
            self.seed_var.set(str(self.last_seed))

    def _reset_settings(self) -> None:
        defaults = Settings()
        for attr, var in self.vars.items():
            var.set(getattr(defaults, attr))
        self.max_var.set(str(defaults.max_new_tokens))
        self.eot_var.set(defaults.stop_at_end_of_text)
        self.seed_var.set("")

    def _update_buttons(self) -> None:
        def enable(widget: ttk.Widget, on: bool) -> None:
            widget.state(["!disabled"] if on else ["disabled"])
        idle = self.busy is None
        enable(self.gen_btn, idle and self.lm is not None)
        enable(self.cont_btn, idle and self.lm is not None and self.n_tokens > 0)
        enable(self.stop_btn, self.busy == "generating")
        enable(self.clear_btn, self.busy != "generating")
        for widget in (self.load_btn, self.browse_btn, self.ckpt_box):
            enable(widget, idle)

    def _on_close(self) -> None:
        self.stop_event.set()
        self.destroy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, help="default: the newest best.pt under models/")
    args = p.parse_args()
    # Started with pythonw (no console), there is nowhere for library warnings to go.
    sys.stdout = sys.stdout or open(os.devnull, "w")
    sys.stderr = sys.stderr or open(os.devnull, "w")
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on high-DPI screens
    except (AttributeError, OSError):
        pass
    Playground(args.checkpoint).mainloop()


if __name__ == "__main__":
    main()
