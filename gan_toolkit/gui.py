"""Desktop workbench for the installed GAN Toolkit commands."""

import argparse
import contextlib
import io
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

try:
    import tkinter as tk
    from tkinter import filedialog, font, messagebox, ttk
    from tkinter.scrolledtext import ScrolledText
except ImportError:  # The CLI and the form's argument logic also run without Tk.
    tk = None

from . import desktop_settings
from .cli import parser_for_cli
from .gui_reports import preview_for, thumbnail_png


TITLES = {
    "neighbors": "Neighbor gallery", "agreement": "Critic agreement",
    "fields": "Spatial critic explorer", "timeline": "Field timeline",
    "corruption": "Corruption localization", "gradients": "Loss gradients",
    "replay": "Replay a failure", "evaluate": "Distribution metrics",
    "auc": "Critic ROC AUC", "compare": "Checkpoint comparison",
    "features": "Feature cache", "sample": "Generate images", "train": "Train a GAN",
}
FREQUENT = {
    "out", "template", "model_file", "model", "epochs", "objective", "count",
    "record_failures", "gallery_count", "compare_critic", "shift_x", "shift_y",
    "raw_margin", "normalized_margin", "loss_file", "real", "weight", "metrics",
}
LABELS = {
    "data_dir": "Training images", "output_dir": "Output folder", "out": "Report file",
    "exports": "Checkpoint exports", "model_path": "Generator model", "k": "Neighbors (k)",
    "fake": "Generated", "real": "Real", "heldout": "Held-out", "batch_size": "Batch size",
}
DIAGNOSTIC_LABELS = {
    "timeline": {"real": "Fixed real images", "generated": "Fixed generated images",
                 "exports": "Checkpoint exports folder", "critic": "Or choose individual checkpoints",
                 "reducer": "Field score reduction", "field_output": "Spatial output head"},
    "corruption": {"clean_dir": "Clean images", "critic": "Spatial critic",
                   "corrupted_dir": "Paired corrupted images", "mask_dir": "Paired masks",
                   "patch_fraction": "Synthetic patch fraction"},
}
REPORT_BUNDLES = {
    "neighbors": ("gallery.html", "neighbors.csv", "summary.json"),
    "fields": ("fields.html", "fields.json"),
    "agreement": ("agreement.html", "agreement.json", "paired_scores.csv"),
    "timeline": ("timeline.html", "timeline.json", "timeline.csv", "timeline-images.csv"),
    "corruption": ("corruption.html", "corruption.json", "corruption.csv"),
}


def workflow_parsers():
    commands = next(action for action in parser_for_cli()._actions
                    if isinstance(action, argparse._SubParsersAction))
    help_text = {a.dest: a.help for a in commands._choices_actions}
    return {name: (parser, help_text.get(name, "")) for name, parser in commands.choices.items()
            if name != "gui"}


def initial_value(action):
    if isinstance(action, argparse._AppendAction):
        return []
    if isinstance(action, argparse._StoreTrueAction):
        return bool(action.default)
    if action.default in (None, argparse.SUPPRESS):
        return ""
    if isinstance(action.default, (list, tuple)):
        return " ".join(map(str, action.default))
    return str(action.default)


def form_arguments(parser, values):
    """Translate form fields to argv; a path is always one argument, including spaces."""
    args = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        option = action.option_strings[-1] if action.option_strings else None
        label = option or action.dest
        value = values[action.dest]
        if isinstance(action, argparse._StoreTrueAction):
            if value:
                args.append(option)
        elif isinstance(action, argparse._AppendAction):
            rows = [tuple(v.strip() for v in row) for row in value if any(v.strip() for v in row)]
            if action.required and not rows:
                raise ValueError(f"Enter at least one {label} row.")
            for row in rows:
                if not all(row):
                    raise ValueError(f"Complete each {label} row or remove it.")
                args.extend([option, *row])
        else:
            value = value.strip()
            if action.required and not value:
                raise ValueError(f"Enter a value for {label}.")
            if option and (not value or (not action.required and value == initial_value(action))):
                continue
            if option:
                args.append(option)
            # Multi-value text fields hold numbers or metric names. Named paths use
            # separate entries above so native Windows paths need no shell quoting.
            args.extend(value.split() if action.nargs in ("+", "*") or isinstance(action.nargs, int)
                        else [value])
    with contextlib.redirect_stderr(io.StringIO()) as errors:
        try:
            parser.parse_args(args)
        except SystemExit as exc:
            raise ValueError(errors.getvalue().strip().splitlines()[-1]) from exc
    return args


def path_kind(command, action):
    name = action.dest
    if name in {"output_dir", "output", "out_dir"}:
        return "newdir"
    if name in {"out", "cache"}:
        return "save"
    if command == "timeline" and name in {"real", "generated"}:
        return "dir"
    if command in {"evaluate", "auc", "compare", "neighbors"} and name in {
            "real", "fake", "train", "heldout", "generated"}:
        return "either"
    if (command == "gradients" and name == "real") or name in {"data_dir", "images", "exports", "calibration", "bundle", "failure", "failure_dir",
                "calibration_dir"} or name.endswith(("_root", "_dir")):
        return "dir"
    return "file" if action.type is Path else None


def report_files(values, cwd=None):
    """Limit discovery to the selected report or the top level of this run."""
    result = []
    for key in ("out", "output_dir", "output", "out_dir"):
        if not values.get(key):
            continue
        path = Path(values[key])
        if cwd is not None and not path.is_absolute():
            path = Path(cwd) / path
        candidates = path.iterdir() if path.is_dir() else [path]
        result.extend(p for p in candidates if p.is_file() and p.suffix.lower() in {".html", ".json", ".csv"})
    return sorted(set(result), key=lambda p: (p.suffix.lower() != ".html", p.name))


def child_command(command, args):
    from .workspace_jobs import worker_command
    return worker_command([command, *args])


def _pick(entry, kind):
    base = getattr(entry.winfo_toplevel(), "working_folder", Path.cwd())
    options = dict(parent=entry, initialdir=base)
    if kind == "file":
        path = filedialog.askopenfilename(**options)
    elif kind == "save":
        path = filedialog.asksaveasfilename(**options)
    else:
        path = filedialog.askdirectory(**options, mustexist=kind != "newdir")
    if path:
        entry.delete(0, "end")
        entry.insert(0, path)


def _entry(parent, row, column, variable, kind=None):
    field = ttk.Frame(parent)
    field.grid(row=row, column=column, sticky="ew")
    field.columnconfigure(0, weight=1)
    entry = ttk.Entry(field, textvariable=variable)
    entry.grid(row=0, column=0, sticky="ew")
    buttons = (("File", "file"), ("Folder", "dir")) if kind == "either" else (("Browse...", kind),) if kind else ()
    for index, (label, picker) in enumerate(buttons, 1):
        ttk.Button(field, text=label, width=8, command=lambda k=picker: _pick(entry, k)).grid(
            row=0, column=index, padx=(4, 0))
    return entry


class Form:
    def __init__(self, parent, command, parser, defaults=None):
        self.defaults = defaults or {}
        self.frame = ttk.Frame(parent)
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(0, weight=1)
        canvas = tk.Canvas(self.frame, highlightthickness=0, background="#f7f8fa")
        scroll = ttk.Scrollbar(self.frame, command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        content = ttk.Frame(canvas, padding=(14, 12))
        window = canvas.create_window(0, 0, window=content, anchor="nw")
        content.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(window, width=e.width))
        self.canvas = canvas
        self.readers = {}
        self.variables = {}
        groups = [[], []]
        for action in parser._actions:
            if not isinstance(action, argparse._HelpAction):
                basic = (action.required or not action.option_strings or action.dest in FREQUENT
                         or action.dest in DIAGNOSTIC_LABELS.get(command, {}))
                groups[0 if basic else 1].append(action)
        self._fields(content, command, groups[0])
        if groups[1]:
            expanded = tk.BooleanVar(value=False)
            panel = ttk.Frame(content)
            button = ttk.Checkbutton(content, text="Advanced options", variable=expanded,
                                     command=lambda: panel.pack(fill="x") if expanded.get() else panel.pack_forget())
            button.pack(anchor="w", pady=(12, 2))
            self._fields(panel, command, groups[1])

    def _fields(self, parent, command, actions):
        for action in actions:
            group = ttk.Frame(parent)
            group.pack(fill="x", pady=(0, 8))
            group.columnconfigure(0, weight=1)
            name = DIAGNOSTIC_LABELS.get(command, {}).get(action.dest) or LABELS.get(
                action.dest, action.dest.replace("_", " ").capitalize())
            if isinstance(action, argparse._AppendAction):
                ttk.Label(group, text=name, style="Field.TLabel").grid(sticky="w")
                self._rows(group, action)
            else:
                value = self.defaults.get(action.dest, initial_value(action))
                if isinstance(value, (tuple, list)):
                    value = " ".join(map(str, value))
                if value is None:
                    value = ""
                if isinstance(action, argparse._StoreTrueAction):
                    var = tk.BooleanVar(value=value)
                    ttk.Checkbutton(group, text=name, variable=var).grid(sticky="w")
                else:
                    var = tk.StringVar(value=value)
                    ttk.Label(group, text=name, style="Field.TLabel").grid(row=0, column=0, sticky="w", pady=(0, 3))
                    if action.choices and action.nargs is None:
                        choices = list(action.choices)
                        if action.default is None:
                            choices.insert(0, "")
                        ttk.Combobox(group, textvariable=var, values=choices, state="readonly").grid(sticky="ew")
                    else:
                        _entry(group, 1, 0, var, path_kind(command, action))
                self.variables[action.dest] = var
                self.readers[action.dest] = var.get
            hint = action.help if action.help not in (None, argparse.SUPPRESS) else ""
            if action.nargs == "+" and action.choices:
                hint = "Space-separated choices: " + ", ".join(action.choices)
            elif isinstance(action.nargs, int) and not isinstance(action, argparse._AppendAction):
                if isinstance(action.metavar, tuple):
                    hint = (hint + "  " if hint else "") + " ".join(action.metavar)
            if hint:
                ttk.Label(group, text=hint, style="Hint.TLabel", wraplength=480).grid(sticky="w", pady=(2, 0))

    def _rows(self, group, action):
        rows = []
        if isinstance(action.metavar, tuple):
            names = action.metavar
        elif action.nargs == 2:
            names = ("NAME", "PATH")
        else:
            names = (action.metavar or action.dest.upper(),)
        ttk.Label(group, text="  /  ".join(names), style="Hint.TLabel").grid(sticky="w")
        box = ttk.Frame(group)
        box.grid(sticky="ew")
        def add(initial=()):
            line = ttk.Frame(box)
            line.pack(fill="x", pady=2)
            line.columnconfigure(len(names) - 1, weight=1)
            values = [tk.StringVar(value=str(initial[i]) if i < len(initial) else "") for i in range(len(names))]
            ttk.Entry(line, textvariable=values[0], width=13).grid(row=0, column=0, sticky="ew", padx=(0, 4))
            if len(names) == 2:
                _entry(line, 0, 1, values[1], "dir" if action.dest in {"pool", "pools"} else "file")
            def remove():
                rows.remove(values)
                line.destroy()
            ttk.Button(line, text="Remove", width=8, command=remove).grid(row=0, column=len(names), padx=(4, 0))
            rows.append(values)
        initial = self.defaults.get(action.dest) or []
        if initial:
            for v in initial:
                add(v if isinstance(v, (tuple, list)) else (v,))
        else:
            for _ in range(2 if action.dest in {"critic", "critics"} else 1):
                add()
        ttk.Button(group, text="Add row", command=add).grid(sticky="w", pady=(3, 0))
        self.readers[action.dest] = lambda: [tuple(v.get() for v in row) for row in rows]

    def values(self):
        return {name: read() for name, read in self.readers.items()}


class Workbench:
    def __init__(self, root, workspace=None):
        from .run_browser import RunBrowser

        self.root = root
        self.workspace = desktop_settings.initial_workspace(workspace)
        self.root.working_folder = self.workspace
        self.batch = None
        root.title("GAN Toolkit")
        root.geometry("1110x760")
        root.minsize(720, 500)
        style = ttk.Style(root)
        style.theme_use("clam")
        faces = set(font.families(root))
        family = next((f for f in ("Inter", "Source Sans 3", "Segoe UI", "DejaVu Sans") if f in faces), "Helvetica")
        style.configure(".", font=(family, 10), background="#f7f8fa")
        style.configure("TButton", padding=(8, 5))
        style.configure("Accent.TButton", foreground="white", background="#175f54")
        style.map("Accent.TButton", background=[("disabled", "#667576"), ("active", "#104e45")])
        style.configure("Heading.TLabel", font=(family, 19, "bold"), foreground="#1a3633")
        style.configure("Field.TLabel", font=(family, 10, "bold"))
        style.configure("Hint.TLabel", foreground="#475761")
        self.workflows = workflow_parsers()
        self.forms = {}
        self.names = [s for s in TITLES if s in self.workflows]
        self.names.extend(s for s in self.workflows if s not in self.names)
        self.events = queue.Queue(maxsize=1024)
        self.process = None
        self.closing = False
        self.report_paths = []

        root.columnconfigure(1, weight=1)
        root.rowconfigure(1, weight=1)
        toolbar = ttk.Frame(root, padding=(12, 6))
        toolbar.grid(row=0, column=0, columnspan=2, sticky="ew")
        self.mode = tk.StringVar(value="browser")
        for mode, title, callback in (("browser", "Run browser", self.show_browser),
                                      ("manual", "Manual tools", self.show_manual)):
            ttk.Radiobutton(toolbar, value=mode, text=title, variable=self.mode,
                            command=callback, style="Toolbutton").pack(side="left", padx=(0, 5))
        self.queue_link = ttk.Button(toolbar, text="View queue", command=self.show_queue)
        nav = tk.Frame(root, bg="#173b38", padx=12, pady=16)
        self.nav_frame = nav
        nav.grid(row=1, column=0, sticky="nsew")
        tk.Label(nav, text="GAN Toolkit", font=(family, 16, "bold"), fg="white",
                 bg="#173b38").pack(anchor="w", padx=4, pady=(0, 18))
        self.nav = tk.Listbox(nav, height=len(self.names), width=22, activestyle="dotbox",
                              font=(family, 10), bg="#173b38", fg="#ebf2f2", bd=0,
                              highlightthickness=0, selectbackground="#326b62", selectforeground="white",
                              exportselection=False)
        self.nav.pack(fill="both", expand=True)
        for name in self.names:
            self.nav.insert("end", TITLES.get(name, name.title()))
        self.nav.bind("<<ListboxSelect>>", self.select)
        main = ttk.Frame(root, padding=(16, 14))
        self.manual_frame = main
        main.grid(row=1, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(2, weight=1)
        self.title = ttk.Label(main, style="Heading.TLabel")
        self.title.grid(row=0, sticky="w")
        self.description = ttk.Label(main, style="Hint.TLabel", wraplength=570)
        self.description.grid(row=1, sticky="w", pady=(2, 14))
        self.tabs = ttk.Notebook(main)
        self.tabs.grid(row=2, sticky="nsew")
        self.setup = ttk.Frame(self.tabs)
        self.log = ScrolledText(self.tabs, font="TkFixedFont", bg="#16292b", fg="#e7efed",
                                wrap="word", state="disabled", padx=10, pady=8)
        reports = ttk.Frame(self.tabs, padding=12)
        reports.columnconfigure(0, weight=1)
        reports.rowconfigure(2, weight=1)
        self.tabs.add(self.setup, text="Setup")
        self.tabs.add(self.log, text="Run log")
        self.tabs.add(reports, text="Reports")
        self.preview = ttk.Frame(reports)
        self.preview.grid(row=0, column=0, sticky="ew")
        self.thumbnails = []
        ttk.Label(reports, text="Report files", style="Field.TLabel").grid(row=1, column=0, sticky="w", pady=(0, 4))
        self.results = tk.Listbox(reports, height=3, font=(family, 11), activestyle="dotbox", exportselection=False)
        self.results.grid(row=2, column=0, sticky="nsew")
        self.results.bind("<Double-1>", lambda _: self.open_selected())
        self.results.bind("<Return>", lambda _: self.open_selected())
        report_actions = ttk.Frame(reports)
        report_actions.grid(row=3, column=0, sticky="ew", pady=(8, 0))
        ttk.Button(report_actions, text="Open selected report", command=self.open_selected).pack(side="left")
        ttk.Button(report_actions, text="Browse reports...", command=self.browse_report).pack(side="left", padx=6)
        actions = ttk.Frame(main)
        actions.grid(row=3, sticky="ew", pady=(12, 0))
        self.status = tk.StringVar(value="Ready")
        ttk.Label(actions, textvariable=self.status, style="Hint.TLabel").pack(side="left")
        self.run_button = ttk.Button(actions, text="Run", style="Accent.TButton", command=self.start)
        self.run_button.pack(side="right")
        self.stop_button = ttk.Button(actions, text="Stop", state="disabled", command=self.stop)
        self.stop_button.pack(side="right", padx=5)
        self.nav.selection_set(0)
        self.command = None
        self.select()
        self.browser = RunBrowser(root, self.workspace, on_workspace=self.set_workspace, on_open=self.open_report,
                                  on_manual=self.open_manual, on_run=self.run_batch, load_options=desktop_settings.load_options,
                                  save_options=desktop_settings.save_options)
        self.browser.frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.show_browser()
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            root.bind(event, self._scroll, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_id = root.after(70, self.poll)

    def set_workspace(self, path):
        self.workspace = Path(path).resolve()
        self.root.working_folder = self.workspace
        # Manual fields from the previous workspace can contain relative paths.
        for form in self.forms.values():
            form.frame.destroy()
        self.forms.clear()
        self.command = None
        self.select()
        try:
            desktop_settings.remember_workspace(self.workspace)
        except OSError as exc:
            self.status.set(f"Could not remember folder: {exc}")

    def show_browser(self):
        self.mode.set("browser")
        self.manual_frame.grid_remove()
        self.nav_frame.grid_remove()
        self.browser.frame.grid()

    def show_manual(self):
        self.mode.set("manual")
        self.browser.frame.grid_remove()
        self.manual_frame.grid()
        self.nav_frame.grid()

    def open_manual(self, command, defaults):
        if self.process is not None:
            return
        if command in self.names:
            self.nav.selection_clear(0, "end")
            self.nav.selection_set(self.names.index(command))
            self.select()
            self.forms[command].frame.destroy()
            parser = self.workflows[command][0]
            self.forms[command] = Form(self.setup, command, parser, defaults)
            self.forms[command].frame.pack(fill="both", expand=True)
            self.tabs.select(0)
        self.show_manual()

    def show_queue(self):
        if self.batch is not None:
            self.batch.window.deiconify()
            self.batch.window.lift()

    def run_batch(self, run, actions, selected_keys, on_finish):
        from .batch_window import BatchWindow

        if self.batch is not None or self.process is not None or not selected_keys:
            return
        self.browser.set_busy(True)
        self.run_button.configure(state="disabled")
        self.queue_link.pack(side="right")

        def completed():
            self.batch = None
            self.queue_link.pack_forget()
            if self.closing:
                self._destroy()
                return
            self.run_button.configure(state="normal")
            self.browser.set_busy(False)
            on_finish()

        self.batch = BatchWindow(self.root, self.workspace, run, actions, selected_keys, completed)

    def select(self, _event=None):
        selection = self.nav.curselection()
        if not selection:
            return
        command = self.names[selection[0]]
        if self.command == command:
            return
        if self.command is not None:
            self.forms[self.command].frame.pack_forget()
        self.command = command
        parser, description = self.workflows[command]
        if command not in self.forms:
            self.forms[command] = Form(self.setup, command, parser)
        self.forms[command].frame.pack(fill="both", expand=True)
        self.title.configure(text=TITLES.get(command, command.title()))
        self.description.configure(text=description)
        self.tabs.select(0)

    def _scroll(self, event):
        canvas = self.forms[self.command].canvas
        if str(event.widget).startswith(str(canvas)) and self.tabs.index("current") == 0:
            amount = (1 if getattr(event, "num", 0) == 5 else -1 if getattr(event, "num", 0) == 4
                      else -int(event.delta / 120) if abs(event.delta) >= 120 else -int(event.delta))
            canvas.yview_scroll(amount, "units")

    def write_log(self, line, clear=False):
        self.log.configure(state="normal")
        if clear:
            self.log.delete("1.0", "end")
        self.log.insert("end", line)
        if int(self.log.index("end-1c").split(".")[0]) > 4000:
            self.log.delete("1.0", "501.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self):
        if self.process is not None or self.batch is not None:
            return
        from .workspace_jobs import worker_env

        self.run_values = self.forms[self.command].values()
        self.started_at = time.time()
        try:
            args = form_arguments(self.workflows[self.command][0], self.run_values)
            argv = child_command(self.command, args)
            proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                    cwd=self.workspace, env=worker_env())
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot start workflow", str(exc), parent=self.root)
            return
        self.process = proc
        self.browser.set_busy(True)
        self.stopping = False
        self.status.set("Running " + TITLES.get(self.command, self.command))
        self.run_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.nav.configure(state="disabled")
        self.display_reports([])
        command = [sys.executable, "-m", "gan_toolkit", self.command, *args]
        preview = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
        self.write_log(preview + "\n\n", clear=True)
        self.tabs.select(1)

        def read_output():
            with proc.stdout:
                for line in proc.stdout:
                    self.events.put(line)
            self.events.put(proc.wait())
        threading.Thread(target=read_output, daemon=True).start()

    def poll(self):
        lines = []
        code = None
        for _ in range(150):
            try:
                item = self.events.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, int):
                code = item
                break
            lines.append(item)
        if lines:
            self.write_log("".join(lines))
        if code is not None:
            self.process = None
            if self.closing:
                self._destroy()
                return
            self.run_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
            self.nav.configure(state="normal")
            self.browser.set_busy(False)
            self.browser.refresh()
            self.status.set("Stopped" if self.stopping else "Completed" if code == 0 else f"Failed (exit {code})")
            try:
                if code == 0:
                    self.report_paths = report_files(self.run_values, self.workspace)
                elif self.command == "train" and self.run_values.get("record_failures"):
                    failure = self.workspace / self.run_values["output_dir"] / "first-failure" / "failure.json"
                    if failure.is_file() and failure.stat().st_mtime >= self.started_at:
                        self.report_paths = [failure]
            except OSError as exc:
                self.write_log(f"Could not list reports: {exc}\n")
            if self.report_paths:
                self.display_reports(self.report_paths)
                self.tabs.select(2)
        self.poll_id = self.root.after(70, self.poll)

    def stop(self):
        proc = self.process
        if proc is not None and proc.poll() is None:
            self.stopping = True
            self.status.set("Stopping...")
            self.stop_button.configure(state="disabled")
            proc.terminate()
            self.root.after(1800, lambda: proc.kill() if proc.poll() is None else None)

    def close(self):
        if self.batch is not None:
            if messagebox.askyesno("Close GAN Toolkit", "Cancel the active queue and close?", parent=self.root):
                self.closing = True
                self.batch.stop()
            return
        if self.process is not None:
            if messagebox.askyesno("Close GAN Toolkit", "Stop the running workflow and close?",
                                   parent=self.root):
                self.closing = True
                self.stop()
            return
        self._destroy()

    def _destroy(self):
        self.browser.close()
        self.root.after_cancel(self.poll_id)
        self.root.destroy()

    def display_reports(self, paths):
        self.report_paths = list(paths)
        self.results.delete(0, "end")
        for path in self.report_paths:
            self.results.insert("end", path.name)
        if self.report_paths:
            self.results.selection_set(0)
        for widget in self.preview.winfo_children():
            widget.destroy()
        self.thumbnails.clear()
        try:
            preview = preview_for(self.report_paths)
            if preview:
                title, cards, note = preview
                ttk.Label(self.preview, text=title, style="Field.TLabel").pack(anchor="w", pady=(0, 6))
                row = ttk.Frame(self.preview)
                row.pack(fill="x")
                for i, card in enumerate(cards):
                    row.columnconfigure(i, weight=1, uniform="card")
                    tile = ttk.Frame(row)
                    tile.grid(row=0, column=i, sticky="nsew", padx=(0, 4))
                    if card.image:
                        payload = thumbnail_png(card.image)
                        if payload:
                            photo = tk.PhotoImage(master=self.root, data=payload, format="png")
                            self.thumbnails.append(photo)
                            ttk.Label(tile, image=photo).pack(anchor="w")
                    ttk.Label(tile, text=card.label, style="Field.TLabel", wraplength=150).pack(anchor="w")
                    ttk.Label(tile, text=card.detail, wraplength=150).pack(anchor="w")
                ttk.Label(self.preview, text=note, style="Hint.TLabel",
                          wraplength=510).pack(anchor="w", pady=(6, 14))
        except (OSError, ValueError, KeyError, IndexError, tk.TclError) as exc:
            ttk.Label(self.preview, text=f"Preview unavailable: {exc}", style="Hint.TLabel").pack(anchor="w")

    def open_selected(self):
        selection = self.results.curselection()
        if selection:
            self.open_report(self.report_paths[selection[0]])

    def browse_report(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=(
            ("Toolkit reports", "*.html *.json *.csv"), ("All files", "*")))
        if path:
            self.open_artifact(Path(path))

    def open_artifact(self, path):
        path = Path(path)
        for command, bundle in REPORT_BUNDLES.items():
            if path.name in bundle and (path.parent / bundle[0]).is_file() and self.process is None:
                self.show_manual()
                self.nav.selection_clear(0, "end")
                self.nav.selection_set(self.names.index(command))
                self.select()
                self.display_reports([path.parent / name for name in bundle if (path.parent / name).is_file()])
                self.tabs.select(2)
                return
        self.open_report(path)

    def open_report(self, path):
        from .workspace_viewer import open_artifact

        open_artifact(self.root, path)


def launch(workspace=None):
    if tk is None:
        raise ValueError("The desktop GUI needs Python with Tk support. On Debian or Ubuntu install python3-tk.")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise ValueError(f"Could not open the desktop GUI. Launch it from a graphical session. ({exc})") from exc
    app = Workbench(root, workspace)
    try:
        desktop_settings.remember_workspace(app.workspace)
    except OSError as exc:
        app.browser.status.set(f"Could not remember folder: {exc}")
    root.mainloop()
