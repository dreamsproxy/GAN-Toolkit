"""Workspace-first desktop view for inspecting runs and planning analyses."""

from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .workspace import scan_workspace
from .workspace_plan import build_plan, infer_inputs

RUN_REDUCER = "Use run setting"


def relative_name(path, base):
    path = Path(path)
    try:
        return str(path.relative_to(base)) if path != base else path.name or str(path)
    except ValueError:
        return str(path)


def apply_overrides(inferred, saved):
    keys = {field.name for field in fields(inferred)}
    values = {key: value for key, value in saved.items() if key in keys}
    for key in ("real", "generated", "train", "definitions"):
        if values.get(key):
            values[key] = Path(values[key])
    return replace(inferred, **values)


def _table(parent, labels, *, heights=8, selectmode="browse"):
    body = ttk.Frame(parent)
    body.rowconfigure(0, weight=1)
    body.columnconfigure(0, weight=1)
    table = ttk.Treeview(body, columns=[l[0] for l in labels], show="headings",
                         selectmode=selectmode, height=heights)
    for name, text, width, stretch in labels:
        table.heading(name, text=text, anchor="w")
        table.column(name, width=width, minwidth=min(70, width), stretch=stretch, anchor="w")
    bar = ttk.Scrollbar(body, orient="vertical", command=table.yview)
    table.configure(yscrollcommand=bar.set)
    table.grid(row=0, column=0, sticky="nsew")
    bar.grid(row=0, column=1, sticky="ns")
    return body, table


class RunBrowser:
    def __init__(self, parent, workspace, *, on_workspace, on_open, on_manual, on_run,
                 load_options, save_options):
        self.frame = ttk.Frame(parent, padding=(15, 12))
        self.frame.columnconfigure(0, weight=1)
        self.frame.rowconfigure(2, weight=1)
        self.workspace = Path(workspace).expanduser().resolve()
        self.on_workspace, self.on_open, self.on_manual, self.on_run = on_workspace, on_open, on_manual, on_run
        self.load_options, self.save_options = load_options, save_options
        self.catalog = self.run = self.inputs = self.inferred = None
        self.actions = []
        self.overrides = {}
        self.busy = self.closed = False
        self.scan_id = self.plan_id = 0
        self.cancel_scan = threading.Event()
        self.events = queue.SimpleQueue()
        self.visible_files = []
        self.file_paths = {}
        self.filter = tk.StringVar(master=parent)
        self.directory = tk.StringVar(master=parent, value=str(self.workspace))
        self.status = tk.StringVar(master=parent)
        self.title = tk.StringVar(master=parent, value="Select a run")
        self.summary = tk.StringVar(master=parent)
        self.file_filter = tk.StringVar(master=parent)
        self.action_note = tk.StringVar(master=parent)
        self.runs_by_id = {}
        self._layout()
        self.poll_id = self.frame.after(80, self._poll)
        self.refresh()

    def _layout(self):
        ttk.Label(self.frame, text="Run browser", style="Heading.TLabel").grid(row=0, sticky="w")
        location = ttk.Frame(self.frame)
        location.grid(row=1, sticky="ew", pady=(7, 14))
        location.columnconfigure(1, weight=1)
        ttk.Label(location, text="Working folder").grid(row=0, column=0, padx=(0, 8))
        self.folder_entry = ttk.Entry(location, textvariable=self.directory)
        self.folder_entry.grid(row=0, column=1, sticky="ew")
        self.folder_entry.bind("<Return>", lambda _: self._change(self.directory.get()))
        ttk.Button(location, text="Choose folder...", command=self._choose).grid(row=0, column=2, padx=5)
        ttk.Button(location, text="Refresh", command=lambda: self._change(self.directory.get())).grid(row=0, column=3)
        split = ttk.Panedwindow(self.frame, orient="horizontal")
        split.grid(row=2, sticky="nsew")
        left = ttk.Frame(split, width=225, padding=(0, 0, 10, 0))
        right = ttk.Frame(split, padding=(12, 0, 0, 0))
        split.add(left, weight=1)
        split.add(right, weight=4)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)
        ttk.Label(left, text="Find runs", style="Field.TLabel").grid(row=0, sticky="w")
        search = ttk.Entry(left, textvariable=self.filter, width=18)
        search.grid(row=1, sticky="ew", pady=(4, 6))
        tree_frame, self.runs_tree = _table(left, [("name", "Run folder", 198, True)])
        tree_frame.grid(row=2, sticky="nsew")
        self.filter.trace_add("write", lambda *_: self._fill_runs(select_first=True))
        self.runs_tree.bind("<<TreeviewSelect>>", self._select_run)
        ttk.Button(left, text="Workspace files", command=self.show_workspace_files).grid(row=3, sticky="ew", pady=(6, 0))
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=1)
        ttk.Label(right, textvariable=self.title, style="Heading.TLabel", wraplength=580).grid(row=0, sticky="w")
        ttk.Label(right, textvariable=self.summary, style="Hint.TLabel", wraplength=570).grid(row=1, sticky="w", pady=(1, 10))
        self.tabs = ttk.Notebook(right)
        self.tabs.grid(row=2, sticky="nsew")
        self.analysis_tab = ttk.Frame(self.tabs, padding=9)
        self.files_tab = ttk.Frame(self.tabs, padding=9)
        self.inputs_tab = ttk.Frame(self.tabs, padding=9)
        self.tabs.add(self.analysis_tab, text="Analyses")
        self.tabs.add(self.files_tab, text="Files")
        self.tabs.add(self.inputs_tab, text="Inputs")
        self._analysis_ui()
        self._files_ui()
        self._inputs_ui()
        ttk.Label(self.frame, textvariable=self.status, style="Hint.TLabel", wraplength=950).grid(row=3, sticky="w", pady=(8, 0))

    def _analysis_ui(self):
        page = self.analysis_tab
        page.columnconfigure(0, weight=1)
        page.rowconfigure(1, weight=1)
        self.queue_button = ttk.Button(page, text="Run all missing", style="Accent.TButton",
                                       command=lambda: self._queue(all_missing=True))
        self.queue_button.grid(row=0, column=0, sticky="w", pady=(0, 8))
        self.run_selected = ttk.Button(page, text="Run selected", command=self._queue)
        self.run_selected.grid(row=0, column=1, sticky="e", pady=(0, 8))
        box, self.jobs_tree = _table(page, [("name", "Analysis", 210, True), ("status", "Status", 115, False)],
                                     selectmode="extended")
        box.grid(row=1, columnspan=2, sticky="nsew")
        self.jobs_tree.bind("<<TreeviewSelect>>", lambda _: self._update_buttons())
        self.jobs_tree.bind("<Double-1>", self._job_double)
        ttk.Label(page, textvariable=self.action_note, style="Hint.TLabel", wraplength=500).grid(
            row=2, columnspan=2, sticky="w", pady=(7, 4))
        controls = ttk.Frame(page)
        controls.grid(row=3, sticky="w")
        self.configure_button = ttk.Button(controls, text="Edit inputs...", command=lambda: self.tabs.select(self.inputs_tab))
        self.configure_button.pack(side="left")
        self.result_button = ttk.Button(controls, text="Open result", command=self._open_job)
        self.result_button.pack(side="left", padx=5)
        self.manual_button = ttk.Button(page, text="Open in manual tools", command=self._manual)
        self.manual_button.grid(row=3, column=1, sticky="e")

    def _files_ui(self):
        page = self.files_tab
        page.columnconfigure(1, weight=1)
        page.rowconfigure(1, weight=1)
        ttk.Label(page, text="Find file").grid(row=0, column=0, padx=(0, 6))
        ttk.Entry(page, textvariable=self.file_filter).grid(row=0, column=1, sticky="ew", pady=(0, 6))
        self.file_filter.trace_add("write", lambda *_: self._fill_files())
        box, self.files_tree = _table(page, [("path", "Location", 340, True), ("kind", "Kind", 104, False)])
        box.grid(row=1, columnspan=2, sticky="nsew")
        self.files_tree.bind("<Double-1>", lambda _: self._open_file())
        self.files_tree.bind("<Return>", lambda _: self._open_file())
        self.open_button = ttk.Button(page, text="Open selected", command=self._open_file)
        self.open_button.grid(row=2, columnspan=2, sticky="e", pady=(5, 0))

    def _inputs_ui(self):
        tab = self.inputs_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(0, weight=1)
        canvas = tk.Canvas(tab, width=1, height=1, highlightthickness=0,
                           background=ttk.Style(tab).lookup("TFrame", "background"))
        bar = ttk.Scrollbar(tab, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        bar.grid(row=0, column=1, sticky="ns")
        page = ttk.Frame(canvas)
        window = canvas.create_window(0, 0, window=page, anchor="nw")
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(window, width=event.width))
        page.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        page.columnconfigure(1, weight=1)
        self.input_vars = {}
        self.combos = {}
        for index, (key, title) in enumerate((("real", "Held-out real"), ("train", "Training images"),
                                              ("generated", "Generated images"), ("definitions", "Custom layers"))):
            var = tk.StringVar(master=page)
            self.input_vars[key] = var
            ttk.Label(page, text=title).grid(row=index, column=0, sticky="w", padx=(0, 6), pady=(0, 5))
            entry = ttk.Combobox(page, textvariable=var, width=20)
            entry.grid(row=index, column=1, sticky="ew", pady=(0, 5))
            self.combos[key] = entry
            ttk.Button(page, text="Browse...", command=lambda k=key: self._input_pick(k)).grid(
                row=index, column=2, padx=(5, 0), pady=(0, 5))
        for i, (key, title) in enumerate((("count", "Sample count"), ("seed", "Seed"), ("field_output", "Spatial output")), 4):
            self.input_vars[key] = tk.StringVar(master=page)
            ttk.Label(page, text=title).grid(row=i, column=0, sticky="w", pady=(0, 5))
            ttk.Entry(page, textvariable=self.input_vars[key], width=14).grid(row=i, column=1, sticky="w", pady=(0, 5))
        self.input_vars["reducer"] = tk.StringVar(master=page)
        ttk.Label(page, text="Critic score reduction").grid(row=7, column=0, sticky="w", pady=(0, 5))
        ttk.Combobox(page, textvariable=self.input_vars["reducer"], values=(RUN_REDUCER, "mean", "sum"),
                     state="readonly", width=17).grid(row=7, column=1, sticky="w", pady=(0, 5))
        self.input_vars["spatial"] = tk.BooleanVar(master=page)
        ttk.Checkbutton(page, text="Critic outputs a spatial field", variable=self.input_vars["spatial"]).grid(
            row=8, columnspan=3, sticky="w")
        def wheel(event):
            if page.winfo_height() > canvas.winfo_height():
                up = event.num == 4 or getattr(event, "delta", 0) > 0
                canvas.yview_scroll(-2 if up else 2, "units")
            return "break"
        for widget in [canvas, page, *page.winfo_children()]:
            for binding in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(binding, wheel)
        controls = ttk.Frame(tab)
        controls.grid(row=1, columnspan=2, sticky="w", pady=(6, 0))
        self.apply_button = ttk.Button(controls, text="Apply to this run", command=self.apply_inputs)
        self.apply_button.pack(side="left")
        ttk.Button(controls, text="Use detected inputs", command=self.reset_inputs).pack(side="left", padx=5)

    def _choose(self):
        folder = filedialog.askdirectory(parent=self.frame, initialdir=self.workspace, mustexist=True)
        if folder:
            self._change(folder)

    def _change(self, value):
        try:
            path = Path(value).expanduser()
            path = (self.workspace / path).resolve()
            if not path.is_dir():
                raise ValueError(f"Folder does not exist: {path}")
            if self.busy and path != self.workspace:
                raise ValueError("Stop the current queue before switching folders.")
            if path != self.workspace:
                self.on_workspace(path)
                self.workspace = path
                self.run = None
                self.catalog = None
                self.filter.set("")
                self.file_filter.set("")
                self.show_workspace_files()
            self.directory.set(str(path))
            self.refresh()
        except (OSError, ValueError) as exc:
            self.status.set(str(exc))

    def _background(self, kind, token, work):
        # Tk state is read or updated only by the main thread.
        events = self.events
        def perform():
            try:
                events.put((kind, token, work(), None))
            except Exception as exc:
                events.put((kind, token, None, str(exc)))
        threading.Thread(target=perform, daemon=True).start()

    def refresh(self):
        if self.closed:
            return
        self.scan_id += 1
        self.plan_id += 1
        self.actions = []
        self._fill_jobs()
        self.status.set(f"Scanning {self.workspace} ...")
        folder = self.workspace
        self.cancel_scan.set()
        self.cancel_scan = threading.Event()
        cancel = self.cancel_scan
        self._background("scan", self.scan_id, lambda: scan_workspace(folder, cancelled=cancel.is_set))

    def _poll(self):
        if self.closed:
            return
        while not self.events.empty():
            kind, token, result, error = self.events.get()
            if kind == "scan" and token == self.scan_id:
                if error:
                    self.catalog = self.run = None
                    self._fill_runs()
                    self.show_workspace_files()
                    self.status.set(error)
                else:
                    previous = self.run.path if self.run else None
                    self.catalog = result
                    self._fill_runs(previous, select_first=True)
                    if not self.runs_tree.selection():
                        self.show_workspace_files()
                    self.status.set(self._scan_status())
            elif kind == "plan" and token == self.plan_id and self.run:
                if error:
                    self.status.set(f"Could not plan analyses. {error}")
                    self.action_note.set("Check Inputs to adjust this run.")
                else:
                    self.actions = result
                    self._fill_jobs()
                    self.status.set(self._scan_status())
        self.poll_id = self.frame.after(80, self._poll)

    def _scan_status(self):
        if self.catalog is None:
            return ""
        status = f"{len(self.catalog.runs)} runs in {self.workspace}"
        if self.catalog.warnings:
            status += f"  ·  {self.catalog.warnings[0]}"
        return status

    def _fill_runs(self, keep=None, select_first=False):
        previous = keep or (self.run.path if self.run else None)
        self.runs_tree.delete(*self.runs_tree.get_children())
        self.runs_by_id.clear()
        if self.catalog is None:
            return
        needle = self.filter.get().strip().casefold()
        chosen = None
        for run in self.catalog.runs:
            label = relative_name(run.path, self.workspace)
            if needle not in label.casefold():
                continue
            key = str(len(self.runs_by_id))
            self.runs_by_id[key] = run
            self.runs_tree.insert("", "end", iid=key, values=(label,))
            if previous == run.path:
                chosen = key
        if chosen is None and (select_first or previous is not None) and self.runs_by_id:
            chosen = next(iter(self.runs_by_id))
        if chosen is not None:
            self.runs_tree.selection_set(chosen)
            self._show_run(self.runs_by_id[chosen])
        elif self.run is not None:
            self.show_workspace_files()

    def _select_run(self, _event=None):
        selection = self.runs_tree.selection()
        if selection:
            run = self.runs_by_id.get(selection[0])
            if run and self.run is not run:
                self._show_run(run)

    def _show_run(self, run):
        self.run = run
        self.title.set(run.path.name or str(run.path))
        reports = sum(a.kind == "report" for a in run.assets)
        models = [name for name in ("generator", "critic")
                  if getattr(run, name) or any(getattr(c, name) for c in run.checkpoints)]
        self.summary.set(f"{' + '.join(models).capitalize() or 'No saved models'}   ·   {len(run.checkpoints)} checkpoints   ·   {reports} reports")
        self.tabs.tab(self.analysis_tab, state="normal")
        self.tabs.tab(self.inputs_tab, state="normal")
        self.tabs.select(self.analysis_tab)
        self.file_filter.set("")
        self._files(run)
        self.inferred = infer_inputs(self.catalog, run)
        self.overrides = self.load_options(self.workspace, run.path) or {}
        self.inputs = apply_overrides(self.inferred, self.overrides)
        self._load_input_fields()
        self._plan()

    def _plan(self):
        self.plan_id += 1
        self.actions = []
        self._fill_jobs()
        self.action_note.set("Checking inputs and existing outputs...")
        catalog, run, inputs = self.catalog, self.run, self.inputs
        self._background("plan", self.plan_id, lambda: build_plan(catalog, run, inputs))

    def _files(self, run):
        assets = run.assets if run else self.catalog.assets if self.catalog else ()
        paths = {a.path: (a.kind, a.role) for a in assets}
        for r in ([run] if run else self.catalog.runs if self.catalog else ()):
            for pair in [r, *r.checkpoints]:
                for key in ("generator", "critic"):
                    model = getattr(pair, key)
                    if model is not None:
                        paths[model] = ("model", key)
        self.visible_files = sorted(paths.items(), key=lambda item: (item[1][0] != "report", str(item[0]).casefold()))
        self._fill_files()

    def show_workspace_files(self):
        self.plan_id += 1
        self.run = self.inputs = self.inferred = None
        self.actions = []
        self.runs_tree.selection_remove(*self.runs_tree.selection())
        self.title.set("Workspace files")
        self._files(None)
        if self.filter.get().strip() and self.catalog and self.catalog.runs and not self.runs_by_id:
            self.summary.set(f"No runs match your search. Showing all {len(self.visible_files)} workspace items.")
        else:
            self.summary.set(f"{len(self.visible_files)} discovered items" if self.visible_files else
                             "Choose a folder containing GAN runs, checkpoints or existing results.")
        self.tabs.select(self.files_tab)
        self.tabs.tab(self.analysis_tab, state="disabled")
        self.tabs.tab(self.inputs_tab, state="disabled")
        self._fill_jobs()

    def _fill_files(self):
        self.files_tree.delete(*self.files_tree.get_children())
        self.file_paths = {}
        needle = self.file_filter.get().strip().casefold()
        for path, (kind, role) in self.visible_files:
            label = relative_name(path, self.workspace)
            if needle and needle not in f"{label} {kind} {role}".casefold():
                continue
            key = str(len(self.file_paths))
            self.file_paths[key] = path
            self.files_tree.insert("", "end", iid=key, values=(label, role or kind))
        if self.file_paths:
            self.files_tree.selection_set(next(iter(self.file_paths)))

    def _open_file(self):
        selected = self.files_tree.selection()
        if selected:
            self.on_open(self.file_paths[selected[0]])

    def _fill_jobs(self):
        self.jobs_tree.delete(*self.jobs_tree.get_children())
        statuses = {"ready": "Ready", "complete": "Complete", "blocked": "Needs input"}
        for action in self.actions:
            status = statuses.get(action.status, action.status)
            if action.prior_report and action.status != "complete":
                status = "Prior report"
            if action.key == "sample" and action.status == "blocked" and self.inputs and self.inputs.generated:
                status = "Provided"
            self.jobs_tree.insert("", "end", iid=action.key, values=(action.label, status))
        if self.actions:
            highlighted = next((a for a in self.actions if a.status == "complete"
                                and a.key != "sample" and not a.key.endswith("-features")), None)
            highlighted = highlighted or next((a for a in self.actions if a.prior_report), None)
            highlighted = highlighted or next((a for a in self.actions if a.status == "ready"), self.actions[0])
            self.jobs_tree.selection_set(highlighted.key)
            self.jobs_tree.see(highlighted.key)
        self._update_buttons()

    def _update_buttons(self):
        selected = set(self.jobs_tree.selection())
        picked = [action for action in self.actions if action.key in selected]
        notes = list(dict.fromkeys(a.reason for a in picked if a.reason))
        required = {key for a in picked for key in a.dependencies}
        prereqs = [a.label for a in self.actions if a.key in required and a.status != "complete"]
        if prereqs:
            notes.append("Runs first: " + ", ".join(prereqs))
        if len(picked) == 1 and picked[0].prior_report and picked[0].status != "complete":
            notes.append("Open the prior report to review it.")
            if picked[0].status == "ready":
                notes.append("Use Run selected to repeat it with the current inputs.")
        self.action_note.set("  ".join(notes))
        self.result_button.configure(state="normal" if len(picked) == 1 and (
            picked[0].status == "complete" or picked[0].prior_report) else "disabled")
        count = sum(a.status == "ready" and not a.prior_report for a in self.actions)
        ready = count > 0
        self.queue_button.configure(text=f"Run all missing ({count})" if count else "Run all missing",
                                    state="normal" if ready and not self.busy else "disabled")
        self.run_selected.configure(state="normal" if any(a.status == "ready" for a in picked) and not self.busy else "disabled")
        self.configure_button.configure(state="normal" if self.run else "disabled")
        self.manual_button.configure(state="normal" if self.run and len(picked) == 1 else "disabled")

    def _queue(self, all_missing=False):
        if self.busy or self.run is None:
            return
        selected = set(self.jobs_tree.selection())
        if all_missing:
            keys = [a.key for a in self.actions if a.status == "ready" and not a.prior_report]
        else:
            keys = [a.key for a in self.actions if a.status == "ready" and a.key in selected]
        if keys:
            self.on_run(self.run, list(self.actions), keys, self.refresh)

    def _open_job(self):
        selected = self.jobs_tree.selection()
        if len(selected) != 1:
            return
        action = next((a for a in self.actions if a.key == selected[0]), None)
        if action is None:
            return
        if action.status == "complete" and action.output:
            path = next((p for suffix in (".html", ".json") for p in action.artifacts if p.suffix == suffix),
                        action.output)
        else:
            path = action.prior_report
        if path:
            self.on_open(path)

    def _job_double(self, event):
        row = self.jobs_tree.identify_row(event.y)
        action = next((a for a in self.actions if a.key == row), None)
        if action is None:
            return
        if action.status == "complete" or action.prior_report:
            self.jobs_tree.selection_set(row)
            self._open_job()
        elif action.status == "blocked":
            self.tabs.select(self.inputs_tab)
        else:
            self._manual()

    def _manual(self):
        selected = self.jobs_tree.selection()
        if len(selected) != 1 or self.run is None:
            return
        action = next((a for a in self.actions if a.key == selected[0]), None)
        if action is None:
            return
        # Parse the actual planned argv so every option matches the CLI defaults.
        if action.argv:
            from .cli import parser_for_cli
            command = action.argv[0]
            values = vars(parser_for_cli().parse_args(list(map(str, action.argv))))
            values.pop("command", None)
        else:
            key = action.key
            command = "features" if key.endswith("-features") else key
            inputs, run = self.inputs, self.run
            models = [run, *reversed(run.checkpoints)]
            generator = next((m.generator for m in models if m.generator), None)
            critic = next((m.critic for m in models if m.critic), None)
            common = dict(real=inputs.real, heldout=inputs.real, clean_dir=inputs.real, generated=inputs.generated,
                          fake=inputs.generated, train=inputs.train, seed=inputs.seed, count=inputs.count,
                          model_path=generator, generator=generator, critic=critic, model=critic,
                          field_output=inputs.field_output, definitions=inputs.definitions,
                          reducer=inputs.reducer or run.metadata.get("score_reduction", "mean"))
            if command == "features":
                common["images"] = {"real-features": inputs.real, "fake-features": inputs.generated,
                                   "train-features": inputs.train}.get(key)
            if command == "timeline":
                common["critic"] = [(c.path.name, str(c.critic)) for c in run.checkpoints if c.critic]
            if command == "compare":
                common.pop("critic")
                roots = {c.path.parent for c in run.checkpoints if c.generator}
                if len(roots) == 1:
                    common["exports"] = roots.pop()
            values = common
        from .gui import workflow_parsers
        parser, _ = workflow_parsers()[command]
        names = {option.dest for option in parser._actions}
        values = {name: value for name, value in values.items() if name in names and value is not None}
        # User edits in manual tools get their own destination, outside managed receipts.
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        manual = self.run.path / "manual" / f"{action.key}-{stamp}"
        for name, suffix in (("output_dir", ""), ("out", ".json"), ("cache", ".npz")):
            if name in names:
                values[name] = manual.with_suffix(suffix)
        self.on_manual(command, values)

    def _load_input_fields(self):
        for key, var in self.input_vars.items():
            value = getattr(self.inputs, key)
            if key == "reducer" and value is None:
                value = RUN_REDUCER
            var.set(value if value is not None else "")
        images = [str(a.path) for a in self.catalog.assets if a.kind == "images"]
        for key in ("real", "train", "generated"):
            self.combos[key].configure(values=images)

    def _input_pick(self, key):
        current = Path(self.input_vars[key].get() or self.workspace)
        initial = current if current.is_dir() else current.parent
        if not initial.is_dir():
            initial = self.workspace
        if key == "definitions":
            path = filedialog.askopenfilename(parent=self.frame, initialdir=initial, filetypes=(("Python files", "*.py"),))
        else:
            path = filedialog.askdirectory(parent=self.frame, initialdir=initial, mustexist=True)
        if path:
            self.input_vars[key].set(path)

    def apply_inputs(self):
        if not self.run:
            return
        data = {}
        try:
            for key, variable in self.input_vars.items():
                value = variable.get()
                if key == "spatial":
                    value = bool(value)
                elif key == "reducer":
                    value = None if value == RUN_REDUCER else value
                elif key in {"count", "seed"}:
                    value = int(value)
                    if value < (1 if key == "count" else 0):
                        raise ValueError("Sample count must be positive and seed nonnegative.")
                else:
                    value = value.strip()
                    if key in {"real", "train", "generated", "definitions"} and value:
                        value = str((self.workspace / Path(value).expanduser()).resolve())
                        if key == "definitions" and not Path(value).is_file():
                            raise ValueError("Select an existing Python file for custom layers.")
                        if key != "definitions" and not Path(value).is_dir():
                            raise ValueError(f"Choose an existing {key} image folder.")
                    elif not value:
                        value = None
                inferred = getattr(self.inferred, key)
                if isinstance(inferred, Path):
                    inferred = str(inferred)
                if value != inferred:
                    data[key] = value
            self.save_options(self.workspace, self.run.path, data)
            self.overrides = data
            self.inputs = apply_overrides(self.inferred, data)
            self._plan()
            self.tabs.select(self.analysis_tab)
        except (ValueError, OSError) as exc:
            messagebox.showerror("Run inputs", str(exc), parent=self.frame)

    def reset_inputs(self):
        if self.run:
            self.save_options(self.workspace, self.run.path, {})
            self.overrides = {}
            self.inputs = self.inferred
            self._load_input_fields()
            self._plan()
            self.tabs.select(self.analysis_tab)

    def set_busy(self, busy):
        self.busy = busy
        self._update_buttons()

    def close(self):
        self.closed = True
        self.cancel_scan.set()
        self.frame.after_cancel(self.poll_id)
