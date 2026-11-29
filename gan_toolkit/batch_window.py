"""Run the selected analysis steps off the Tk event loop."""

from collections import Counter
import queue
import threading
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from .workspace_jobs import run_jobs


class BatchWindow:
    def __init__(self, parent, workspace, run, tasks, selected, on_finish):
        self.finished = False
        self.on_finish = on_finish
        self.events = queue.Queue(maxsize=256)
        self.cancel = threading.Event()
        self.window = tk.Toplevel(parent)
        self.window.title("Analysis queue")
        self.window.geometry("760x500")
        self.window.minsize(440, 300)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        body = ttk.Frame(self.window, padding=14)
        body.pack(fill="both", expand=True)
        self.title = ttk.Label(body, text=f"Running analyses for {run.path.name}", style="Heading.TLabel")
        self.title.pack(anchor="w", pady=(0, 8))
        self.log = ScrolledText(body, wrap="word", state="disabled", font="TkFixedFont")
        self.log.pack(fill="both", expand=True)
        footer = ttk.Frame(body)
        footer.pack(fill="x", pady=(8, 0))
        self.status = tk.StringVar(value="Starting queue...")
        ttk.Label(footer, textvariable=self.status).pack(side="left")
        self.button = ttk.Button(footer, text="Cancel queue", command=self.stop)
        self.button.pack(side="right")

        def work():
            try:
                statuses = run_jobs(workspace, tasks, selected, cancel=self.cancel, on_event=self.events.put)
                counts = Counter(statuses.values())
                summary = ", ".join(f"{n} {s}" for s, n in counts.items()) or "No tasks selected"
            except Exception as exc:
                summary = f"Queue failed: {exc}"
            self.events.put(summary)

        threading.Thread(target=work, daemon=True).start()
        self.window.after(60, self.poll)

    def poll(self):
        lines = []
        summary = None
        for _ in range(100):
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if isinstance(event, str):
                summary = event
                break
            if event.kind == "status":
                self.status.set(f"{event.key}  ·  {event.text}")
            lines.append(f"[{event.key}] {event.text.rstrip()}\n")
        if lines or summary:
            self.log.configure(state="normal")
            self.log.insert("end", "".join(lines))
            if summary:
                self.log.insert("end", summary + "\n")
            if int(self.log.index("end-1c").split(".")[0]) > 2500:
                self.log.delete("1.0", "501.0")
            self.log.see("end")
            self.log.configure(state="disabled")
        if summary is not None:
            self.finished = True
            self.status.set(summary)
            self.title.configure(text="Analysis queue finished")
            self.button.configure(text="Close", state="normal", command=self.window.destroy)
            hidden = self.window.state() == "withdrawn"
            if hidden:
                self.window.destroy()
            self.on_finish()
        else:
            self.window.after(60, self.poll)

    def stop(self):
        self.cancel.set()
        self.status.set("Cancelling...")
        self.button.configure(state="disabled")

    def close(self):
        if self.finished:
            self.window.destroy()
        else:
            self.window.withdraw()
