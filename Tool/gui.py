"""A small desktop front end for the same settings as the CLI."""

import tkinter as tk
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
from tkinter import filedialog, messagebox, ttk

from .video_processor import Settings, run


def launch():
    root = tk.Tk()
    root.title("Football tracking")
    root.columnconfigure(0, weight=1)
    form = ttk.Frame(root, padding=24)
    form.grid(sticky="nsew")
    form.columnconfigure((0, 1, 2, 3), weight=1, uniform="fields")
    ttk.Label(form, text="Extract pitch positions", font=("TkDefaultFont", 18, "bold")).grid(
        row=0, columnspan=4, sticky="w", pady=(0, 10)
    )

    def field(name, value, row, column=0, span=2):
        var = tk.StringVar(value=value)
        ttk.Label(form, text=name).grid(
            row=row, column=column, columnspan=span, sticky="w", pady=(12, 4)
        )
        ttk.Entry(form, textvariable=var).grid(
            row=row + 1, column=column, columnspan=span, sticky="ew", padx=(0, 10), ipady=4
        )
        return var

    def browse(var, dialog):
        path = dialog(parent=root)
        if path:
            var.set(path)

    video = field("Match video", "", 1, span=3)
    output = field("Save results in", str(Settings.output.resolve()), 3, span=3)
    for row, var, dialog in [
        (2, video, filedialog.askopenfilename),
        (4, output, filedialog.askdirectory),
    ]:
        ttk.Button(form, text="Browse…", command=lambda v=var, d=dialog: browse(v, d)).grid(
            row=row, column=3, sticky="nsew"
        )
    start = field("Start (seconds)", str(Settings.start), 5)
    duration = field("Duration (blank for entire remainder)", "", 5, 2)
    confidence = field("Player and referee confidence", str(Settings.confidence), 7)
    ball = field("Ball confidence", str(Settings.ball_confidence), 7, 2)
    visualize = tk.BooleanVar(value=Settings.visualize)
    ttk.Checkbutton(form, text="Include MP4 with pitch map", variable=visualize).grid(
        row=9, columnspan=4, sticky="w", pady=(18, 12)
    )
    status = tk.StringVar(
        value="First use downloads two models (381 MB). Video stays on this computer."
    )
    ttk.Label(form, textvariable=status, wraplength=390).grid(row=10, columnspan=3, sticky="w")
    updates = SimpleQueue()
    stop = Event()

    def report(message):
        if stop.is_set():
            raise InterruptedError("Export cancelled.")
        updates.put(("progress", message))

    def export(settings):
        try:
            folder = run(settings, report)
        except InterruptedError:
            updates.put(("cancelled", "Export cancelled."))
        except Exception as exc:
            updates.put(("error", str(exc)))
        else:
            updates.put(("done", str(folder)))

    def poll():
        try:
            while True:
                kind, message = updates.get_nowait()
                if kind != "progress":
                    break
                status.set(message)
        except Empty:
            root.after(100, poll)
            return
        for widget in form.winfo_children():
            widget.state(["!disabled"])
        button.configure(text="Export", command=start_export)
        root.protocol("WM_DELETE_WINDOW", root.destroy)
        if kind == "done":
            messagebox.showinfo(
                "Export complete", f"{status.get()}\n\nSaved to {message}", parent=root
            )
        elif kind == "error":
            status.set("Export failed.")
            messagebox.showerror("Export failed", message, parent=root)
        else:
            status.set(message)

    def cancel():
        stop.set()
        status.set("Cancelling…")
        button.state(["disabled"])

    def start_export():
        try:
            if not video.get().strip() or not output.get().strip():
                raise ValueError("Choose a video and an output folder.")
            settings = Settings(
                video=Path(video.get().strip()),
                output=Path(output.get().strip()),
                visualize=visualize.get(),
                start=float(start.get()),
                duration=float(duration.get()) if duration.get().strip() else None,
                confidence=float(confidence.get()),
                ball_confidence=float(ball.get()),
            )
            settings.validate()
        except ValueError as exc:
            messagebox.showerror("Check your settings", str(exc), parent=root)
            return
        stop.clear()
        for widget in form.winfo_children():
            if isinstance(widget, (ttk.Button, ttk.Entry, ttk.Checkbutton)):
                widget.state(["disabled"])
        button.configure(text="Cancel", command=cancel)
        button.state(["!disabled"])
        root.protocol("WM_DELETE_WINDOW", cancel)
        status.set("Opening video…")
        Thread(target=export, args=(settings,), daemon=True).start()
        root.after(100, poll)

    button = ttk.Button(form, text="Export", command=start_export)
    button.grid(row=10, column=3, sticky="ew", ipady=5)
    root.update_idletasks()
    root.minsize(max(580, root.winfo_reqwidth()), root.winfo_reqheight())
    root.mainloop()
