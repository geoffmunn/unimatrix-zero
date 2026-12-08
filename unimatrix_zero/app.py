"""Tkinter user interface of Unimatrix Zero."""

from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Callable, Optional

from . import __version__
from .cover import (
    DEFAULT_NAME,
    Cover,
    CoverError,
    TestResult,
    format_count,
    format_percent,
    parse_ticket_text,
)
from .engine import MAX_HITS, MAX_MATCH, MAX_PICK, MAX_POOL, MIN_HITS, MIN_MATCH, MIN_PICK
from .generator import (
    METHOD_TIMED_RANDOM,
    STOP_AT_MAX_TICKETS,
    STOP_AT_REQUIRED_COVER,
    GenerateOptions,
    METHOD_NAMES,
    generate,
    measure_cover,
    optimize_wheel,
)

FILE_TYPES = [
    ("Standard Text File", "*.txt"),
    ("CoverMaster Format", "*.cov"),
    ("All Files", "*.*"),
]
POLL_MS = 40
LOCK_COLOUR = "#c00000"


class BackgroundTask:
    """Runs work(emit, cancelled) on a thread and relays its events to Tk."""

    def __init__(
        self,
        widget: tk.Misc,
        work: Callable[[Callable[..., None], Callable[[], bool]], None],
        on_event: Callable[..., None],
        on_done: Callable[[Optional[Exception]], None],
    ):
        self._widget = widget
        self._work = work
        self._on_event = on_event
        self._on_done = on_done
        self._events: queue.Queue = queue.Queue()
        self._cancel = threading.Event()
        self._finished = False
        threading.Thread(target=self._run, daemon=True).start()
        self._widget.after(POLL_MS, self._poll)

    def cancel(self) -> None:
        self._cancel.set()

    def _run(self) -> None:
        error: Optional[Exception] = None
        try:
            self._work(lambda *event: self._events.put(event), self._cancel.is_set)
        except Exception as caught:  # reported to the user by on_done
            error = caught
        self._events.put(("__done__", error))

    def _poll(self) -> None:
        latest_progress = None
        try:
            while True:
                event = self._events.get_nowait()
                if event[0] == "__done__":
                    self._finished = True
                    self._on_done(event[1])
                    return
                if event[0] == "progress":
                    latest_progress = event
                else:
                    self._on_event(*event)
        except queue.Empty:
            pass
        if latest_progress:
            self._on_event(*latest_progress)
        if not self._finished:
            self._widget.after(POLL_MS, self._poll)


def _readonly_entry(parent: tk.Misc, variable: tk.StringVar, width: int) -> ttk.Entry:
    return ttk.Entry(parent, textvariable=variable, width=width, state="readonly", justify="center")


class MainWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.cover = Cover()
        self.task: Optional[BackgroundTask] = None
        self._build_menu()
        self._build_widgets()
        self.root.protocol("WM_DELETE_WINDOW", self.exit)
        self.refresh_all()

    # ----------------------------------------------------------------- build

    def _build_menu(self) -> None:
        menu = tk.Menu(self.root)

        file_menu = tk.Menu(menu, tearoff=False)
        file_menu.add_command(label="New", command=self.new_cover)
        file_menu.add_separator()
        file_menu.add_command(label="Open...", accelerator="Ctrl+O", command=self.open_file)
        file_menu.add_command(label="Merge...", command=self.merge_file)
        file_menu.add_separator()
        file_menu.add_command(label="Save", accelerator="Ctrl+S", command=self.save)
        file_menu.add_command(label="Save As...", command=self.save_as)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", accelerator="Alt+X", command=self.exit)
        menu.add_cascade(label="File", menu=file_menu)

        edit_menu = tk.Menu(menu, tearoff=False)
        edit_menu.add_command(label="Add Line...", accelerator="Ins", command=self.add_ticket)
        edit_menu.add_command(label="Edit Line...", accelerator="Enter", command=self.edit_ticket)
        edit_menu.add_separator()
        edit_menu.add_command(label="Cut", accelerator="Ctrl+X", command=self.cut)
        edit_menu.add_command(label="Copy", accelerator="Ctrl+C", command=self.copy)
        paste_menu = tk.Menu(edit_menu, tearoff=False)
        paste_menu.add_command(label="As New Wheel...", command=lambda: self.paste(merge=False))
        paste_menu.add_command(
            label="Into Existing Wheel...", accelerator="Ctrl+V",
            command=lambda: self.paste(merge=True),
        )
        edit_menu.add_cascade(label="Paste", menu=paste_menu)
        edit_menu.add_command(label="Delete", accelerator="Ctrl+Del", command=self.delete)
        edit_menu.add_command(label="Select All", command=self.select_all)
        edit_menu.add_command(label="Invert Select", accelerator="Ctrl+I", command=self.invert_select)
        lock_menu = tk.Menu(edit_menu, tearoff=False)
        lock_menu.add_command(
            label="Selected", accelerator="Ctrl+L", command=lambda: self.lock(self.selection(), True)
        )
        lock_menu.add_command(
            label="All", accelerator="Ctrl+A", command=lambda: self.lock(self.all_rows(), True)
        )
        lock_menu.add_command(
            label="Unlock All", accelerator="Ctrl+U", command=lambda: self.lock(self.all_rows(), False)
        )
        edit_menu.add_cascade(label="Lock", menu=lock_menu)
        menu.add_cascade(label="Edit", menu=edit_menu)

        tools_menu = tk.Menu(menu, tearoff=False)
        sort_menu = tk.Menu(tools_menu, tearoff=False)
        sort_menu.add_command(label="Numerical...", command=lambda: self.sort(False))
        sort_menu.add_command(label="On Last Number...", command=lambda: self.sort(True))
        tools_menu.add_cascade(label="Sort...", menu=sort_menu)
        tools_menu.add_command(label="Generate Wheel...", command=self.open_generate)
        tools_menu.add_command(label="Optimizer...", command=self.open_optimizer)
        menu.add_cascade(label="Tools", menu=tools_menu)

        help_menu = tk.Menu(menu, tearoff=False)
        help_menu.add_command(label="About...", command=self.about)
        menu.add_cascade(label="Help", menu=help_menu)

        self.root.config(menu=menu)
        bindings = {
            "<Control-o>": self.open_file,
            "<Control-s>": self.save,
            "<Alt-x>": self.exit,
            "<Control-x>": self.cut,
            "<Control-c>": self.copy,
            "<Control-v>": lambda: self.paste(merge=True),
            "<Control-Delete>": self.delete,
            "<Control-i>": self.invert_select,
            "<Control-l>": lambda: self.lock(self.selection(), True),
            "<Control-a>": lambda: self.lock(self.all_rows(), True),
            "<Control-u>": lambda: self.lock(self.all_rows(), False),
            "<Insert>": self.add_ticket,
        }
        for sequence, action in bindings.items():
            self.root.bind(sequence, lambda _event, run=action: run())

    def _build_widgets(self) -> None:
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        left = ttk.Frame(self.root, padding=(6, 4))
        left.grid(row=0, column=0, sticky="ns")
        parameters = ttk.LabelFrame(left, text=" Wheel Parameters : ", padding=6)
        parameters.pack(anchor="n")
        self.parameter_vars: dict[str, tk.StringVar] = {}
        # Shown as range / line length / guarantee / picked: the numbers the
        # wheel uses, how many are on a line, how many of the drawn numbers
        # at least one line is sure to have, and how many are drawn.
        limits = {
            "Range": (MIN_PICK + 1, MAX_POOL),
            "Line length": (MIN_PICK, MAX_PICK),
            "Guarantee": (MIN_MATCH, MAX_MATCH),
            "Picked": (MIN_HITS, MAX_HITS),
        }
        self.parameter_spins: list[ttk.Spinbox] = []
        for row, (name, (low, high)) in enumerate(limits.items()):
            ttk.Label(parameters, text=f"{name} :").grid(row=row, column=0, sticky="e", pady=2)
            variable = tk.StringVar()
            spin = ttk.Spinbox(
                parameters, from_=low, to=high, width=6, textvariable=variable, state="readonly",
                command=lambda changed=name: self.parameter_changed(changed),
            )
            spin.grid(row=row, column=1, padx=4, pady=2)
            self.parameter_vars[name] = variable
            self.parameter_spins.append(spin)
        ttk.Label(parameters, text="Lines :").grid(row=4, column=0, sticky="e", pady=2)
        self.ticket_count_var = tk.StringVar()
        _readonly_entry(parameters, self.ticket_count_var, 7).grid(row=4, column=1, padx=4, pady=2)
        self.progress = ttk.Progressbar(left, maximum=100, length=130)
        self.info_var = tk.StringVar()
        self.info = ttk.Label(left, textvariable=self.info_var, anchor="center")

        middle = ttk.Frame(self.root, padding=(0, 6))
        middle.grid(row=0, column=1, sticky="nsew")
        middle.rowconfigure(0, weight=1)
        middle.columnconfigure(0, weight=1)
        columns = ["row"] + [f"n{i}" for i in range(MAX_PICK)]
        self.grid = ttk.Treeview(middle, columns=columns, show="headings", selectmode="extended")
        self.grid.heading("row", text="")
        self.grid.column("row", width=44, anchor="center", stretch=False)
        for column in columns[1:]:
            self.grid.heading(column, text="")
            self.grid.column(column, width=34, anchor="center", stretch=False)
        self.grid.tag_configure("locked", foreground=LOCK_COLOUR)
        scroll = ttk.Scrollbar(middle, orient="vertical", command=self.grid.yview)
        self.grid.configure(yscrollcommand=scroll.set)
        self.grid.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.grid.bind("<Double-1>", lambda _event: self.edit_ticket())
        self.grid.bind("<Return>", lambda _event: self.edit_ticket())

        right = ttk.Frame(self.root, padding=(6, 4))
        right.grid(row=0, column=2, sticky="ns")
        results = ttk.LabelFrame(right, text=" Test Results : ", padding=6)
        results.pack(fill="x")
        self.test_label_var = tk.StringVar(value="To Test :")
        self.total_var = tk.StringVar()
        self.covered_var = tk.StringVar()
        self.uncovered_var = tk.StringVar()
        self.covered_percent_var = tk.StringVar()
        self.uncovered_percent_var = tk.StringVar()
        ttk.Label(results, textvariable=self.test_label_var).grid(row=0, column=0, sticky="e")
        _readonly_entry(results, self.total_var, 14).grid(row=0, column=1, padx=3, pady=2)
        for row, (label, count_var, percent_var) in enumerate(
            [
                ("Covered :", self.covered_var, self.covered_percent_var),
                ("Uncovered :", self.uncovered_var, self.uncovered_percent_var),
            ],
            start=1,
        ):
            ttk.Label(results, text=label).grid(row=row, column=0, sticky="e")
            _readonly_entry(results, count_var, 14).grid(row=row, column=1, padx=3, pady=2)
            ttk.Label(results, text="=").grid(row=row, column=2)
            _readonly_entry(results, percent_var, 10).grid(row=row, column=3, padx=3)
            ttk.Label(results, text="%").grid(row=row, column=4)

        panel = ttk.Frame(right, padding=6, relief="groove")
        panel.pack(fill="both", expand=True, pady=(6, 0))
        self.action_buttons = [
            ttk.Button(panel, text="Test", command=lambda: self.run_test(False)),
            ttk.Button(panel, text="Generate", command=self.open_generate),
            ttk.Button(panel, text="Test Selected", command=lambda: self.run_test(True)),
            ttk.Button(panel, text="Copy All to Clipboard...", command=self.copy_all),
            ttk.Button(panel, text="Randomize", command=self.randomize),
        ]
        for column, button in enumerate(self.action_buttons[:3]):
            button.grid(row=0, column=column, padx=2, pady=3, sticky="ew")
        self.action_buttons[3].grid(row=1, column=0, columnspan=2, padx=2, pady=3, sticky="ew")
        self.action_buttons[4].grid(row=1, column=2, padx=2, pady=3, sticky="ew")
        panel.rowconfigure(2, weight=1)
        ttk.Label(panel, text=f"Version {__version__}", font=("TkDefaultFont", 9, "bold")).grid(
            row=3, column=0, columnspan=3, sticky="e"
        )

    # --------------------------------------------------------------- refresh

    def refresh_all(self) -> None:
        self.refresh_title()
        self.refresh_parameters()
        self.refresh_grid()
        self.reset_results()

    def refresh_title(self) -> None:
        self.root.title(f"Unimatrix Zero [ {os.path.basename(self.cover.file_name)} ]")

    def refresh_parameters(self) -> None:
        values = dict(zip(("Range", "Line length", "Guarantee", "Picked"), self.cover.parameters))
        for name, value in values.items():
            self.parameter_vars[name].set(str(value))
        self.ticket_count_var.set(str(len(self.cover.tickets)))

    def refresh_grid(self) -> None:
        self.grid.delete(*self.grid.get_children())
        self.grid.configure(displaycolumns=["row"] + [f"n{i}" for i in range(self.cover.pick)])
        for index in range(len(self.cover.tickets)):
            self.append_row(index)
        self.ticket_count_var.set(str(len(self.cover.tickets)))

    def _row_values(self, index: int) -> list[str]:
        return [str(index + 1)] + [str(number + 1) for number in self.cover.tickets[index]]

    def _row_tags(self, index: int) -> tuple[str, ...]:
        return ("locked",) if self.cover.locked[index] else ()

    def append_row(self, index: int) -> None:
        self.grid.insert(
            "", "end", iid=str(index), values=self._row_values(index), tags=self._row_tags(index)
        )

    def update_row(self, index: int) -> None:
        self.grid.item(str(index), values=self._row_values(index), tags=self._row_tags(index))

    def reset_results(self) -> None:
        """Show how many hit combinations a test would examine."""
        self.test_label_var.set("To Test :")
        self.total_var.set(format_count(self.cover.to_test))
        for variable in (
            self.covered_var, self.uncovered_var,
            self.covered_percent_var, self.uncovered_percent_var,
        ):
            variable.set("")

    def show_result(self, result: TestResult) -> None:
        self.test_label_var.set("Tested :")
        self.total_var.set(format_count(result.total))
        self.covered_var.set(format_count(result.covered))
        self.uncovered_var.set(format_count(result.uncovered))
        self.covered_percent_var.set(format_percent(result.covered_percent))
        self.uncovered_percent_var.set(format_percent(result.uncovered_percent))

    def cover_changed(self) -> None:
        """Call after tickets were added, removed or reordered."""
        self.refresh_parameters()
        self.refresh_grid()
        self.reset_results()

    def set_busy(self, busy: bool, text: str = "") -> None:
        state = "disabled" if busy else "normal"
        for button in self.action_buttons:
            button.configure(state=state)
        for spin in self.parameter_spins:
            spin.configure(state="disabled" if busy else "readonly")
        if busy:
            self.progress.configure(value=0)
            self.progress.pack(pady=(8, 2))
            self.info.pack(fill="x")
            self.info_var.set(text)
        else:
            self.progress.pack_forget()
            self.info.pack_forget()

    def is_busy(self) -> bool:
        if self.task is None:
            return False
        self.root.bell()
        return True

    # ------------------------------------------------------------ parameters

    def parameter_changed(self, name: str) -> None:
        value = int(self.parameter_vars[name].get())
        setter = {
            "Range": self.cover.set_pool,
            "Line length": self.cover.set_pick,
            "Picked": self.cover.set_hits,
            "Guarantee": self.cover.set_match,
        }[name]
        accepted = setter(value)
        self.refresh_parameters()
        if not accepted:
            self.root.bell()
            return
        if name == "Line length":
            self.refresh_grid()
        self.reset_results()

    # ------------------------------------------------------------ selection

    def selection(self) -> list[int]:
        return sorted(int(iid) for iid in self.grid.selection())

    def all_rows(self) -> list[int]:
        return list(range(len(self.cover.tickets)))

    def select_all(self) -> None:
        self.grid.selection_set(self.grid.get_children())

    def invert_select(self) -> None:
        self.grid.selection_toggle(self.grid.get_children())

    def lock(self, indices: list[int], value: bool) -> None:
        if self.is_busy():
            return
        self.cover.set_locked(indices, value)
        for index in indices:
            self.update_row(index)

    # ------------------------------------------------------------- editing

    def _ask_ticket(self, title: str, initial: str = "") -> Optional[tuple[int, ...]]:
        """Prompt for a line of numbers until it is valid or the user cancels."""
        pick = self.cover.pick if self.cover.tickets else None
        while True:
            text = simpledialog.askstring(
                title, "Numbers, separated by spaces :", initialvalue=initial, parent=self.root
            )
            if text is None:
                return None
            try:
                return parse_ticket_text(text, pick)
            except CoverError as error:
                messagebox.showerror("Data Entry Error", str(error), parent=self.root)
                initial = text

    def add_ticket(self) -> None:
        if self.is_busy():
            return
        ticket = self._ask_ticket("Add Line")
        if ticket is None:
            return
        if not self.cover.tickets and len(ticket) != self.cover.pick:
            self.cover.set_pick(len(ticket))
        self.cover.add_ticket(ticket)
        self.cover_changed()
        self.grid.see(str(len(self.cover.tickets) - 1))

    def edit_ticket(self) -> None:
        rows = self.selection()
        if self.is_busy() or len(rows) != 1:
            return
        index = rows[0]
        if self.cover.locked[index]:
            messagebox.showerror(
                "Error...", "This line is locked and cannot be changed.", parent=self.root
            )
            return
        current = " ".join(str(number + 1) for number in self.cover.tickets[index])
        ticket = self._ask_ticket(f"Edit Line {index + 1}", current)
        if ticket is None:
            return
        self.cover.replace_ticket(index, ticket)
        self.refresh_parameters()
        self.update_row(index)
        self.reset_results()

    def delete(self) -> None:
        if self.is_busy():
            return
        rows = [index for index in self.selection() if not self.cover.locked[index]]
        if rows:
            self.cover.delete_tickets(rows)
            self.cover_changed()

    def copy(self) -> None:
        rows = self.selection()
        if rows:
            self._to_clipboard(self.cover.to_text(rows))

    def cut(self) -> None:
        self.copy()
        self.delete()

    def copy_all(self) -> None:
        self._to_clipboard(self.cover.to_text())

    def _to_clipboard(self, text: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)

    def paste(self, merge: bool) -> None:
        if self.is_busy():
            return
        try:
            text = self.root.clipboard_get()
        except tk.TclError:
            messagebox.showerror(
                "Import Data Error", "Can only paste text from clipboard.", parent=self.root
            )
            return
        if not merge and not self.confirm_discard():
            return
        self._load_text(text, merge, bar_is_comment=False, title="Import Data Error")

    def randomize(self) -> None:
        if self.is_busy():
            return
        self.cover.randomize()
        self.cover_changed()

    def sort(self, on_last_number: bool) -> None:
        if self.is_busy():
            return
        self.cover.sort(on_last_number)
        self.cover_changed()

    # ---------------------------------------------------------------- files

    def confirm_discard(self) -> bool:
        """Offer to save a modified cover; False means the action is cancelled."""
        if not (self.cover.modified and self.cover.tickets):
            return True
        answer = messagebox.askyesnocancel(
            "Wheel Not Saved", "Do you want to save this wheel ?", parent=self.root
        )
        if answer is None:
            return False
        return self.save() if answer else True

    def _load_text(self, text: str, merge: bool, bar_is_comment: bool, title: str) -> bool:
        backup = self.cover.snapshot()
        try:
            self.cover.load_text(text, merge=merge, bar_is_comment=bar_is_comment)
        except CoverError as error:
            self.cover.copy_from(backup)
            messagebox.showerror(title, str(error), parent=self.root)
            return False
        self.cover_changed()
        return True

    def _read_file(self, merge: bool) -> None:
        if self.is_busy() or (not merge and not self.confirm_discard()):
            return
        path = filedialog.askopenfilename(parent=self.root, filetypes=FILE_TYPES)
        if not path:
            return
        try:
            with open(path, "r", encoding="latin-1") as handle:
                text = handle.read()
        except OSError as error:
            messagebox.showerror(
                "Error...", f"Could not open the requested file.\n{error}", parent=self.root
            )
            return
        is_cov = path.lower().endswith(".cov")
        if self._load_text(text, merge, bar_is_comment=is_cov, title="File loading Aborted"):
            if not merge:
                self.cover.file_name = path
                self.refresh_title()

    def new_cover(self) -> None:
        if self.is_busy() or not self.confirm_discard():
            return
        self.cover.clear()
        self.cover.file_name = DEFAULT_NAME
        self.refresh_all()

    def open_file(self) -> None:
        self._read_file(merge=False)

    def merge_file(self) -> None:
        self._read_file(merge=True)

    def save(self) -> bool:
        if self.cover.file_name == DEFAULT_NAME:
            return self.save_as()
        return self._write_file(self.cover.file_name)

    def save_as(self) -> bool:
        path = filedialog.asksaveasfilename(
            parent=self.root, filetypes=FILE_TYPES[:2], defaultextension=".txt",
            initialfile=os.path.basename(self.cover.file_name),
        )
        return self._write_file(path) if path else False

    def _write_file(self, path: str) -> bool:
        try:
            with open(path, "w", encoding="latin-1", newline="") as handle:
                handle.write(self.cover.to_text())
        except OSError as error:
            messagebox.showerror("Error...", f"Could not save the file.\n{error}", parent=self.root)
            return False
        self.cover.file_name = path
        self.cover.modified = False
        self.refresh_title()
        return True

    def exit(self) -> None:
        if self.task is not None:
            self.task.cancel()
        if self.confirm_discard():
            self.root.destroy()

    def about(self) -> None:
        messagebox.showinfo(
            "Unimatrix Zero",
            f"Unimatrix Zero\nVersion {__version__}\n\n"
            "Builds and tests lottery wheels (covering designs).\n"
            "It began as a Python port of CoverMaster.",
            parent=self.root,
        )

    # ----------------------------------------------------------------- test

    def run_test(self, selected_only: bool) -> None:
        if self.is_busy():
            return
        cover = self.cover.snapshot()
        indices = self.selection() if selected_only else None
        self.test_label_var.set("Testing :")
        self.set_busy(True, "Testing...")
        result: list[Optional[TestResult]] = [None]

        def work(emit: Callable[..., None], cancelled: Callable[[], bool]) -> None:
            result[0] = measure_cover(
                cover, indices, cancelled, lambda fraction: emit("progress", fraction)
            )

        def on_event(_kind: str, fraction: float) -> None:
            self.progress.configure(value=fraction * 100)

        def on_done(error: Optional[Exception]) -> None:
            self.task = None
            self.set_busy(False)
            if error is not None:
                self.reset_results()
                messagebox.showerror("Cannot Continue...", str(error), parent=self.root)
            elif result[0] is not None:
                self.show_result(result[0])

        self.task = BackgroundTask(self.root, work, on_event, on_done)

    # ------------------------------------------------------------- dialogs

    def open_generate(self) -> None:
        if not self.is_busy():
            GenerateDialog(self)

    def open_optimizer(self) -> None:
        if self.is_busy() or not self.cover.tickets:
            return
        if all(self.cover.locked):
            messagebox.showerror("Error...", "All lines are locked", parent=self.root)
            return
        OptimizerDialog(self)


class WorkerDialog:
    """Shared behaviour of the dialogs that change the cover on a worker thread.

    The cover is backed up when the dialog opens; "Finished" keeps the
    changes, while "Cancel" and "Reset" put the backup back.
    """

    title = ""
    error_title = ""

    def __init__(self, main: MainWindow):
        self.main = main
        self.cover = main.cover
        self.backup = self.cover.snapshot()
        self.task: Optional[BackgroundTask] = None
        self.window = tk.Toplevel(main.root)
        self.window.title(self.title)
        self.window.transient(main.root)
        self.window.resizable(False, False)
        self.window.protocol("WM_DELETE_WINDOW", self.cancel)
        self.status_var = tk.StringVar()
        self.start_button: ttk.Button
        self.idle_buttons: list[ttk.Button] = []

    def show(self) -> None:
        ttk.Label(self.window, textvariable=self.status_var, relief="sunken", anchor="w").pack(
            fill="x", side="bottom"
        )
        self.window.grab_set()
        self.window.focus_set()

    def start_or_stop(self) -> None:
        if self.task is not None:
            self.task.cancel()
            return
        self.start()

    def start(self) -> None:
        raise NotImplementedError

    def run(self, work: Callable[[Callable[..., None], Callable[[], bool]], None]) -> None:
        self.start_button.configure(text="STOP")
        for button in self.idle_buttons:
            button.configure(state="disabled")
        self.task = BackgroundTask(self.window, work, self.on_event, self.on_done)

    def on_event(self, kind: str, *payload) -> None:
        if kind == "ticket":
            self.cover.add_ticket(payload[0])
            index = len(self.cover.tickets) - 1
            self.main.append_row(index)
            self.main.grid.see(str(index))
            self.main.ticket_count_var.set(str(index + 1))
            self.ticket_added(payload[0])
        elif kind == "replace":
            index, ticket = payload
            self.cover.tickets[index] = ticket
            self.cover.modified = True
            self.main.update_row(index)
        elif kind == "status":
            result = TestResult(total=self.cover.to_test, uncovered=payload[0])
            self.main.show_result(result)
            self.coverage_changed(result)
        elif kind == "note":
            self.status_var.set(payload[0])
        else:
            self.other_event(kind, *payload)

    def ticket_added(self, ticket: tuple[int, ...]) -> None:
        """Hook: a ticket was appended to the cover."""

    def coverage_changed(self, result: TestResult) -> None:
        """Hook: the coverage figures changed."""

    def other_event(self, kind: str, *payload) -> None:
        """Hook: an event specific to one dialog."""

    def on_done(self, error: Optional[Exception]) -> None:
        self.task = None
        self.start_button.configure(text="Start...")
        for button in self.idle_buttons:
            button.configure(state="normal")
        if error is not None:
            messagebox.showerror(self.error_title, str(error), parent=self.window)
        self.finished_run()

    def finished_run(self) -> None:
        """Hook: the worker stopped (completed, halted or failed)."""

    def restore_backup(self) -> None:
        self.cover.copy_from(self.backup)
        self.main.cover_changed()

    def finish(self) -> None:
        if self.task is None:
            self.window.destroy()

    def cancel(self) -> None:
        if self.task is not None:
            self.window.bell()
            return
        self.restore_backup()
        self.window.destroy()


class GenerateDialog(WorkerDialog):
    title = "Generate Wheel..."
    error_title = "Cannot Generate Wheel"
    # Choices are remembered between openings, as in the original.
    remembered = {"method": 0, "stop_mode": 0, "required": "100.0", "seconds": "3"}

    def __init__(self, main: MainWindow):
        super().__init__(main)
        pick = self.cover.pick
        body = ttk.Frame(self.window, padding=10)
        body.pack()

        ttk.Label(body, text="Selection Method :").grid(row=0, column=0, sticky="e", pady=3)
        self.method = ttk.Combobox(
            body, state="readonly", width=22,
            values=list(METHOD_NAMES),
        )
        self.method.current(self.remembered["method"])
        self.method.grid(row=0, column=1, columnspan=2, sticky="w", padx=4)
        self.seconds_var = tk.StringVar(value=self.remembered["seconds"])
        self.seconds = ttk.Spinbox(body, from_=1, to=99999, width=6, textvariable=self.seconds_var)
        self.seconds.grid(row=0, column=3, sticky="w")
        self.seconds_label = ttk.Label(body, text="Seconds")
        self.seconds_label.grid(row=0, column=4, sticky="w", padx=4)

        ttk.Label(body, text="Stop :").grid(row=1, column=0, sticky="e", pady=3)
        self.stop_mode = ttk.Combobox(
            body, state="readonly", width=22,
            values=["At required cover", "At maximum lines", "Whichever comes first"],
        )
        self.stop_mode.current(self.remembered["stop_mode"])
        self.stop_mode.grid(row=1, column=1, columnspan=2, sticky="w", padx=4)
        self.max_tickets_var = tk.StringVar()
        self.max_tickets = ttk.Spinbox(
            body, from_=1, to=99999, width=6, textvariable=self.max_tickets_var
        )
        self.max_tickets.grid(row=1, column=3, sticky="w")
        self.max_tickets_label = ttk.Label(body, text="Lines")
        self.max_tickets_label.grid(row=1, column=4, sticky="w", padx=4)

        self.required_label = ttk.Label(body, text="Required Cover :")
        self.required_label.grid(row=2, column=0, sticky="e", pady=3)
        required_frame = ttk.Frame(body)
        required_frame.grid(row=2, column=1, sticky="w", padx=4)
        self.required_var = tk.StringVar(value=self.remembered["required"])
        self.required = ttk.Spinbox(
            required_frame, from_=1.0, to=100.0, increment=0.1, format="%.1f", width=7,
            textvariable=self.required_var,
        )
        self.required.pack(side="left")
        ttk.Label(required_frame, text="%").pack(side="left", padx=3)
        ttk.Label(body, text="Currently :").grid(row=2, column=2, sticky="e")
        self.currently_var = tk.StringVar(value=format_percent(0.0))
        _readonly_entry(body, self.currently_var, 10).grid(row=2, column=3, sticky="w")
        ttk.Label(body, text="%").grid(row=2, column=4, sticky="w", padx=4)

        ttk.Label(body, text="Passes :", state="disabled").grid(row=3, column=0, sticky="e", pady=3)
        passes = ttk.Spinbox(body, from_=1, to=100000, width=8)
        passes.set(1)
        passes.configure(state="disabled")
        passes.grid(row=3, column=1, sticky="w", padx=4)
        self.auto_optimize_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(body, text="Auto Optimize", variable=self.auto_optimize_var).grid(
            row=3, column=2, columnspan=2, sticky="w"
        )

        ttk.Label(body, text="Lines examined :").grid(row=4, column=0, sticky="e", pady=3)
        self.sampled_var = tk.StringVar(value="0")
        _readonly_entry(body, self.sampled_var, 12).grid(row=4, column=1, sticky="w", padx=4)

        ttk.Label(body, text="Line added :").grid(row=5, column=0, sticky="e", pady=3)
        selected_frame = ttk.Frame(body)
        selected_frame.grid(row=5, column=1, columnspan=4, sticky="w", padx=4)
        self.selected_vars = [tk.StringVar() for _ in range(pick + 1)]
        for variable in self.selected_vars:
            _readonly_entry(selected_frame, variable, 4).pack(side="left")

        buttons = ttk.Frame(body)
        buttons.grid(row=6, column=0, columnspan=5, pady=(10, 0))
        finished = ttk.Button(buttons, text="Finished", command=self.finish)
        self.start_button = ttk.Button(buttons, text="Start...", command=self.start_or_stop)
        reset = ttk.Button(buttons, text="Reset", command=self.reset)
        cancel = ttk.Button(buttons, text="Cancel", command=self.cancel)
        for button in (finished, self.start_button, reset, cancel):
            button.pack(side="left", padx=3)
        self.idle_buttons = [finished, reset, cancel]

        self.method.bind("<<ComboboxSelected>>", lambda _event: self.update_enabled())
        self.stop_mode.bind("<<ComboboxSelected>>", lambda _event: self.update_enabled())
        self.update_enabled()
        self.show()
        self.show_current_state()

    def update_enabled(self) -> None:
        """Enable only the inputs the chosen method and stop mode use."""
        timed = self.method.current() == METHOD_TIMED_RANDOM
        stop_mode = self.stop_mode.current()
        uses_tickets = stop_mode != STOP_AT_REQUIRED_COVER
        uses_required = stop_mode != STOP_AT_MAX_TICKETS
        for widget, enabled in (
            (self.seconds, timed), (self.seconds_label, timed),
            (self.max_tickets, uses_tickets), (self.max_tickets_label, uses_tickets),
            (self.required, uses_required), (self.required_label, uses_required),
        ):
            widget.configure(state="normal" if enabled else "disabled")

    def show_current_state(self) -> None:
        """Measure the cover as it stands and suggest one more ticket."""
        self.max_tickets_var.set(str(len(self.cover.tickets) + 1))
        self.selected_vars[0].set(str(len(self.cover.tickets)))
        for variable in self.selected_vars[1:]:
            variable.set("")
        self.currently_var.set(format_percent(0.0))
        if not self.cover.tickets:
            return
        cover = self.cover.snapshot()

        def work(emit: Callable[..., None], cancelled: Callable[[], bool]) -> None:
            result = measure_cover(cover, None, cancelled)
            if result is not None:
                emit("status", result.uncovered, result.covered_percent)

        self.status_var.set("Testing :")
        self.run(work)

    def _read_options(self) -> Optional[GenerateOptions]:
        try:
            options = GenerateOptions(
                method=self.method.current(),
                stop_mode=self.stop_mode.current(),
                required_cover=min(100.0, max(1.0, float(self.required_var.get()))),
                max_tickets=max(1, int(self.max_tickets_var.get())),
                seconds=max(1, int(self.seconds_var.get())),
                auto_optimize=self.auto_optimize_var.get(),
            )
        except ValueError:
            messagebox.showerror("Data Entry Error", "Line is not valid.", parent=self.window)
            return None
        self.remembered.update(
            method=options.method, stop_mode=options.stop_mode,
            required=f"{options.required_cover:.1f}", seconds=str(options.seconds),
        )
        return options

    def start(self) -> None:
        options = self._read_options()
        if options is None:
            return
        parameters = self.cover.parameters
        tickets = list(self.cover.tickets)
        locked = list(self.cover.locked)
        self.status_var.set("")
        self.run(lambda emit, cancelled: generate(parameters, tickets, locked, options, emit, cancelled))

    def ticket_added(self, ticket: tuple[int, ...]) -> None:
        self.selected_vars[0].set(str(len(self.cover.tickets)))
        for variable, number in zip(self.selected_vars[1:], ticket):
            variable.set(str(number + 1))

    def coverage_changed(self, result: TestResult) -> None:
        self.currently_var.set(format_percent(result.covered_percent))

    def other_event(self, kind: str, *payload) -> None:
        if kind == "sampled":
            self.sampled_var.set(str(payload[0]))
            self.status_var.set("")
        elif kind == "progress":
            self.status_var.set(f"Searching . . .  {payload[0] * 100:.0f} %")
        elif kind == "block":
            self.status_var.set(f"Optimizing line {payload[0] + 1}")

    def finished_run(self) -> None:
        self.max_tickets_var.set(str(len(self.cover.tickets) + 1))
        if self.status_var.get() == "Testing :":
            self.status_var.set("")

    def reset(self) -> None:
        self.restore_backup()
        self.sampled_var.set("0")
        self.show_current_state()


class OptimizerDialog(WorkerDialog):
    """Rearranges the numbers on the unlocked lines (see anneal.py).

    A wheel that is not complete is rearranged to cover more.  A complete
    wheel is made smaller: lines are taken out and the rest rearranged until
    everything is covered again, for as long as that succeeds.
    """

    title = "Wheel Optimizer"
    error_title = "Cannot Continue..."
    # Remembered between openings.
    remembered = {"seconds": "10"}

    def __init__(self, main: MainWindow):
        super().__init__(main)
        body = ttk.Frame(self.window, padding=10)
        body.pack()
        ttk.Label(body, text="Uncovered :").grid(row=0, column=1)
        ttk.Label(body, text="% Covered :").grid(row=0, column=2)
        self.figures: dict[str, tuple[tk.StringVar, tk.StringVar]] = {}
        for row, name in enumerate(("Current :", "Best :"), start=1):
            ttk.Label(body, text=name).grid(row=row, column=0, sticky="e", pady=2)
            pair = (tk.StringVar(), tk.StringVar())
            _readonly_entry(body, pair[0], 12).grid(row=row, column=1, padx=3)
            _readonly_entry(body, pair[1], 12).grid(row=row, column=2, padx=3)
            self.figures[name] = pair
        self.best_uncovered: Optional[int] = None
        ttk.Label(body, text="Lines :").grid(row=3, column=0, sticky="e", pady=2)
        self.lines_var = tk.StringVar(value=str(len(self.cover.tickets)))
        _readonly_entry(body, self.lines_var, 12).grid(row=3, column=1, padx=3)
        ttk.Label(body, text="Seconds per attempt :").grid(row=4, column=0, columnspan=2, sticky="e", pady=2)
        self.seconds_var = tk.StringVar(value=self.remembered["seconds"])
        self.seconds_entry = ttk.Entry(body, textvariable=self.seconds_var, width=12)
        self.seconds_entry.grid(row=4, column=2, padx=3)

        buttons = ttk.Frame(body)
        buttons.grid(row=5, column=0, columnspan=3, pady=(10, 0))
        self.start_button = ttk.Button(buttons, text="Start...", command=self.start_or_stop)
        finished = ttk.Button(buttons, text="Finished", command=self.finish)
        cancel = ttk.Button(buttons, text="Cancel", command=self.cancel)
        for button in (self.start_button, finished, cancel):
            button.pack(side="left", padx=3)
        self.idle_buttons = [finished, cancel]
        self.status_var.set("OK")
        self.show()

    def start(self) -> None:
        try:
            seconds = float(self.seconds_var.get())
        except ValueError:
            seconds = 0.0
        if not 0.0 < seconds <= 86_400.0:
            messagebox.showerror(
                self.error_title, "Seconds per attempt must be a number above 0.", parent=self.window
            )
            return
        self.remembered["seconds"] = self.seconds_var.get()
        parameters = self.cover.parameters
        tickets = list(self.cover.tickets)
        locked = list(self.cover.locked)
        self.run(lambda emit, cancelled: optimize_wheel(parameters, tickets, locked, seconds, emit, cancelled))

    def coverage_changed(self, result: TestResult) -> None:
        figures = (format_count(result.uncovered), format_percent(result.covered_percent))
        for variable, text in zip(self.figures["Current :"], figures):
            variable.set(text)
        if self.best_uncovered is None or result.uncovered < self.best_uncovered:
            self.best_uncovered = result.uncovered
            for variable, text in zip(self.figures["Best :"], figures):
                variable.set(text)

    def other_event(self, kind: str, *payload) -> None:
        if kind == "wheel":
            tickets, locked = payload
            self.cover.tickets[:] = tickets
            self.cover.locked[:] = locked
            self.cover.modified = True
            self.main.cover_changed()
            self.lines_var.set(str(len(tickets)))


def main() -> None:
    root = tk.Tk()
    root.minsize(760, 300)
    MainWindow(root)
    root.mainloop()
