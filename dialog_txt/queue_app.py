from __future__ import annotations

import os
import queue
import shutil
import subprocess
import threading
import tkinter as tk
from collections import Counter
from pathlib import Path
from time import monotonic
from tkinter import filedialog, font, messagebox, ttk

from tkinterdnd2 import COPY, DND_FILES, TkinterDnD

from .mode_launcher import open_mode, show_window
from .queue_engine import (
    AUDIO_EXTENSIONS, EXISTING_TXT_OPTIONS, LANGUAGES, MODELS, Job, ModelProcess, QueueState, audio_duration,
    iter_media_candidates,
)


STATE_HOME = Path(os.getenv("DIALOG_QUEUE_HOME") or Path(os.getenv("LOCALAPPDATA", Path.home())) / "DialogTxtQueue")
MODEL_IDS = {label: key for key, label in MODELS.items()}
LANGUAGE_IDS = {label: key for key, label in LANGUAGES.items()}
EXISTING_TXT_IDS = {label: key for key, label in EXISTING_TXT_OPTIONS.items()}
COLORS = {"page": "#f3f5f8", "surface": "#ffffff", "text": "#182437", "muted": "#51627a",
          "accent": "#155bd4", "border": "#d6e1f2"}
STATES = {"queued": "В очереди", "running": "Обработка", "done": "Готово",
          "failed": "Ошибка", "skipped": "Пропущено"}
STATUS_ORDER = {state: index for index, state in enumerate(("failed", "running", "queued", "done", "skipped"))}
WINDOW_TITLE = "Очередь расшифровки" + (" — тестовое окно" if os.getenv("DIALOG_QUEUE_PREVIEW") else "")


class LabeledProgress(tk.Canvas):
    def __init__(self, parent):
        self.caption_font = font.Font(family="Segoe UI", size=9)
        super().__init__(parent, width=180, height=self.caption_font.metrics("linespace") + 4,
                         bg="#e1e9f5", highlightthickness=0)
        self.fraction = 0.0
        self.caption = ""
        self.fill = self.create_rectangle(0, 0, 0, 0, fill="#96bcf4", width=0)
        self.text = self.create_text(0, 0, fill=COLORS["text"], font=self.caption_font)
        self.bind("<Configure>", self._draw)

    def set(self, fraction, caption):
        self.fraction, self.caption = fraction, caption
        self._draw()

    def _draw(self, _event=None):
        width, height = self.winfo_width(), self.winfo_height()
        self.coords(self.fill, 0, 0, round(width * self.fraction), height)
        self.coords(self.text, width / 2, height / 2)
        self.itemconfigure(self.text, text=self.caption)


class App(TkinterDnD.Tk):
    def __init__(self, state: QueueState):
        super().__init__()
        self.title(WINDOW_TITLE)
        if os.name == "nt":
            self.iconbitmap(str(Path(__file__).with_name("queue.ico")))
        self.geometry("810x340")
        self.minsize(680, 265)
        self.configure(bg=COLORS["page"])
        self.state_data = state
        self.worker = ModelProcess(state.path.parent / "logs")
        self.events = queue.SimpleQueue()
        self.probes = queue.SimpleQueue()
        self.validating = Counter()
        self.requested_durations = set()
        self.folder_hint = None
        self.hinted_row = ""
        self.hint_after = None
        self.resize_column = ""
        self.sort_column = ""
        self.sort_descending = False
        self.column_labels = {}
        self.current: Job | None = None
        self.active_model: str | None = None
        self.current_progress = 0.0
        self.started_at = 0.0
        self.phase = ""
        self.close_after_current = False
        self.model_var = tk.StringVar(value=MODELS[state.settings["model"]])
        self.language_var = tk.StringVar(value=LANGUAGES[state.settings["language"]])
        self.existing_txt_var = tk.StringVar(value=EXISTING_TXT_OPTIONS[state.settings["existing_txt"]])
        self.note = tk.StringVar()
        self.phase_text = tk.StringVar()
        self.selected_name = tk.StringVar()
        self.selected_folder = tk.StringVar()
        self._style()
        self._layout()
        self._render_queue()
        threading.Thread(target=self._probe_durations, daemon=True).start()
        self._request_durations()
        self.protocol("WM_DELETE_WINDOW", self._close_requested)
        self.poll_after = self.after(100, self._poll)

    def _style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), background=COLORS["page"], foreground=COLORS["text"])
        style.configure("TButton", padding=(6, 2))
        style.configure("TCombobox", padding=4)
        style.configure("Muted.TLabel", foreground=COLORS["muted"])
        style.configure("Treeview", rowheight=23, background=COLORS["surface"],
                        fieldbackground=COLORS["surface"], bordercolor=COLORS["border"])
        style.configure("Treeview.Heading", font=("Segoe UI Semibold", 10), padding=(7, 6))
        style.map("Treeview", background=[("selected", COLORS["accent"])], foreground=[("selected", "#ffffff")])

    def _layout(self):
        body = ttk.Frame(self, padding=(8, 8, 8, 5))
        body.pack(fill="both", expand=True)

        controls = ttk.Frame(body)
        controls.pack(fill="x", pady=(0, 6))
        ttk.Label(controls, text="Модель").pack(side="left")
        model = ttk.Combobox(controls, textvariable=self.model_var, values=list(MODELS.values()),
                             state="readonly", width=15)
        model.pack(side="left", padx=(5, 10))
        model.bind("<<ComboboxSelected>>", self._settings_changed)
        ttk.Label(controls, text="Язык").pack(side="left")
        language = ttk.Combobox(controls, textvariable=self.language_var, values=list(LANGUAGES.values()),
                                state="readonly", width=5)
        language.pack(side="left", padx=(5, 10))
        language.bind("<<ComboboxSelected>>", self._settings_changed)
        ttk.Button(controls, text="Добавить файлы…", command=self._choose_files).pack(side="left")
        ttk.Button(controls, text="Добавить папку…", command=self._choose_folder).pack(side="left", padx=(5, 0))

        progress = ttk.Frame(controls)
        progress.pack(side="right")
        self.current_meter = LabeledProgress(progress)
        self.current_meter.pack(fill="x")
        self.total_meter = LabeledProgress(progress)
        self.total_meter.pack(fill="x", pady=(2, 0))

        output_controls = ttk.Frame(body)
        output_controls.pack(fill="x", pady=(0, 6))
        ttk.Label(output_controls, text="Если TXT уже есть").pack(side="left")
        existing_txt = ttk.Combobox(output_controls, textvariable=self.existing_txt_var,
                                    values=list(EXISTING_TXT_OPTIONS.values()), state="readonly", width=14)
        existing_txt.pack(side="left", padx=(5, 0))
        existing_txt.bind("<<ComboboxSelected>>", self._settings_changed)

        ttk.Button(
            output_controls, text="К записи", command=lambda: open_mode(self, queue=False),
        ).pack(side="right")

        table = ttk.Frame(body)
        self.table = table
        self.tree = ttk.Treeview(table, columns=("file", "model", "lang", "state", "folder"),
                                 show="headings", height=6)
        for key, label, width, minimum in (
            ("file", "Запись", 225, 95), ("model", "Модель", 115, 70),
            ("lang", "Язык", 62, 48), ("state", "Статус", 89, 43),
            ("folder", "Исходная папка", 285, 95),
        ):
            self.column_labels[key] = label
            self.tree.heading(key, text=label, anchor="w", command=lambda column=key: self._sort_queue(column))
            self.tree.column(key, width=width, minwidth=minimum, stretch=False, anchor="w")
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.tag_configure("queued", foreground=COLORS["muted"])
        self.tree.tag_configure("running", background="#e9f1ff", foreground="#154cab")
        self.tree.tag_configure("done", background="#eaf6ee", foreground="#246345")
        self.tree.tag_configure("failed", background="#fce8ea", foreground="#a52534")
        self.tree.bind("<ButtonRelease-1>", self._cell_click)
        self.tree.bind("<Configure>", self._fit_columns)
        self.tree.bind("<Double-1>", self._open_row)
        self.tree.bind("<Button-3>", self._show_row_menu)
        self.tree.bind("<Return>", self._open_selected)
        self.tree.bind("<F2>", self._edit_selected_language)
        self.tree.bind("<<TreeviewSelect>>", self._show_selection)
        self.tree.bind("<Motion>", self._show_folder_hint)
        self.tree.bind("<Leave>", self._hide_folder_hint)
        self.tree.bind("<Button-1>", self._table_press, add=True)
        for target in (self, self.tree):
            target.drop_target_register(DND_FILES)
            target.dnd_bind("<<Drop>>", self._drop)

        self.details = ttk.Frame(body, padding=(0, 4, 0, 0))
        self.details.columnconfigure(1, weight=1)
        for row, label, variable, command in (
            (0, "Файл", self.selected_name, self._open_selected),
            (1, "Папка", self.selected_folder, lambda: self._open_selected(reveal=True)),
        ):
            ttk.Label(self.details, text=label, width=6).grid(row=row, column=0, sticky="w")
            tk.Button(
                self.details, textvariable=variable, command=command, width=1, anchor="w",
                font=("Segoe UI", 10, "underline"), cursor="hand2", relief="flat",
                borderwidth=0, padx=2, pady=0, bg=COLORS["page"], fg=COLORS["accent"],
                activebackground=COLORS["border"], activeforeground=COLORS["accent"],
                highlightbackground=COLORS["page"], highlightcolor=COLORS["accent"],
            ).grid(row=row, column=1, sticky="ew")

        self.error_panel = ttk.Frame(self.details)
        self.error_panel.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.error_panel.columnconfigure(0, weight=1)
        ttk.Label(self.error_panel, text="Ошибка").grid(row=0, column=0, sticky="w")
        tk.Button(
            self.error_panel, text="Копировать", command=self._copy_selected_error,
            font=("Segoe UI", 9), relief="flat", borderwidth=0, padx=4, pady=0,
            cursor="hand2", bg=COLORS["page"], fg=COLORS["accent"],
        ).grid(row=0, column=1, sticky="e")
        self.error_text = tk.Text(
            self.error_panel, height=2, width=1, wrap="word", state="disabled",
            font=("Segoe UI", 10), bg=COLORS["surface"], fg=COLORS["text"],
            padx=4, pady=2,
        )
        error_scroll = ttk.Scrollbar(self.error_panel, command=self.error_text.yview)
        def update_error_scroll(first, last):
            error_scroll.set(first, last)
            if float(first) == 0 and float(last) == 1:
                error_scroll.grid_remove()
            else:
                error_scroll.grid()

        self.error_text.configure(yscrollcommand=update_error_scroll)
        self.error_text.grid(row=1, column=0, columnspan=2, sticky="ew")
        error_scroll.grid(row=1, column=2, sticky="ns")
        self.error_text.bind("<<SelectAll>>", self._select_error_text)
        self.error_panel.grid_remove()

        footer = ttk.Frame(body)
        self.footer = footer
        footer.pack(side="bottom", fill="x", pady=(4, 0))
        ttk.Label(footer, textvariable=self.note, style="Muted.TLabel", width=1).pack(side="left", fill="x", expand=True)
        ttk.Label(footer, textvariable=self.phase_text, style="Muted.TLabel").pack(side="right")
        table.pack(fill="both", expand=True)

    def _settings_changed(self, _event=None):
        self.state_data.settings.update(
            model=MODEL_IDS[self.model_var.get()], language=LANGUAGE_IDS[self.language_var.get()],
            existing_txt=EXISTING_TXT_IDS[self.existing_txt_var.get()],
        )
        try:
            self.state_data.save_settings()
        except OSError as exc:
            self.note.set(f"Не удалось сохранить настройки: {exc}")

    def _choose_files(self):
        paths = filedialog.askopenfilenames(
            parent=self, title="Добавить записи", filetypes=[
                ("Аудио и видео", " ".join("*" + ext for ext in sorted(AUDIO_EXTENSIONS))), ("Все файлы", "*"),
            ],
        )
        self._enqueue(paths)

    def _choose_folder(self):
        path = filedialog.askdirectory(parent=self, title="Добавить папку", mustexist=True)
        if path:
            self._enqueue((path,))

    def _drop(self, event):
        self._enqueue(self.tk.splitlist(event.data))
        return COPY

    def _enqueue(self, paths, *, retry: Job | None = None):
        if self.close_after_current or not paths:
            return
        sources = [Path(path) for path in paths]
        if retry is None:
            model = MODEL_IDS[self.model_var.get()]
            language = LANGUAGE_IDS[self.language_var.get()]
            existing_txt = EXISTING_TXT_IDS[self.existing_txt_var.get()]
        else:
            model, language, existing_txt = retry.model, retry.language, retry.existing_txt
        self.validating[model] += 1
        self.note.set("Ищу и проверяю записи…")
        self.probes.put(("drop", model, language, existing_txt, sources))

    def _accept_files(self, model, language, existing_txt, accepted, submitted, error):
        self.validating[model] -= 1
        if not self.validating[model]:
            del self.validating[model]
        if error:
            self.note.set(error)
            return
        count = self.state_data.enqueue(list(accepted), model, language, durations=accepted, existing_txt=existing_txt)
        skipped = submitted - count
        self.note.set(f"Добавлено: {count}" + (f" · Пропущено: {skipped}" if skipped else ""))
        if count:
            self._request_durations()
            self._render_queue()

    def _row(self, job: Job):
        source = Path(job.source)
        label = STATES[job.state]
        if job is self.current:
            label = f"{self.current_progress:.0f}%"
        language = LANGUAGES[job.detected_language or job.language]
        model = MODELS[job.model]
        if job.state == "queued":
            model, language = f"{model} ▾", f"{language} ▾"
        return (source.name, model, language, label, str(source.parent))

    def _sort_queue(self, column):
        self.sort_descending = self.sort_column == column and not self.sort_descending
        self.sort_column = column
        arrow = "▼" if self.sort_descending else "▲"
        for key, label in self.column_labels.items():
            self.tree.heading(key, text=f"{label} {arrow}" if key == column else label)
        self._render_queue(reset_scroll=True)

    def _render_queue(self, *, reset_scroll=False):
        self._hide_folder_hint()
        focused = self.tree.focus()
        focus_visible = focused and self.tree.bbox(focused)
        y = self.tree.yview()[0]
        order = ([self.current] if self.current else []) + self.state_data.pending(self.active_model)
        order.extend(job for job in reversed(self.state_data.jobs) if job.state in ("done", "failed", "skipped"))
        rows = [(job, self._row(job)) for job in order]
        if self.sort_column == "state":
            rows.sort(key=lambda row: STATUS_ORDER[row[0].state], reverse=self.sort_descending)
        elif self.sort_column:
            index = self.tree["columns"].index(self.sort_column)
            rows.sort(key=lambda row: row[1][index].casefold(), reverse=self.sort_descending)

        previous_ids = self.tree.get_children()
        row_ids = tuple(job.id for job, _ in rows)
        removed_ids = set(previous_ids).difference(row_ids)
        if removed_ids:
            self.tree.delete(*removed_ids)
        for job, values in rows:
            if self.tree.exists(job.id):
                self.tree.item(job.id, values=values, tags=(job.state,))
            else:
                self.tree.insert("", "end", iid=job.id, values=values, tags=(job.state,))
        if row_ids != self.tree.get_children():
            self.tree.set_children("", *row_ids)
        self.tree.yview_moveto(0 if reset_scroll else y)
        if not reset_scroll and focus_visible and self.tree.exists(focused):
            self.tree.see(focused)
        self._show_selection()
        self._render_progress()

    def _render_progress(self):
        self.current_meter.set(self.current_progress / 100 if self.current else 0,
                               f"Файл  {self.current_progress:.0f}%" if self.current else "Файл  —")
        fraction = min(1, max(0, (self.current_progress - 15) / 83)) if self.current else 0
        percent, complete, count, failed = self.state_data.batch_progress(fraction)
        position = min(count, complete + int(self.current is not None))
        self.total_meter.set(percent / 100, f"Очередь  {percent:.0f}%  ·  {position}/{count}")
        phase = self.phase if self.current else ""
        if self.current and self.current.duration and fraction > 0:
            speed = self.current.duration * fraction / max(monotonic() - self.started_at, 0.1)
            phase = f"{speed:.1f}×  ·  {phase}"
        if failed:
            phase = f"{phase}  ·  Ошибки: {failed}" if phase else f"Ошибки: {failed}"
        self.phase_text.set(phase)

    def _start_next(self):
        if self.current or self.close_after_current:
            return
        pending = self.state_data.pending(self.active_model)
        if not pending or (self.active_model in self.validating and pending[0].model != self.active_model):
            return
        job = pending[0]
        job.state = "running"
        self.current = job
        self.active_model = job.model
        self.current_progress = 0
        self.started_at = monotonic()
        self.phase = "Подготовка"
        self._render_queue()
        if not self.tree.selection():
            self.tree.see(job.id)
        threading.Thread(target=self._process, args=(job,), daemon=True).start()

    def _process(self, job: Job):
        try:
            result = self.worker.recognize(
                job, lambda pct, msg: self.events.put(("progress", pct, msg)),
                lambda metadata: self.events.put(("metadata", metadata)),
            )
            self.events.put(("skipped" if result is None else "done", result))
        except Exception as exc:
            self.events.put(("failed", str(exc)))

    def _request_durations(self):
        for job in self.state_data.jobs:
            if job.state in ("queued", "running") and not job.duration and job.id not in self.requested_durations:
                self.requested_durations.add(job.id)
                self.probes.put(("duration", job.id, Path(job.source)))

    def _probe_durations(self):
        while True:
            request, *values = self.probes.get()
            if request == "drop":
                model, language, existing_txt, sources = values
                if not shutil.which("ffprobe"):
                    self.events.put(("drop", model, language, existing_txt, {}, 0, "FFprobe не найден в PATH"))
                    continue
                accepted = {}
                submitted = 0
                seen = set()
                for source in iter_media_candidates(sources):
                    try:
                        source = source.resolve()
                        if source in seen:
                            continue
                        seen.add(source)
                        submitted += 1
                        if source.is_file():
                            accepted[source] = audio_duration(source)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                        continue
                error = "" if submitted else "В выбранных папках не найдено аудио или видео"
                self.events.put(("drop", model, language, existing_txt, accepted, submitted, error))
                continue
            job_id, source = values
            try:
                duration = audio_duration(source)
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                continue
            if duration:
                self.events.put(("duration", job_id, duration))

    def _poll(self):
        self.poll_after = None
        while True:
            try:
                event, *values = self.events.get_nowait()
            except queue.Empty:
                break
            if event == "drop":
                self._accept_files(*values)
                self._start_next()
            elif event == "duration":
                job_id, duration = values
                job = next((job for job in self.state_data.jobs if job.id == job_id), None)
                if job is not None and not job.duration:
                    job.duration = duration
                    self._render_progress()
            elif event == "metadata":
                metadata, = values
                self.current.duration = metadata.get("duration") or self.current.duration
                self.current.detected_language = metadata.get("language") or self.current.detected_language
                if self.sort_column == "lang":
                    self._render_queue()
                else:
                    self.tree.item(self.current.id, values=self._row(self.current))
                    self._render_progress()
            elif event == "progress":
                self.current_progress = max(self.current_progress, values[0])
                self.phase = values[1]
                self.tree.item(self.current.id, values=self._row(self.current))
                self._render_progress()
            else:
                job, self.current = self.current, None
                job.state = event
                if event == "done":
                    job.result = values[0]
                    self.note.set(f"Сохранено: {Path(job.result).name}")
                elif event == "skipped":
                    self.active_model = self.worker.model
                    self.note.set("Запись пропущена: TXT уже есть.")
                else:
                    job.error = values[0]
                    self.note.set("Выберите строку с ошибкой для просмотра подробностей.")
                if self.close_after_current:
                    self._shutdown()
                    return
                self._render_queue()
                if event == "failed" and not self.tree.selection():
                    self.tree.selection_set(job.id)
                    self.tree.see(job.id)
                self._start_next()
        self.poll_after = self.after(100, self._poll)

    def _cell_click(self, event):
        if self.resize_column:
            self.after_idle(self._fit_columns, None, self.resize_column)
            self.resize_column = ""
            return
        column = self.tree.identify_column(event.x)
        row = self.tree.identify_row(event.y)
        if row and column in ("#2", "#3"):
            self._show_edit_menu(row, "model" if column == "#2" else "lang")

    def _table_press(self, event):
        self._hide_folder_hint()
        if self.tree.identify_region(event.x, event.y) == "separator":
            self.resize_column = self.tree.identify_column(event.x)

    def _fit_columns(self, _event=None, resized=""):
        available = self.tree.winfo_width() - 4
        if available <= 0:
            return
        leading = self.tree["columns"][:-1]
        occupied = sum(self.tree.column(col, "width") for col in leading)
        folder_min = self.tree.column("folder", "minwidth")
        excess = occupied + folder_min - available
        if excess > 0:
            resized_col = self.tree.column(resized, "id") if resized and resized != "#5" else "file"
            for col in (resized_col, *(other for other in leading if other != resized_col)):
                width = self.tree.column(col, "width")
                shrink = min(excess, width - self.tree.column(col, "minwidth"))
                self.tree.column(col, width=width - shrink)
                occupied -= shrink
                excess -= shrink
                if excess <= 0:
                    break
        self.tree.column("folder", width=max(folder_min, available - occupied))
        self.tree.xview_moveto(0)

    def _show_selection(self, _event=None):
        selected = self.tree.selection()
        if not selected:
            self.details.pack_forget()
            return
        row = selected[0]
        self.selected_name.set(self.tree.set(row, "file"))
        self.selected_folder.set(self.tree.set(row, "folder"))
        if "failed" in self.tree.item(row, "tags"):
            job = next(job for job in self.state_data.jobs if job.id == row)
            if self.error_text.get("1.0", "end-1c") != job.error:
                self.error_text.configure(state="normal")
                self.error_text.delete("1.0", "end")
                self.error_text.insert("1.0", job.error)
                self.error_text.configure(state="disabled")
                self.error_text.yview_moveto(0)
            self.error_panel.grid()
        else:
            self.error_panel.grid_remove()
        if not self.details.winfo_manager():
            self.details.pack(side="bottom", fill="x", before=self.table)

    def _select_error_text(self, _event):
        self.error_text.tag_add("sel", "1.0", "end-1c")
        return "break"

    def _copy_selected_error(self):
        selected = self.tree.selection()
        if selected:
            job = next((job for job in self.state_data.jobs if job.id == selected[0]), None)
            if job is not None and job.state == "failed":
                self._copy_error(job)

    def _copy_error(self, job):
        diagnostic = (
            f"Файл: {job.source}\n"
            f"Модель: {MODELS[job.model]}\n"
            f"Язык: {LANGUAGES[job.language]}\n\n"
            f"Ошибка:\n{job.error}"
        )
        self.clipboard_clear()
        self.clipboard_append(diagnostic)
        self.note.set("Ошибка скопирована")

    def _edit_selected_language(self, _event=None):
        selected = self.tree.selection()
        if selected:
            self._show_edit_menu(selected[0], "lang")

    def _show_edit_menu(self, row, column):
        job = next(job for job in self.state_data.jobs if job.id == row)
        if job.state != "queued":
            return
        self.tree.see(row)
        self.tree.update_idletasks()
        cell = self.tree.bbox(row, column)
        if not cell:
            return
        x, y, _width, height = cell
        menu = tk.Menu(self, tearoff=False)
        choices = MODELS if column == "model" else LANGUAGES
        for value, label in choices.items():
            menu.add_command(label=label, command=lambda code=value: self._edit_job(job, column, code))
        menu.bind("<Unmap>", lambda _event: self.after_idle(menu.destroy), add=True)
        try:
            menu.tk_popup(self.tree.winfo_rootx() + x, self.tree.winfo_rooty() + y + height)
        finally:
            menu.grab_release()

    def _edit_job(self, job: Job, column: str, value: str):
        if job.state != "queued":
            return
        if column == "model":
            job.model = value
        else:
            job.language = value
            job.detected_language = ""
        self._render_queue()
        self.tree.see(job.id)

    def _hide_folder_hint(self, _event=None):
        if self.hint_after:
            self.after_cancel(self.hint_after)
            self.hint_after = None
        if self.folder_hint:
            self.folder_hint.destroy()
            self.folder_hint = None
        self.hinted_row = ""

    def _show_folder_hint(self, event):
        row = self.tree.identify_row(event.y)
        if row == self.hinted_row:
            return
        self._hide_folder_hint()
        if not row:
            return
        self.hinted_row = row
        self.hint_after = self.after(450, self._open_path_hint, row, event.x_root, event.y_root)

    def _open_path_hint(self, row, pointer_x, pointer_y):
        self.hint_after = None
        if not self.tree.exists(row):
            return
        hint = tk.Toplevel(self)
        self.folder_hint = hint
        hint.overrideredirect(True)
        path = Path(self.tree.set(row, "folder")) / self.tree.set(row, "file")
        ttk.Label(hint, text=str(path), padding=(7, 4), wraplength=580, justify="left").pack()
        hint.update_idletasks()
        x = max(0, min(pointer_x + 8, self.winfo_screenwidth() - hint.winfo_reqwidth()))
        y = pointer_y + 16
        if y + hint.winfo_reqheight() > self.winfo_screenheight():
            y = max(0, pointer_y - hint.winfo_reqheight() - 4)
        hint.geometry(f"+{x}+{y}")

    def _open_row(self, event):
        column = self.tree.identify_column(event.x)
        row = self.tree.identify_row(event.y)
        if not row or column not in ("#1", "#4", "#5"):
            return
        job = next(job for job in self.state_data.jobs if job.id == row)
        if column == "#4" and job.state == "failed":
            self.tree.selection_set(row)
            self._show_selection()
            self.error_text.focus_set()
        else:
            self._open_source(job, reveal=column != "#1")

    def _show_row_menu(self, event):
        row = self.tree.identify_row(event.y)
        if not row or self.tree.identify_region(event.x, event.y) != "cell":
            return
        job = next(job for job in self.state_data.jobs if job.id == row)
        self._hide_folder_hint()
        self.tree.selection_set(row)
        self.tree.focus(row)
        self.tree.focus_set()
        menu = tk.Menu(self, tearoff=False)
        if job.state == "failed":
            menu.add_command(label="Копировать ошибку", command=lambda: self._copy_error(job))
        can_retry = job.state in ("done", "failed", "skipped") and not self.close_after_current
        menu.add_command(label="Повторно поставить в очередь", state="normal" if can_retry else "disabled",
                         command=lambda: self._enqueue([job.source], retry=job))
        menu.add_command(label="Открыть папку", command=lambda: self._open_source(job, reveal=True))
        menu.add_command(label="Открыть файл", command=lambda: self._open_source(job))
        menu.bind("<Unmap>", lambda _event: self.after_idle(menu.destroy), add=True)
        try:
            menu.tk_popup(event.x_root, event.y_root)
        finally:
            menu.grab_release()

    def _open_selected(self, _event=None, *, reveal=False):
        selected = self.tree.selection()
        if not selected:
            return
        job = next(job for job in self.state_data.jobs if job.id == selected[0])
        self._open_source(job, reveal=reveal)

    def _open_source(self, job: Job, *, reveal: bool = False):
        source = Path(job.source)
        if not source.is_file():
            self.note.set(f"Файл не найден: {source}")
            return
        try:
            if os.name == "nt":
                if reveal:
                    subprocess.Popen(f'explorer.exe /select,"{source}"')
                else:
                    os.startfile(source)
            else:
                subprocess.Popen(["xdg-open", str(source.parent if reveal else source)])
        except OSError as exc:
            self.note.set(str(exc))

    def _close_requested(self):
        if not self.current:
            self._shutdown()
        elif not self.close_after_current and messagebox.askyesno(
            "Закрыть очередь", "Закрыть окно после текущей записи? Оставшиеся задания будут сброшены.",
            parent=self,
        ):
            self.close_after_current = True
            self.note.set("Окно закроется после текущей записи")

    def _shutdown(self):
        if self.poll_after is not None:
            self.after_cancel(self.poll_after)
        self._hide_folder_hint()
        self.worker.close()
        self.destroy()


def main():
    STATE_HOME.mkdir(parents=True, exist_ok=True)
    with (STATE_HOME / "instance.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            if show_window(WINDOW_TITLE):
                return
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo("Очередь расшифровки", "Очередь уже открыта.", parent=root)
            root.destroy()
            return
        try:
            state = QueueState(STATE_HOME / "queue.json")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            root = tk.Tk()
            root.withdraw()
            messagebox.showerror("Не удалось загрузить настройки", f"{STATE_HOME / 'queue.json'}\n\n{exc}", parent=root)
            root.destroy()
            return
        App(state).mainloop()


if __name__ == "__main__":
    main()
