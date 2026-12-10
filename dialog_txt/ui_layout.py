from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from typing import Callable

from .localization import UI_LANGUAGE_CODES
from .mode_launcher import open_mode
from .settings import ALLOWED_COMPUTE_TYPES
from .transcription_backends import ALLOWED_DEVICES, ALLOWED_TRANSCRIPTION_LIBRARIES


class HoverTooltip:
    def __init__(
        self,
        widget: tk.Widget,
        text_getter: Callable[[], str],
        *,
        delay_ms: int = 350,
    ) -> None:
        self.widget = widget
        self.text_getter = text_getter
        self.delay_ms = delay_ms
        self._after_id: str | None = None
        self._tooltip_window: tk.Toplevel | None = None
        self.widget.bind("<Enter>", self._on_enter, add="+")
        self.widget.bind("<Leave>", self._on_leave, add="+")
        self.widget.bind("<ButtonPress>", self._on_leave, add="+")
        self.widget.bind("<Destroy>", self._on_destroy, add="+")

    def _on_enter(self, _event=None) -> None:
        self._cancel_pending()
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _on_leave(self, _event=None) -> None:
        self._cancel_pending()
        self._hide()

    def _on_destroy(self, _event=None) -> None:
        self._cancel_pending()
        self._hide()

    def _cancel_pending(self) -> None:
        if self._after_id is None:
            return
        self.widget.after_cancel(self._after_id)
        self._after_id = None

    def _show(self) -> None:
        self._after_id = None
        if self._tooltip_window is not None:
            return
        text = self.text_getter().strip()
        if not text:
            return
        x, y = self.widget.winfo_pointerxy()
        tooltip_window = tk.Toplevel(self.widget)
        tooltip_window.wm_overrideredirect(True)
        try:
            tooltip_window.attributes("-topmost", True)
        except tk.TclError:
            pass
        tooltip_window.wm_geometry(f"+{x + 14}+{y + 14}")
        label = tk.Label(
            tooltip_window,
            text=text,
            justify=tk.LEFT,
            wraplength=360,
            bg="#fffbe6",
            fg="#202020",
            relief=tk.SOLID,
            bd=1,
            padx=6,
            pady=4,
        )
        label.pack()
        self._tooltip_window = tooltip_window

    def _hide(self) -> None:
        if self._tooltip_window is None:
            return
        self._tooltip_window.destroy()
        self._tooltip_window = None


def build_ui(app) -> None:
    style = ttk.Style(app)
    style.configure("Treeview", rowheight=19)
    style.configure("ErrorStatus.TLabel", foreground="#b42318")
    style.configure("Monitor.TButton", padding=(4, 2), anchor=tk.CENTER)
    style.configure("Download.TButton", padding=0, anchor=tk.CENTER)
    if sys.platform == "win32":
        from .windows_tinted_button import configure_tinted_button
        try:
            configure_tinted_button(app, style)
        except (OSError, tk.TclError):
            style.configure("Folder.TButton", background="#d9efff")
    else:
        style.configure("Folder.TButton", background="#d9efff")
    style.configure("Compact.Horizontal.TProgressbar", thickness=8)
    style.element_create("ProgressText.label", "from", "default", "Label.label")
    style.layout("Labeled.Horizontal.TProgressbar", [
        ("Horizontal.Progressbar.trough", {"sticky": "nswe", "children": [
            ("Horizontal.Progressbar.pbar", {"side": "left", "sticky": "ns"}),
        ]}),
        ("ProgressText.label", {"sticky": ""}),
    ])
    style.configure("Labeled.Horizontal.TProgressbar", text="0%", foreground="#202020")

    top = ttk.Frame(app, padding=6)
    top.pack(fill=tk.BOTH, expand=True)

    app.status_label = ttk.Label(top, text="", anchor=tk.W, justify=tk.LEFT,
                                 wraplength=580)
    app.status_label.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))
    app.status_label.bind(
        "<Configure>",
        lambda event: app.status_label.configure(wraplength=max(1, event.width)),
    )

    app.controls_box = ttk.LabelFrame(top, text=app._tr("group_recording"), padding=6)
    app.controls_box.pack(fill=tk.X)
    app.controls_box.columnconfigure(0, weight=1)

    devices_grid = ttk.Frame(app.controls_box)
    devices_grid.grid(row=0, column=0, sticky=tk.EW)
    devices_grid.columnconfigure(1, weight=4)
    devices_grid.columnconfigure(2, weight=1)

    app.mic_label = ttk.Label(devices_grid, text=app._tr("label_microphone"))
    app.mic_label.grid(row=0, column=0, sticky=tk.E, padx=(0, 4))
    app.output_label = ttk.Label(devices_grid, text=app._tr("label_audio_output"))
    app.output_label.grid(row=1, column=0, sticky=tk.E, padx=(0, 4), pady=(4, 0))
    app.mic_combo = ttk.Combobox(devices_grid, state="readonly", width=18)
    app.mic_combo.grid(row=0, column=1, sticky=tk.EW)
    app.mic_combo.bind("<<ComboboxSelected>>", app._on_mic_selected)
    app.output_combo = ttk.Combobox(devices_grid, state="readonly", width=18)
    app.output_combo.grid(row=1, column=1, sticky=tk.EW, pady=(4, 0))
    app.output_combo.bind("<<ComboboxSelected>>", app._on_output_selected)

    app.mic_level = ttk.Progressbar(devices_grid, length=65, maximum=100,
                                  style="Compact.Horizontal.TProgressbar")
    app.mic_level.grid(row=0, column=2, sticky=tk.EW, padx=(4, 3))
    app.desktop_level = ttk.Progressbar(devices_grid, length=65, maximum=100,
                                      style="Compact.Horizontal.TProgressbar")
    app.desktop_level.grid(row=1, column=2, sticky=tk.EW, padx=(4, 3), pady=(4, 0))

    monitor_actions = ttk.Frame(devices_grid)
    monitor_actions.grid(row=0, column=3, sticky=tk.W, padx=(0, 4))
    app._monitor_pause_icon = tk.PhotoImage(master=app, width=12, height=12)
    app._monitor_pause_icon.put("#263238", to=(3, 2, 5, 10))
    app._monitor_pause_icon.put("#263238", to=(7, 2, 9, 10))
    app._monitor_play_icon = tk.PhotoImage(master=app, width=12, height=12)
    for y in range(2, 10):
        right = 4 + min(y - 2, 9 - y) * 2
        app._monitor_play_icon.put("#263238", to=(3, y, right, y + 1))
    app.monitor_toggle_button = ttk.Button(
        monitor_actions, image=app._monitor_pause_icon, style="Monitor.TButton",
        command=app._toggle_idle_monitoring,
    )
    app.monitor_toggle_button.grid(row=0, column=0, padx=(0, 2))
    app.refresh_mic_button = ttk.Button(monitor_actions, text="↻", width=3,
                                       command=app._refresh_microphones)
    app.refresh_mic_button.grid(row=0, column=1)
    actions = ttk.Frame(devices_grid)
    actions.grid(row=0, column=4, sticky=tk.EW)
    actions.columnconfigure(1, weight=1)
    app.ui_language_frame = ttk.Frame(actions)
    app.ui_language_frame.grid(row=0, column=0, sticky=tk.W, padx=(0, 6))
    app.ui_language_label = ttk.Label(app.ui_language_frame, text=app._tr("label_ui_language"))
    app.ui_language_label.grid(row=0, column=0, padx=(0, 4))
    app.ui_language_combo = ttk.Combobox(
        app.ui_language_frame, state="readonly", width=4,
        values=list(UI_LANGUAGE_CODES.keys()), textvariable=app.ui_language_code_var,
    )
    app.ui_language_combo.grid(row=0, column=1)
    app.ui_language_combo.bind("<<ComboboxSelected>>", app._on_ui_language_selected)
    app.record_button = tk.Button(
        actions, text=app._tr("record_start"), command=app._toggle_recording,
        bg="#1f8b4c", fg="white", activebackground="#176a38",
        activeforeground="white", disabledforeground="#d8d8d8",
        relief=tk.FLAT, bd=0, padx=12, pady=2,
    )
    app.record_button.grid(row=0, column=1, sticky=tk.EW)
    app.open_queue_button = ttk.Button(
        actions, text=app._tr("btn_open_file_queue"), command=lambda: open_mode(app, queue=True),
    )
    app.open_queue_button.grid(row=0, column=2, padx=(5, 0))
    name_row = ttk.Frame(devices_grid)
    name_row.grid(row=1, column=3, columnspan=2, sticky=tk.EW, pady=(4, 0))
    name_row.columnconfigure(1, weight=1)
    app.pending_short_name_label = ttk.Label(name_row, text=app._tr("label_next_short_name"))
    app.pending_short_name_label.grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
    app.pending_short_name_entry = ttk.Entry(name_row, width=20,
                                           textvariable=app.pending_short_name_var)
    app.pending_short_name_entry.grid(row=0, column=1, sticky=tk.EW)
    app.pending_language_combo = ttk.Combobox(name_row, width=4, values=("ru", "en", "auto"),
                                               textvariable=app.pending_language_var)
    app.pending_language_combo.grid(row=0, column=2, padx=(4, 0))
    HoverTooltip(app.pending_language_combo, lambda: app._tr("tooltip_recording_language"))
    app._update_status_line()

    app.transcribe_box = ttk.LabelFrame(top, text=app._tr("group_transcription"), padding=6)
    app.transcribe_box.pack(fill=tk.X, pady=(6, 0))
    app.transcribe_box.columnconfigure(1, weight=1)

    primary_row = ttk.Frame(app.transcribe_box)
    primary_row.grid(row=0, column=0, columnspan=5, sticky=tk.EW)
    primary_row.columnconfigure(2, weight=1)
    primary_row.columnconfigure(4, weight=1)
    app.auto_transcribe_check = ttk.Checkbutton(
        primary_row,
        text=app._tr("auto_transcribe_after_record"),
        variable=app.auto_transcribe_var,
    )
    app.auto_transcribe_check.grid(row=0, column=0, sticky=tk.W, padx=(0, 8))
    app.self_label_label = ttk.Label(primary_row, text=app._tr("label_speaker_mic"))
    app.self_label_label.grid(row=0, column=1, sticky=tk.W, padx=(0, 4))
    app.self_label_entry = ttk.Entry(primary_row, textvariable=app.self_label_var)
    app.self_label_entry.grid(row=0, column=2, sticky=tk.EW, padx=(0, 8))
    app.other_label_label = ttk.Label(primary_row, text=app._tr("label_speaker_desktop"))
    app.other_label_label.grid(row=0, column=3, sticky=tk.W, padx=(0, 4))
    app.other_label_entry = ttk.Entry(primary_row, textvariable=app.other_label_var)
    app.other_label_entry.grid(row=0, column=4, sticky=tk.EW)

    backend_row = ttk.Frame(app.transcribe_box)
    app.backend_row = backend_row
    backend_row.grid(row=1, column=0, columnspan=5, sticky=tk.W, pady=(4, 0))
    app.library_label = ttk.Label(backend_row, text=app._tr("label_library"))
    app.library_label.grid(row=0, column=0, sticky=tk.W)
    app.library_combo = ttk.Combobox(
        backend_row,
        state="readonly",
        width=14,
        values=list(ALLOWED_TRANSCRIPTION_LIBRARIES),
        textvariable=app.transcription_library_var,
    )
    app.library_combo.grid(row=0, column=1, sticky=tk.W, padx=(3, 8))
    app.library_combo.bind("<<ComboboxSelected>>", app._on_transcription_library_selected)
    app.model_label = ttk.Label(backend_row, text=app._tr("label_model"))
    app.model_label.grid(row=0, column=2, sticky=tk.W)
    app.model_combo = ttk.Combobox(
        backend_row,
        state="readonly",
        width=14,
        values=[],
        textvariable=app.model_var,
    )
    app.model_combo.grid(row=0, column=3, sticky=tk.W, padx=(3, 8))
    app.device_label = ttk.Label(backend_row, text=app._tr("label_device"))
    app.device_label.grid(row=0, column=4, sticky=tk.W)
    app.device_combo = ttk.Combobox(
        backend_row,
        state="readonly",
        width=5,
        values=list(ALLOWED_DEVICES),
        textvariable=app.device_var,
    )
    app.device_combo.grid(row=0, column=5, sticky=tk.W, padx=(3, 8))
    app.compute_label = ttk.Label(backend_row, text=app._tr("label_compute"))
    app.compute_label.grid(row=0, column=6, sticky=tk.W)
    app.compute_type_combo = ttk.Combobox(
        backend_row,
        state="readonly",
        width=8,
        values=list(ALLOWED_COMPUTE_TYPES),
        textvariable=app.compute_type_var,
    )
    app.compute_type_combo.grid(row=0, column=7, sticky=tk.W)

    options_row = ttk.Frame(app.transcribe_box)
    options_row.grid(row=2, column=0, columnspan=5, sticky=tk.W, pady=(4, 0))
    app.vad_filter_check = ttk.Checkbutton(
        options_row,
        text=app._tr("vad_filter"),
        variable=app.vad_filter_var,
    )
    app.vad_filter_check.grid(row=0, column=0, sticky=tk.W, padx=(0, 8))
    app.include_timestamps_check = ttk.Checkbutton(
        options_row,
        text=app._tr("include_timestamps"),
        variable=app.include_timestamps_var,
    )
    app.include_timestamps_check.grid(row=0, column=1, sticky=tk.W, padx=(0, 8))
    app.transcribe_mix_track_check = ttk.Checkbutton(
        options_row,
        text=app._tr("transcribe_mix_track"),
        variable=app.transcribe_mix_track_var,
    )
    app.transcribe_mix_track_check.grid(row=0, column=2, sticky=tk.W, padx=(0, 8))
    app.beam_label = ttk.Label(options_row, text=app._tr("label_beam"))
    app.beam_label.grid(row=0, column=4, sticky=tk.W)
    app.beam_spinbox = ttk.Spinbox(
        options_row,
        from_=1,
        to=10,
        width=4,
        textvariable=app.beam_size_var,
    )
    app.beam_spinbox.grid(row=0, column=5, sticky=tk.W)
    app.auto_select_model_check = ttk.Checkbutton(
        options_row,
        text=app._tr("auto_select_model"),
        variable=app.auto_select_model_var,
        command=app._sync_transcription_settings_ui,
    )
    app.auto_select_model_check.grid(row=0, column=3, sticky=tk.W, padx=(0, 8))
    HoverTooltip(app.auto_select_model_check, lambda: app._tr("tooltip_auto_select_model"))

    server_progress_row = ttk.Frame(top)
    server_progress_row.pack(fill=tk.X, pady=(6, 0))
    server_progress_row.columnconfigure(1, weight=1)
    app.server_box = ttk.LabelFrame(server_progress_row, text=app._tr("group_server"), padding=6)
    app.server_box.grid(row=0, column=0, sticky=tk.W)
    network_row = app.server_box
    app.transcription_mode_label = ttk.Label(network_row, text=app._tr("label_transcription_mode"))
    app.transcription_mode_label.grid(row=0, column=0, sticky=tk.W)
    app.transcription_mode_combo = ttk.Combobox(network_row, state="readonly", width=8, values=["local", "network"], textvariable=app.transcription_mode_var)
    app.transcription_mode_combo.grid(row=0, column=1, sticky=tk.W, padx=(3, 8))
    def resize_mode_combo(*_args):
        app.transcription_mode_combo.configure(width=max(6, len(app.transcription_mode_var.get())))
    app.transcription_mode_var.trace_add("write", resize_mode_combo)
    resize_mode_combo()
    app.network_url_label = ttk.Label(network_row, text=app._tr("label_network_url"))
    app.network_url_label.grid(row=0, column=2, sticky=tk.W)
    app.network_url_entry = ttk.Entry(
        network_row, width=14, textvariable=app.network_whisper_address_var
    )
    app.network_url_entry.grid(row=0, column=3, sticky=tk.EW, padx=(3, 8))
    app.network_url_entry.bind("<<Paste>>", app._paste_network_whisper_url)
    app.network_port_label = ttk.Label(network_row, text=app._tr("server_port"))
    app.network_port_label.grid(row=0, column=4, sticky=tk.W)
    app.network_port_entry = ttk.Entry(
        network_row, width=5, textvariable=app.network_whisper_port_var
    )
    app.network_port_entry.grid(row=0, column=5, padx=(3, 8))
    if sys.platform == "win32":
        from .server_ui import ServerControls

        app.server_controls = ServerControls(app, network_row)

    progress_box = ttk.Frame(server_progress_row)
    progress_box.grid(row=0, column=1, sticky=tk.NSEW, padx=(8, 0), pady=(8, 0))
    progress_box.columnconfigure(0, weight=1)
    progress_box.rowconfigure(0, weight=1)
    app.progress = ttk.Progressbar(progress_box, mode="determinate", maximum=100, length=50,
                                   style="Labeled.Horizontal.TProgressbar")
    app.progress.grid(row=0, column=0, sticky=tk.NSEW, pady=1)
    app.cancel_transcribe_button = ttk.Button(
        progress_box, text=app._tr("cancel"), command=app._cancel_transcription,
        state=tk.DISABLED,
    )
    app.cancel_transcribe_button.grid(row=0, column=1, sticky=tk.NSEW, padx=(4, 0))

    app.recordings_box = ttk.LabelFrame(top, text=app._tr("group_recordings"), padding=6)
    app.recordings_box.pack(fill=tk.BOTH, expand=True, pady=(6, 0))

    recordings_actions = ttk.Frame(app.recordings_box)
    recordings_actions.pack(fill=tk.X, pady=(0, 4))
    for column in range(7):
        recordings_actions.columnconfigure(column, weight=1)
    app.transcribe_selected_button = ttk.Button(
        recordings_actions,
        text=app._tr("btn_queue_selected"),
        command=app._transcribe_selected,
    )
    app.transcribe_selected_button.grid(row=0, column=0, sticky=tk.EW)
    app.queue_untranscribed_button = ttk.Button(
        recordings_actions,
        text=app._tr("btn_queue_untranscribed"),
        command=app._queue_untranscribed,
    )
    app.queue_untranscribed_button.grid(row=0, column=1, sticky=tk.EW, padx=(4, 0))
    app.refresh_recordings_button = ttk.Button(
        recordings_actions,
        text=app._tr("btn_refresh_list"),
        command=app._refresh_recordings,
    )
    app.refresh_recordings_button.grid(row=0, column=2, sticky=tk.EW, padx=(4, 0))
    app.open_folder_button = ttk.Button(
        recordings_actions,
        text=app._tr("btn_open_folder"),
        command=app._open_selected_folder,
    )
    app.open_folder_button.grid(row=0, column=3, sticky=tk.EW, padx=(4, 0))
    app.delete_selected_button = ttk.Button(
        recordings_actions,
        text=app._tr("btn_delete_selected"),
        command=app._delete_selected_recordings,
    )
    app.delete_selected_button.grid(row=0, column=4, sticky=tk.EW, padx=(4, 0))
    app.trim_selected_button = ttk.Button(
        recordings_actions, text=app._tr("btn_trim"), command=app._trim_selected_recording,
    )
    app.trim_selected_button.grid(row=0, column=5, sticky=tk.EW, padx=(4, 0))

    app.choose_recordings_directory_button = ttk.Button(
        recordings_actions, style="Folder.TButton",
        text=app._tr("btn_recordings_directory"), command=app._choose_recordings_directory,
    )
    app.choose_recordings_directory_button.grid(row=0, column=6, sticky=tk.EW, padx=(4, 0))

    columns = ("session", "short_name", "language", "duration", "audio", "txt", "queue", "download")
    app.recordings_tree = ttk.Treeview(app.recordings_box, columns=columns,
                                     displaycolumns=("session", "short_name", "language", "duration", "audio", "txt", "queue", "download"),
                                     show="headings")
    app.recordings_tree.heading("download", text="DL")
    app.recordings_tree.column("download", width=26, minwidth=26, anchor=tk.CENTER, stretch=False)
    app.recordings_tree.heading("session", text=app._tr("col_session"))
    app.recordings_tree.heading("short_name", text=app._tr("col_short_name"))
    app.recordings_tree.heading("language", text=app._tr("col_language"))
    app.recordings_tree.heading("duration", text=app._tr("col_duration"))
    app.recordings_tree.heading("audio", text=app._tr("col_audio"))
    app.recordings_tree.heading("txt", text=app._tr("col_txt"))
    app.recordings_tree.heading("queue", text=app._tr("col_queue"))
    app.recordings_tree.column("session", width=122, minwidth=100, anchor=tk.CENTER, stretch=False)
    app.recordings_tree.column("short_name", width=145, minwidth=60, anchor=tk.W, stretch=True)
    app.recordings_tree.column("language", width=38, minwidth=38, anchor=tk.CENTER, stretch=False)
    app.recordings_tree.column("duration", width=70, minwidth=62, anchor=tk.CENTER, stretch=False)
    app.recordings_tree.column("audio", width=48, minwidth=40, anchor=tk.CENTER, stretch=False)
    app.recordings_tree.column("txt", width=32, minwidth=28, anchor=tk.CENTER, stretch=False)
    app.recordings_tree.column("queue", width=48, minwidth=40, anchor=tk.CENTER, stretch=False)
    app.recordings_tree.pack(fill=tk.BOTH, expand=True)
    app.recordings_tree.tag_configure("latest_batch", background="#dff2df", foreground="#173d17")
    app._download_icon = tk.PhotoImage(master=app, width=12, height=12)
    # Draw a crisp download arrow and tray without relying on font glyph metrics.
    app._download_icon.put("#263238", to=(5, 1, 7, 7))
    for left, right, y in ((2, 10, 5), (3, 9, 6), (4, 8, 7), (5, 7, 8)):
        app._download_icon.put("#263238", to=(left, y, right, y + 1))
    app._download_icon.put("#263238", to=(1, 9, 3, 12))
    app._download_icon.put("#263238", to=(9, 9, 11, 12))
    app._download_icon.put("#263238", to=(1, 11, 11, 12))
    app._transcript_buttons = {}
    app._transcript_buttons_after_id = None
    app.recordings_tree.configure(yscrollcommand=app._schedule_transcript_buttons)
    app.recordings_tree.bind("<Configure>", app._schedule_transcript_buttons, add="+")
    app.recordings_tree.bind("<B1-Motion>", app._schedule_transcript_buttons, add="+")
    app.recordings_tree.bind("<ButtonRelease-1>", app._schedule_transcript_buttons, add="+")
    app.recordings_tree.bind("<<TreeviewSelect>>", app._on_recording_selected)
    app.recordings_tree.bind("<ButtonRelease-1>", app._on_recording_language_click, add="+")
    app.recordings_tree.bind("<Double-1>", app._on_recording_double_click)
    app.recordings_tree.bind("<Button-3>", app._show_recording_menu)
    app.recordings_tree.bind("<Delete>", app._on_recording_delete_key)
    app.recordings_tree.bind("<F2>", app._on_recording_rename_key)

    app.log_box = ttk.LabelFrame(top, text=app._tr("group_log"), padding=6)
    app.log_box.pack(fill=tk.BOTH, expand=False, pady=(6, 0))
    app.log_context_menu = tk.Menu(app, tearoff=False)
    app.log_context_menu.add_command(label=app._tr("copy_log_selection"), command=app._copy_log_selection)
    app.log_context_menu.add_command(label=app._tr("copy_log"), command=app._copy_log_all)
    app.log_context_menu.add_command(label=app._tr("select_all"), command=app._select_log_all)
    app.log_text = ScrolledText(app.log_box, height=6, wrap=tk.WORD, state=tk.DISABLED,
                                takefocus=True, exportselection=False)
    app.log_text.pack(fill=tk.BOTH, expand=True)
    app.log_text.bind("<Control-c>", app._copy_log_selection)
    app.log_text.bind("<Control-C>", app._copy_log_selection)
    app.log_text.bind("<Control-a>", app._select_log_all)
    app.log_text.bind("<Control-A>", app._select_log_all)
    app.log_text.bind("<<Copy>>", app._copy_log_selection)
    app.log_text.bind("<Button-3>", app._show_log_menu)
    _install_settings_tooltips(app)


def _install_settings_tooltips(app) -> None:
    app._tooltips = [
        HoverTooltip(app.mic_combo, app.mic_combo.get),
        HoverTooltip(app.output_combo, app.output_combo.get),
        HoverTooltip(app.monitor_toggle_button, lambda: app._tr(
            "monitor_pause" if app.idle_monitoring_enabled else "monitor_resume")),
    ]
    tooltip_targets: list[tuple[str, tuple[tk.Widget, ...]]] = [
        ("tooltip_auto_transcribe", (app.auto_transcribe_check,)),
        ("tooltip_speaker_mic", (app.self_label_label, app.self_label_entry)),
        ("tooltip_speaker_desktop", (app.other_label_label, app.other_label_entry)),
        ("tooltip_library", (app.library_label, app.library_combo)),
        ("tooltip_model", (app.model_label, app.model_combo)),
        ("tooltip_device", (app.device_label, app.device_combo)),
        ("tooltip_compute", (app.compute_label, app.compute_type_combo)),
        ("tooltip_vad_filter", (app.vad_filter_check,)),
        ("tooltip_include_timestamps", (app.include_timestamps_check,)),
        ("tooltip_transcribe_mix_track", (app.transcribe_mix_track_check,)),
        ("tooltip_beam", (app.beam_label, app.beam_spinbox)),
        ("tooltip_transcription_mode", (app.transcription_mode_label, app.transcription_mode_combo)),
        ("tooltip_network_url", (app.network_url_label, app.network_url_entry)),
    ]
    for translation_key, widgets in tooltip_targets:
        for widget in widgets:
            app._tooltips.append(
                HoverTooltip(widget, lambda key=translation_key: app._tr(key))
            )


def apply_localization(app, refresh_data: bool = False) -> None:
    app.controls_box.configure(text=app._tr("group_recording"))
    app.open_queue_button.configure(text=app._tr("btn_open_file_queue"))
    app.mic_label.configure(text=app._tr("label_microphone"))
    app.ui_language_label.configure(text=app._tr("label_ui_language"))
    app.pending_short_name_label.configure(text=app._tr("label_next_short_name"))
    app.transcribe_box.configure(text=app._tr("group_transcription"))
    app.server_box.configure(text=app._tr("group_server"))
    app.auto_transcribe_check.configure(text=app._tr("auto_transcribe_after_record"))
    app.self_label_label.configure(text=app._tr("label_speaker_mic"))
    app.other_label_label.configure(text=app._tr("label_speaker_desktop"))
    app.include_timestamps_check.configure(text=app._tr("include_timestamps"))
    app.transcribe_mix_track_check.configure(text=app._tr("transcribe_mix_track"))
    app.library_label.configure(text=app._tr("label_library"))
    app.auto_select_model_check.configure(text=app._tr("auto_select_model"))
    app.device_label.configure(text=app._tr("label_device"))
    app.model_label.configure(text=app._tr("label_model"))
    app.beam_label.configure(text=app._tr("label_beam"))
    app.compute_label.configure(text=app._tr("label_compute"))
    app.vad_filter_check.configure(text=app._tr("vad_filter"))
    app.transcription_mode_label.configure(text=app._tr("label_transcription_mode"))
    app.network_url_label.configure(text=app._tr("label_network_url"))
    app.network_port_label.configure(text=app._tr("server_port"))
    if hasattr(app, "server_controls"):
        app.server_controls.render()
    app.cancel_transcribe_button.configure(text=app._tr("cancel"))
    app.recordings_box.configure(text=app._tr("group_recordings"))
    app.transcribe_selected_button.configure(text=app._tr("btn_queue_selected"))
    app.queue_untranscribed_button.configure(text=app._tr("btn_queue_untranscribed"))
    app.refresh_recordings_button.configure(text=app._tr("btn_refresh_list"))
    app.open_folder_button.configure(text=app._tr("btn_open_folder"))
    app.delete_selected_button.configure(text=app._tr("btn_delete_selected"))
    app.trim_selected_button.configure(text=app._tr("btn_trim"))
    app.choose_recordings_directory_button.configure(text=app._tr("btn_recordings_directory"))
    app.recordings_tree.heading("session", text=app._tr("col_session"))
    app.recordings_tree.heading("short_name", text=app._tr("col_short_name"))
    app.recordings_tree.heading("language", text=app._tr("col_language"))
    app.recordings_tree.heading("duration", text=app._tr("col_duration"))
    app.recordings_tree.heading("audio", text=app._tr("col_audio"))
    app.recordings_tree.heading("txt", text=app._tr("col_txt"))
    app.recordings_tree.heading("queue", text=app._tr("col_queue"))
    app.log_box.configure(text=app._tr("group_log"))
    app.log_context_menu.entryconfigure(0, label=app._tr("copy_log_selection"))
    app.log_context_menu.entryconfigure(1, label=app._tr("copy_log"))
    app.log_context_menu.entryconfigure(2, label=app._tr("select_all"))
    app._set_record_button_style(is_recording=app.recorder is not None)
    app._update_status_line()
    app._on_recording_selected()
    if refresh_data:
        app._refresh_microphones()
        app._refresh_recordings()


def set_record_button_style(app, is_recording: bool) -> None:
    if is_recording:
        app.record_button.configure(
            text=app._tr("record_stop"),
            bg="#b23b3b",
            activebackground="#8c2f2f",
        )
        return
    app.record_button.configure(
        text=app._tr("record_start"),
        bg="#1f8b4c",
        activebackground="#176a38",
    )


def set_recording_ui_state(app, is_recording: bool) -> None:
    app._set_record_button_style(is_recording)
    app._sync_monitor_toggle(is_recording)
    app.record_button.configure(state=tk.NORMAL)
    app.mic_combo.configure(state="readonly")
    app.ui_language_combo.configure(state=tk.DISABLED if is_recording else "readonly")
    app.refresh_mic_button.configure(state=tk.NORMAL)
    app._on_recording_selected()


def set_transcription_ui_state(app, is_running: bool) -> None:
    sessions = app._selected_sessions()
    can_queue_any = any(app._session_audio_ready(session) for session in sessions)
    app.transcribe_selected_button.configure(state=tk.NORMAL if can_queue_any else tk.DISABLED)
    app.queue_untranscribed_button.configure(state=tk.NORMAL)
    app.self_label_entry.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.other_label_entry.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.auto_transcribe_check.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.auto_select_model_check.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.library_combo.configure(state=tk.DISABLED if is_running else "readonly")
    app.device_combo.configure(state=tk.DISABLED if is_running else "readonly")
    app.model_combo.configure(state=tk.DISABLED if is_running else "readonly")
    app.beam_spinbox.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.vad_filter_check.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.compute_type_combo.configure(state=tk.DISABLED if is_running else "readonly")
    app.include_timestamps_check.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.transcribe_mix_track_check.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.transcription_mode_combo.configure(state=tk.DISABLED if is_running else "readonly")
    app.network_url_entry.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.network_port_entry.configure(state=tk.DISABLED if is_running else tk.NORMAL)
    app.cancel_transcribe_button.configure(state=tk.NORMAL if is_running else tk.DISABLED)
    selected_sessions = app._selected_sessions()
    app.refresh_recordings_button.configure(state=tk.NORMAL)
    app.open_folder_button.configure(state=tk.NORMAL if len(selected_sessions) == 1 else tk.DISABLED)
    app.delete_selected_button.configure(
        state=tk.DISABLED if is_running or app.transcription_queue or not selected_sessions else tk.NORMAL
    )
    app.choose_recordings_directory_button.configure(
        state=tk.DISABLED if is_running or app.recorder is not None else tk.NORMAL
    )
    if not is_running:
        app._sync_transcription_settings_ui()
    app._on_recording_selected()


def update_status_line(app) -> None:
    app.status_label.configure(
        text=app.status_text,
        style="ErrorStatus.TLabel" if getattr(app, "status_is_error", False) else "TLabel",
    )
    app.mic_label.configure(text=f"Mic ({len(app.microphones)}):")
    app.output_label.configure(text=f"Out ({len(app.speakers)}):")

