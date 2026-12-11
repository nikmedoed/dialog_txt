# Dialog to TXT

Project codename/package: `dialog-txt`

## English

`Dialog to TXT` is a Python desktop app (Tkinter) for dual-track dialogue recording and Whisper transcription with speaker labels.

## Network Whisper (home GPU)

On the Windows GPU PC, click **Expose** in the main window to start the server.
Its status and listening port appear in the status bar and event log. Click **Stop** to shut
it down. Closing the app also stops a server started by that window. A server
started separately keeps running.

### Windows background launcher

Run `server.cmd` (double-click or from any working directory) to start in the
background using the project's `.venv`. Run `uv sync` once first.

```bat
server.cmd start
server.cmd status
server.cmd restart
server.cmd stop
server.cmd logs
server.cmd install
server.cmd uninstall
```

`install` creates Desktop and Start Menu shortcuts without administrator rights.
`uninstall` removes these shortcuts, retaining the configuration and
running server. Stop/restart interrupts active transcription. This is a background
process, not a Windows service: it does not restart after crashes or run before
sign-in. Jobs are held in memory and do not survive a restart.

First start copies `server.example.json` to `server.json`. Edit host, port or
upload limit there, then restart. Logs and process state live in `.server/`;
`server.log` rotates at 10 MiB with three backups. `stdout.log` and `stderr.log`
capture startup/library diagnostics and are replaced on each start. `logs` follows
the main log until Ctrl+C. Keep the project folder in place after installing
shortcuts. An already running manually launched server must be stopped in its
original console before using this launcher.

The optional network mode keeps recording and the resulting text on the laptop while
running Whisper on another computer in the same LAN. Existing local transcription is
still the default.

On the GPU computer, install/run the app as usual and start the server:

```bat
python whisper_server.py
```

Allow inbound TCP port `8890` in Windows Firewall only for the **Private** network
profile. On the laptop set `Mode` to `network`, enter
the server's computer name or IP address. For a plain address, the app defaults
to HTTP on port 8890. Model, GPU, language, VAD and other
transcription options are taken from the laptop UI and executed by the server.

Health check: `http://HOME-PC-IP:8890/health`. Requests are processed one at a time
to avoid GPU memory contention. Audio is held only in a temporary server directory
and deleted after the response. Plain HTTP is intended for a trusted local network;
use a VPN or HTTPS reverse proxy if traffic crosses an untrusted network. Do not
forward port 8890 from the router to the internet.

The server writes diagnostics to `whisper_server.log` (override with
`--log-file PATH`), including decoding-loop retries and job error tracebacks.
Baseline recognition disables previous-text conditioning. Sustained exact phrase
loops are retried once without a text prompt; remaining loops and silent segments
are rejected. Ordinary brief repetitions are preserved.
Track baselines use 30-second windows with overlap; the mix uses continuous
60-second windows to preserve acoustic dialogue context. Retries use a larger
beam and deterministic decoding and are limited to one attempt per window.

When mix transcription is enabled and `mix.ogg` exists, its recognized words form
the final transcript, including an empty result when no speech is recognized.
Speaker attribution uses individual word timestamps, independent channel words
and physical track activity. Unsupported mix segments are discarded, with timing
tolerance for word alignment. Per-track transcript files retain
their independent recognition instead of being overwritten by the mixed text.
Deduplication requires temporal overlap and ordered word agreement; repeated
utterances at different times and changed negations/numbers are preserved.
`transcription_debug.json` stores options, runtime, per-track activity, timed
channel/mix words and final segments, and is included in network results.
These rules do not paraphrase speakers or invent missing semantic content.

### Qwen3-ASR and GigaAM

**Model by recording language** is enabled by default. English recordings use
Qwen3-ASR 1.7B and Russian recordings use GigaAM v4 RNNT. For recordings marked
`auto` or saved without a language, Faster-Whisper Tiny detects it on the
transcription machine. Other detected or specified languages use Faster-Whisper Turbo.
For automatic language detection in network mode, update both the client and server.

To choose manually, clear **Model by recording language**, choose `local-asr`
under **Library**, then select **Qwen3-ASR 1.7B (en)**,
**GigaAM Multilingual v2 RNNT (ru)**, or **GigaAM v4 RNNT (ru)**. The model
selection sets the recognition language. The engine uses its own long-audio
segmentation. Dialog to TXT keeps per-track transcripts, speaker labels and
optional timestamps. Mix transcription uses segment-level speaker attribution.

Run setup on the transcription machine (the server in network mode). The
recorder and file queue use the same ASR worker and look for compatible
Python packages in the app and uv tool environments. For a new Windows CUDA
installation with Python 3.12 and FFmpeg on PATH, run from the repo root:

```powershell
uv tool install --python 3.12 --constraint .\tools\local-asr\constraints.txt --index https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match .\tools\local-asr
uv tool update-shell
```

Once `local-asr` and `ffmpeg` are on PATH, start the app or restart the server
from that environment. CPU-only installations can omit the CUDA index,
constraints, and index strategy. To initialize the weight caches, transcribe
a sample on the transcription machine. Use `--download` for the first Qwen run.

```powershell
local-asr qwen .\english.wav --download -o .\english.txt
local-asr multilingual .\russian.wav -o .\russian-multilingual.txt
local-asr v4 .\russian.wav -o .\russian-v4.txt
```

### What it does

- Records separate tracks:
  - `mic.ogg` (your microphone)
  - `desktop.ogg` (system audio via loopback)
  - `mix.ogg` (ready-to-listen mixed track)
- Stores each session in `recordings/<timestamp>/`
- Transcribes both tracks with `faster-whisper`, `openai-whisper` (`whisper`), or `local-asr`
- Merges lines into `transcript.txt` with speaker attribution and optional timestamps

Transcript example:

```txt
[00:01:23] [Interlocutor] Hi, can you hear me well?
```

### Requirements

- Python 3.10+
- Windows, macOS, or Linux
- On Windows, microphone capture uses PortAudio (`sounddevice`) and desktop
  loopback uses WASAPI (`soundcard`). Both are installed by `uv sync`/`pip`.
- For desktop/system-audio capture:
  - Windows: works via WASAPI loopback
  - Linux (PulseAudio/PipeWire): works via monitor/loopback sources
  - macOS: requires a virtual loopback input (for example BlackHole/Soundflower/Loopback)
- Optional NVIDIA GPU + CUDA (if unavailable, transcription falls back to CPU)

### Installation

With `uv` (recommended):

```bash
uv sync
```

Or with `pip`:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -e .
```

### Run

```bash
python main.py
```

### Windows app-like install (simulation)

From project root:

```powershell
pwsh -ExecutionPolicy Bypass -File .\win_install.ps1
```

What it sets up:

- Start Menu shortcut (`Dialog to TXT`)
- Desktop shortcut
- Taskbar pinned shortcut copy
- PowerShell command: `dialogtxt`
- Uses project root for writable data by default (`recordings/`, `app_settings.json`)

Remove integration:

```powershell
pwsh -ExecutionPolicy Bypass -File .\win_uninstall.ps1
```

### File transcription queue

Open **File queue** in the recorder or **ASR Queue** in the
Windows Start menu. **К записи** in the queue opens the recorder. Both windows
can stay open while recording or transcription continues. To start the queue
from PowerShell, run `.\dialog_txt.bat --queue`.

When updating an existing installation, run `uv sync --inexact` to add drag
and drop support while keeping optional packages, then run
`pwsh -ExecutionPolicy Bypass -File .\win_install.ps1 -QueueOnly` to add the
queue shortcut.

Drop audio, video, or folders into the queue, or use the file and folder
buttons. Folders are scanned recursively and jobs start automatically.
Choose the model and language before adding files. Auto language chooses
Russian or English from the audio. Transcripts are saved alongside each
source as `.txt`. When a TXT already exists, choose skip, overwrite after
successful recognition, or save a numbered version (the default).

The queue requires `ffmpeg` and `ffprobe` on PATH. For GigaAM and Qwen3-ASR,
the queue checks the app environment and environments reported by
`uv tool dir` for the required Python packages. Qwen3-ASR also needs GigaAM
in the same environment for voice activity detection. The setup above installs
both. Faster-Whisper
uses the app environment. The model, language, and TXT policy carry over
from the pilot in `%LOCALAPPDATA%\DialogTxtQueue`, which also holds worker
logs. After closing the queue, the next launch starts with an empty list.

### Usage

1. Select a microphone.
2. Click `Start recording`.
3. Click `Stop recording`.
4. If auto-transcription is enabled, it starts automatically.
5. Otherwise select a session and click `Transcribe selected recording`.

### Forgotten recordings and trimming

On Windows, locking the current session or putting the computer to sleep stops
audio capture immediately. The app finalizes the recording through its UI event
loop (after resume if Windows has already suspended it). It does not resume the
recording or automatically transcribe it after these events. Start a new recording
for the next meeting. Notification registration failures appear in the event log.

Select one completed recording and click **Trim end…**. Click the overview or
zoomed waveform to move the listening cursor, then click **End here** to set the
cut. The Play/Pause button and **Space** toggle playback regardless of which
control was used last; buttons do not take keyboard focus. Use the ±1/5/30-second
buttons, **Left/Right** (1 second), **Shift+Left/Right** (5 seconds), or
**Ctrl+Left/Right** (30 seconds) to move the cursor. Seeking while playing continues
playback from the new position. A preview plays five seconds before and after the
cut. Moving the cursor does not change the cut until you click **End here**.
Alternatively, enter the duration to retain
(`HH:MM:SS.mmm`, `MM:SS`, or seconds), or the meeting's end time (`HH:MM[:SS]`).
For recordings crossing midnight the clock is resolved to the next day; for
ambiguous times in recordings longer than a day, include `YYYY-MM-DD HH:MM:SS`.

**Trim all tracks** keeps everything from the start up to the selected point in
each existing audio track. Ogg/Vorbis is decoded and re-encoded, so trimming is
not a lossless compressed-file edit. Original audio, metadata, and transcripts
are retained in the session's `_trim_backups/` folder. Old transcripts are removed
from the active session so you can transcribe the trimmed recording again.
**Undo last trim** restores the previous files exactly, including the transcript;
successive trims can be undone in reverse order. Backups consume additional disk
space. Trimming is available when recording and the transcription queue are idle.

### Settings

File: `app_settings.json` (project root by default)

Main options:

- `last_microphone`
- `speaker_self`, `speaker_other`
- `auto_transcribe_after_record`
- `recordings_directory` (optional custom recordings folder, including a local OneDrive folder)
- `transcription_library` (`faster-whisper` by default, or `whisper`)
- `whisper_model`:
  - model lists are backend-specific and are replaced when the transcription
    library is changed; a model exposed by one backend is not assumed to work in another
  - for installed `faster-whisper`: all aliases accepted by that backend, including
    `tiny(.en)`, `base(.en)`, `small(.en)`, `medium(.en)`, `large-v1/v2/v3`,
    `large-v3-turbo`/`turbo`, and Distil-Whisper variants
  - for OpenAI `whisper`: the list returned by the installed library's
    `whisper.available_models()` (with a built-in fallback list if it is not installed yet)
- `whisper_device` (`auto`, `cpu`, `gpu`)
- `whisper_language` (`ru`, `en`, `auto`, etc.; `auto` is detected once per session, then fixed for all utterances)
- `whisper_beam_size` (1..10)
- `whisper_vad_filter` (`true/false`, enables stricter low-energy post-filtering; base speech-interval gating is always on)
- `whisper_compute_type` (`auto` recommended; or an explicit CTranslate2 type such
  as `int8`, `float16`, or `float32`; applies to `faster-whisper`)
- `include_timestamps` (`true/false`, default `false`)

### Data layout

Each session is stored in its own folder:

```txt
recordings/
  2026-02-23_13-31-38/
    mic.ogg
    desktop.ogg
    mix.ogg
    transcript.txt
    meta.json
```

`meta.json` stores timestamps, devices, duration, and speaker labels.

### Limitations

- Transcription on CPU is noticeably slower than on CUDA GPU.
- On macOS, system-audio capture requires an external virtual loopback device.
- On Linux, desktop capture depends on available monitor sources in PulseAudio/PipeWire.

### Troubleshooting

- No microphones listed: click `Refresh` and verify input devices in OS settings.
- Windows microphone opens in other apps but not here: run `uv sync` to install
  the `sounddevice` capture backend. Older builds used SoundCard for microphones;
  that backend rejects some mono USB/Bluetooth devices whose Windows mix format
  is plain PCM instead of `WAVE_FORMAT_EXTENSIBLE`.
- Desktop capture error on macOS: install/select a virtual loopback input (BlackHole/Soundflower/Loopback).
- Desktop capture error on Linux: check that monitor sources are exposed by PulseAudio/PipeWire.
- Missing selected transcription library: the app will offer one-click install via `pip`.
- Transcription error: if CUDA is unavailable, use `compute_type=int8` for CPU mode.
- `openai-whisper` on NVIDIA GPU requires a CUDA-enabled PyTorch build. `faster-whisper` may still see CUDA while `whisper` fails if `torch` was installed as CPU-only. On Windows, repair the environment with:

```powershell
uv pip install --python .\.venv\Scripts\python.exe --upgrade openai-whisper
uv pip install --python .\.venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 --upgrade --reinstall torch
```

---

## Русский

`Dialog to TXT` — desktop-приложение на Python (Tkinter) для записи диалога в 2 дорожки и получения текстовой расшифровки через Whisper с разметкой спикеров.

### Сетевой Whisper на домашней видеокарте

На компьютере с GPU нажмите **Расшарить** в основном окне приложения.
Статус и порт сервера появятся под журналом и в самом журнале. Для выключения нажмите
**Остановить**. При закрытии приложения сервер, запущенный из этого окна,
остановится. Сервер, запущенный отдельно, продолжит работать.

В Windows теперь достаточно дважды нажать **server.cmd**: сервер запустится
в фоне, консоль держать открытой не нужно. Сначала один раз выполните `uv sync`.
`server.cmd install` добавляет ярлыки на рабочий стол и в меню «Пуск».
Права администратора не нужны.

Команды: `server.cmd status`, `server.cmd stop`, `server.cmd restart`,
`server.cmd logs`. Настройки адреса, порта и лимита загрузки — в `server.json`
(создаётся при первом запуске), журналы — в `.server/`. После изменения настроек
нужен restart. Остановка прерывает текущую расшифровку. Это фоновый процесс:
автоматического восстановления после падения и запуска до входа в Windows нет.
`server.cmd uninstall` убирает ярлыки и автозапуск, сохраняя настройки;
для остановки сервера отдельно выполните `server.cmd stop`.

Локальная транскрибация остаётся режимом по умолчанию. Для обработки на другом
компьютере домашней сети запустите в корне проекта:

```bat
python whisper_server.py
```

В брандмауэре Windows разрешите входящий TCP-порт 8890 только для частного профиля.
На рабочем ноутбуке выберите режим `network`, укажите
имя или IP домашнего компьютера. По умолчанию используется HTTP и порт 8890.
Аудио временно передаётся
домашнему компьютеру, обрабатывается по одному заданию на GPU и удаляется там после
ответа; итоговые TXT сохраняются рядом с записью на ноутбуке. Не пробрасывайте этот
HTTP-порт в интернет; вне доверенной локальной сети используйте VPN или HTTPS-прокси.

### Qwen3-ASR и GigaAM

По умолчанию включена «Модель по языку записи». Для `en` приложение выбирает
Qwen3-ASR 1.7B, для `ru` — GigaAM v4 RNNT. Если язык записи `auto` или не
задан, Faster-Whisper Tiny определяет его по звуку на компьютере, который
выполняет распознавание. Для остальных языков используется Faster-Whisper Turbo.
Для определения языка в сетевом режиме обновите клиент и сервер.

Для ручного выбора снимите галочку «Модель по языку записи».
В поле «Библиотека» выберите `local-asr`, затем модель
**Qwen3-ASR 1.7B (en)**, **GigaAM Multilingual v2 RNNT (ru)** или
**GigaAM v4 RNNT (ru)**. Язык задаётся выбором модели.
Движок сам делит длинную запись на фрагменты. Приложение сохраняет расшифровки
дорожек, подписи спикеров и опциональные таймкоды. Для микса спикер определяется
на уровне сегмента.

`local-asr` и `ffmpeg` должны быть в PATH компьютера, который выполняет
распознавание. В режиме `network` это сервер. Готовую установку
`local-asr` можно использовать сразу. Команды установки через `uv tool`
и подготовки весов приведены [выше](#qwen3-asr-and-gigaam).

### Что делает

- Пишет отдельно:
  - `mic.ogg` (ваш микрофон)
  - `desktop.ogg` (звук системы через loopback)
  - `mix.ogg` (готовый микс для быстрого прослушивания)
- Сохраняет сессию в `recordings/<timestamp>/`
- Транскрибирует обе дорожки через `faster-whisper`, `openai-whisper` (`whisper`) или `local-asr`
- Объединяет реплики в `transcript.txt` с подписью спикера и опциональными таймкодами

Пример строки в транскрипте:

```txt
[00:01:23] [Собеседник] Привет, как слышно?
```

### Требования

- Python 3.10+
- Windows, macOS или Linux
- На Windows микрофон записывается через PortAudio (`sounddevice`), а системный
  звук — через WASAPI (`soundcard`). Обе зависимости ставятся через `uv sync`/`pip`.
- Для записи desktop/system audio:
  - Windows: через WASAPI loopback
  - Linux (PulseAudio/PipeWire): через monitor/loopback-источники
  - macOS: требуется virtual loopback-устройство (например BlackHole/Soundflower/Loopback)
- NVIDIA GPU + CUDA не обязателен: без CUDA транскрибация автоматически перейдёт на CPU

### Установка

Через `uv` (рекомендуется):

```bash
uv sync
```

Или через `pip`:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\Activate.ps1  # Windows PowerShell
pip install -e .
```

### Запуск

```bash
python main.py
```

### Windows: режим "как установленное приложение"

Из корня проекта:

```powershell
pwsh -ExecutionPolicy Bypass -File .\win_install.ps1
```

Скрипт создаёт:

- ярлык в Start Menu (`Dialog to TXT`)
- ярлык на рабочем столе
- копию ярлыка в Taskbar pinned
- команду PowerShell: `dialogtxt`
- хранение данных в корне проекта (`recordings/`, `app_settings.json`)

Удаление интеграции:

```powershell
pwsh -ExecutionPolicy Bypass -File .\win_uninstall.ps1
```

### Очередь расшифровки файлов

Откройте **Очередь файлов** в окне записи или **ASR Queue**
в меню «Пуск». Кнопка **К записи** в очереди открывает окно записи. Оба окна
могут оставаться открытыми, пока идёт запись или расшифровка. Из PowerShell
очередь запускается командой `.\dialog_txt.bat --queue`.

При обновлении существующей установки выполните `uv sync --inexact`,
чтобы добавить поддержку перетаскивания и сохранить установленные
дополнительные пакеты. Затем добавьте ярлык очереди командой
`pwsh -ExecutionPolicy Bypass -File .\win_install.ps1 -QueueOnly`.

Перетащите аудио, видео или папки в окно либо воспользуйтесь кнопками
добавления. Очередь просматривает вложенные папки и запускает обработку
автоматически. Перед добавлением выберите модель и язык. В режиме «Авто»
язык определяется по аудио между русским и английским. Расшифровка сохраняется
в `.txt` рядом с исходным файлом. Если TXT уже есть, можно пропустить файл,
перезаписать TXT после успешной расшифровки или сохранить версию с номером
(по умолчанию).

Для очереди нужны `ffmpeg` и `ffprobe` в PATH. Для GigaAM и Qwen3-ASR очередь
ищет нужные пакеты в окружении приложения и в окружениях из `uv tool dir`.
Для Qwen3-ASR в том же окружении нужен GigaAM, который находит участки речи.
Установка по инструкции выше добавляет оба пакета.
Faster-Whisper запускается в окружении приложения. Модель, язык и правило
сохранения TXT подхватываются из настроек пилота в
`%LOCALAPPDATA%\DialogTxtQueue`. Там же хранятся журналы. После закрытия
очереди следующий запуск начинается с пустым списком файлов.

### Как пользоваться

1. Выберите микрофон.
2. Нажмите `Начать запись`.
3. Нажмите `Остановить запись`.
4. Если включена авто-транскрибация, она стартует автоматически.
5. Иначе выберите сессию и нажмите `Транскрибировать выбранную запись`.

### Если забыли остановить запись

В Windows блокировка текущего сеанса или уход компьютера в сон сразу останавливает
захват звука. Приложение завершает сохранение через очередь событий интерфейса
(после пробуждения, если Windows уже приостановила процесс). Запись сама не
возобновляется, автоматическая расшифровка при такой остановке не запускается.
Для следующей встречи начните новую запись. Ошибка подключения системных
уведомлений отображается в журнале событий.

Правый клик по строке записи открывает меню действий. **Дублировать** создаёт
копию записи в отдельной папке рядом с исходной.

Выберите одну завершённую запись и нажмите **Трим**. Клик по пикам всей записи
или увеличенного участка перемещает курсор прослушивания. Нажмите **Начало здесь**,
чтобы срезать до курсора, или **Конец здесь**, чтобы срезать после курсора.
Одна кнопка Пуск/Пауза и **Пробел** переключают воспроизведение
независимо от последнего использованного элемента; кнопки не получают фокус.
Кнопки ±1/5/30 секунд, **←/→** (1 секунда), **Shift+←/→** (5 секунд) и
**Ctrl+←/→** (30 секунд) перемещают курсор. При перемотке во время прослушивания
звук продолжается с новой позиции. Отдельная кнопка проигрывает пять секунд до
и после среза. После выбора стороны точку среза можно уточнить вручную. Для обрезки с конца
укажите длительность, которую нужно оставить, а для обрезки с начала укажите,
сколько удалить (`ЧЧ:ММ:СС.мс`, `ММ:СС` или секунды). Можно также ввести время среза
(`ЧЧ:ММ[:СС]`). Переход через полночь учитывается. Если запись длиннее суток и
время неоднозначно, укажите дату: `ГГГГ-ММ-ДД ЧЧ:ММ:СС`.

**Обрезать все дорожки** удаляет выбранную часть во всех имеющихся
аудиодорожках. Ogg/Vorbis декодируется и кодируется заново: это не обрезка сжатого
файла без потерь. Оригинальные аудио, метаданные и расшифровки сохраняются внутри
записи в `_trim_backups/`. Старый TXT убирается из активной записи, чтобы можно было
расшифровать обрезанную запись заново. **Отменить последнюю обрезку** точно
восстанавливает предыдущие файлы, включая TXT; несколько обрезок можно отменить
в обратном порядке. Резервные копии занимают дополнительное место на диске.
Редактор доступен, когда запись и очередь расшифровки не работают.

### Настройки

Файл: `app_settings.json` (по умолчанию в корне проекта)

Доступные параметры:

- `last_microphone`
- `speaker_self`, `speaker_other`
- `auto_transcribe_after_record`
- `recordings_directory` (необязательная отдельная папка записей, в том числе локальная папка OneDrive)
- `transcription_library` (`faster-whisper` по умолчанию, либо `whisper`)
- `whisper_model`:
  - списки зависят от выбранного backend и полностью заменяются при смене библиотеки;
    наличие модели в одном backend не означает поддержку в другом
  - для установленного `faster-whisper`: все принимаемые им алиасы, включая `tiny(.en)`,
    `base(.en)`, `small(.en)`, `medium(.en)`, `large-v1/v2/v3`,
    `large-v3-turbo`/`turbo` и варианты Distil-Whisper
  - для OpenAI `whisper`: результат `whisper.available_models()` установленной
    библиотеки (до установки используется встроенный резервный список)
- `whisper_device` (`auto`, `cpu`, `gpu`)
- `whisper_language` (`ru`, `en`, `auto` и др.; при `auto` язык определяется один раз на сессию и фиксируется для всех реплик)
- `whisper_beam_size` (1..10)
- `whisper_vad_filter` (`true/false`, включает более строгую фильтрацию низкоэнергетических фрагментов; базовое выделение речевых интервалов работает всегда)
- `whisper_compute_type` (`auto` рекомендуется; либо явный тип CTranslate2,
  например `int8`, `float16` или `float32`; используется для `faster-whisper`)
- `include_timestamps` (`true/false`, по умолчанию `false`)

### Структура данных

Каждая запись хранится в отдельной папке:

```txt
recordings/
  2026-02-23_13-31-38/
    mic.ogg
    desktop.ogg
    mix.ogg
    transcript.txt
    meta.json
```

`meta.json` содержит дату/время, устройства, длительность и подписи спикеров.

### Ограничения

- На CPU транскрибация работает заметно медленнее, чем на CUDA GPU.
- На macOS запись системного звука требует внешнее virtual loopback-устройство.
- На Linux desktop-захват зависит от monitor-источников PulseAudio/PipeWire.

### Диагностика

- Нет микрофона в списке: нажмите `Обновить`, проверьте системные устройства ввода.
- Микрофон работает в других приложениях, но не здесь (Windows): выполните
  `uv sync`, чтобы установить backend `sounddevice`. Старые версии приложения
  писали микрофон через SoundCard; он не открывает некоторые моно USB/Bluetooth-
  устройства с обычным PCM-форматом Windows вместо `WAVE_FORMAT_EXTENSIBLE`.
- Ошибка desktop-захвата на macOS: установите/выберите virtual loopback-вход (BlackHole/Soundflower/Loopback).
- Ошибка desktop-захвата на Linux: проверьте, что PulseAudio/PipeWire публикует monitor-источники.
- Выбранная библиотека транскрибации не установлена: приложение предложит доустановить её через `pip`.
- Ошибка транскрибации: если CUDA недоступна, используйте `compute_type=int8` для CPU-режима.
- Для `openai-whisper` на NVIDIA GPU нужна CUDA-сборка PyTorch. `faster-whisper` может видеть CUDA, а `whisper` при этом будет падать, если `torch` установлен как CPU-only. На Windows окружение чинится так:

```powershell
uv pip install --python .\.venv\Scripts\python.exe --upgrade openai-whisper
uv pip install --python .\.venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 --upgrade --reinstall torch
```
