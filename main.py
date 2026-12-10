from argparse import ArgumentParser


def main() -> None:
    parser = ArgumentParser(description="Dialog to TXT")
    parser.add_argument("--queue", action="store_true", help="open the transcription queue")
    if parser.parse_args().queue:
        from dialog_txt.queue_app import main as queue_main

        queue_main()
    else:
        from dialog_txt.ui import App

        App().mainloop()


if __name__ == "__main__":
    main()
