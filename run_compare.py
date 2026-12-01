import io
import runpy
import sys
import traceback


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    report, options = sys.argv[1], sys.argv[2:]
    argv = sys.argv
    sys.argv = ["compare.py"] + options
    with io.open(report, "w", encoding="utf-8-sig", buffering=1) as file:
        sys.stdout = file
        sys.stderr = file
        try:
            runpy.run_path("compare.py", run_name="__main__")
        except Exception:
            traceback.print_exc(file=file)
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    sys.argv = argv
    print(f"Готово, отчёт записан в {report}")


if __name__ == "__main__":
    main()
