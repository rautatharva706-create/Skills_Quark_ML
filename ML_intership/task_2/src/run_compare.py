"""Runner that tries scikit-learn models first, and falls back to a NumPy-only baseline.

In some Windows environments, SciPy/Sklearn native DLLs may be blocked by Application Control.
This runner keeps the assignment executable.
"""

from __future__ import annotations


def main() -> None:
    try:
        # Attempt the full scikit-learn version
        import sys, os
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
        from task_2.src.train_and_compare import train_and_evaluate


        train_and_evaluate()
        return
    except Exception as e:
        print("Scikit-learn training path failed; falling back to NumPy-only baseline.")
        print("Error:", repr(e))

    from task_2.src.compare_models_numpy_only import main as numpy_main

    numpy_main()


if __name__ == "__main__":
    main()

