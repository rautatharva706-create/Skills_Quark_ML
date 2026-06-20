"""Runner that tries Scikit-Learn model optimization first, and falls back to a NumPy-only optimization baseline.

In some Windows environments, SciPy/Sklearn native DLLs may be blocked by Application Control.
This runner keeps the optimization assignment executable.
"""

from __future__ import annotations


def main() -> None:
    try:
        import sys, os
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
        from task_3.src.optimize_sklearn import main as sklearn_main

        sklearn_main()
        return
    except Exception as e:
        print("Scikit-learn optimization path failed; falling back to NumPy-only optimization baseline.")
        print("Error:", repr(e))

    from task_3.src.optimize_numpy import main as numpy_main

    numpy_main()


if __name__ == "__main__":
    main()
