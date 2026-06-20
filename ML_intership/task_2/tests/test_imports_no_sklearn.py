def test_task2_imports_do_not_require_sklearn():
    # This repository environment may block SciPy/Sklearn native DLLs.
    # Ensure the fallback script can be imported.
    import importlib

    m = importlib.import_module("task_2.src.compare_models_numpy_only")
    assert hasattr(m, "main")

