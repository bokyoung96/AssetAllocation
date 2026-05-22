def test_tqdm_is_available_for_training_progress() -> None:
    import tqdm

    assert tqdm.__version__
