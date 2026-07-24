import importlib.util


def test_training_data_package_is_discoverable():
    data_spec = importlib.util.find_spec("tiny_vad.data")
    synthetic_spec = importlib.util.find_spec("tiny_vad.data.synthetic")

    assert data_spec is not None
    assert synthetic_spec is not None
