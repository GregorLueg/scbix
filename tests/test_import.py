import scbix


def test_version():
    assert scbix.__version__


def test_scanpy_style_api_is_exported():
    assert scbix.tl.scdblfinder.__name__ == "scdblfinder"
    assert scbix.tl.ScdblfinderParams.__name__ == "ScdblfinderParams"
