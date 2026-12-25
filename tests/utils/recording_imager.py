"""A registered imager whose method records its calls, for the tests of the
graph nodes and applications that call it."""

from astroviper.processing_functions.imaging.imager_registry import IMAGERS


def record_imager_method(monkeypatch, name, method, record, replacement=None):
    """Register under ``name`` a subclass of its imager whose ``method`` first
    calls ``record`` with the method's arguments, then ``replacement`` or the
    imager's own method.

    An imager's attributes cannot be reassigned, and the nodes look the imager
    up by its registry name at each call, so the subclass takes the imager's
    place in the registry for the test.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Restores the registry after the test.
    name : str
        Registry name of the imager (a key of
        :data:`~astroviper.processing_functions.imaging.imager_registry.IMAGERS`).
    method : str
        The method to record.
    record : callable
        Called with the method's arguments before the method runs.
    replacement : callable, optional
        Run instead of the imager's own method.
    """
    imager = IMAGERS[name]
    run = replacement or getattr(imager, method)

    def recorded(*args, **kwargs):
        record(*args, **kwargs)
        return run(*args, **kwargs)

    recording = type(
        f"Recording{imager.__name__}", (imager,), {method: staticmethod(recorded)}
    )
    monkeypatch.setitem(IMAGERS, name, recording)
