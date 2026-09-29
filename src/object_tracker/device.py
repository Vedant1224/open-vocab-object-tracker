import logging

log = logging.getLogger(__name__)


def choose_device(requested: str = "auto") -> str:
    if requested == "cpu":
        return "cpu"
    if requested not in {"auto", "mps"}:
        raise ValueError("Device must be auto, mps, or cpu")
    try:
        import torch

        if torch.backends.mps.is_available():
            # Verify a small representative tensor operation, not just availability.
            x = torch.ones((2, 2), device="mps")
            if float((x @ x).sum().cpu()) == 8.0:
                return "mps"
    except Exception as exc:
        log.warning("MPS probe failed (%s); using CPU", exc)
    if requested == "mps":
        log.warning("MPS requested but unavailable; using CPU")
    return "cpu"


def is_mps_failure(exc: Exception) -> bool:
    message = str(exc).lower()
    return any(term in message for term in ("mps", "metal", "placeholder storage", "not implemented for 'mps'"))
