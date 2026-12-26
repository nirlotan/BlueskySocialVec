"""Exceptions raised by the library."""


class SocialVecError(Exception):
    """Base class for all errors raised here."""


class InvalidAccountError(SocialVecError, ValueError):
    """The value given is neither a handle nor a DID."""


class AccountNotFoundError(SocialVecError, KeyError):
    """The account has no embedding in the loaded model."""

    def __str__(self) -> str:
        # KeyError wraps its message in quotes; show it like a normal error.
        return str(self.args[0]) if self.args else ""


class ModelNotFoundError(SocialVecError, FileNotFoundError):
    """There is no such trained model."""
