"""Social embeddings of popular Bluesky accounts, learned from who follows whom."""
from .exceptions import (AccountNotFoundError, InvalidAccountError, ModelNotFoundError,
                         SocialVecError)
from .socialvec import SocialVec

__version__ = "0.1.0"
__all__ = ["SocialVec", "SocialVecError", "AccountNotFoundError", "InvalidAccountError",
           "ModelNotFoundError"]
