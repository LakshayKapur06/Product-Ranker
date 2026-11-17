"""The names another Python program can use to call this project.

Python reads this file when another program uses import product_ranker.
This project puts an existing list of products into a more useful order for a
shopping request. It does not search the whole shop or change a shopping cart.

Start with Candidate (one product), rank (put products in order), and RankResult
(the answer). Their code is in contracts.py. For terminal commands, read
__main__.py and then cli.py.
"""

# The dot in .contracts means "contracts.py in this same package folder".
# Import makes these names available without loading an ML model.
from .contracts import Candidate, RankResult, rank

# This list states which names the package presents as its public interface.
# __version__ below is the code package version, not a trained model version.
__all__ = ["Candidate", "RankResult", "rank"]
__version__ = "0.1.0"
