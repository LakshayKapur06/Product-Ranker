"""Start here to follow ``python -m product_ranker``.

Python runs this file when you type that command in a terminal. The actual
command handling lives in cli.py: open its main() function next.
"""

from .cli import main

# First main() runs the chosen command. It returns a status number.
# SystemExit sends that number back to the terminal: 0 means success; a nonzero
# number means an error. Normal package imports do not run this file.
raise SystemExit(main())
