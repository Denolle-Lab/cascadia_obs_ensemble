"""seismo-agents tool layer: deterministic, tested tools that the agents call.

Command-line form: python -m seismo_agents.<module> <command> [options].
Every command prints one JSON object to stdout. Exit code 0: ran and passed (or produced output);
2: ran and the check failed; 1: could not run (status "error").
"""
__version__ = "1.0.0rc1"
