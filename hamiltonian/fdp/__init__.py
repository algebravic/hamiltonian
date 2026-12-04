"""fdp: a specification language for frontier dynamic programs.

See doc/frontier_dsl_design.md (design) and grammar.md (concrete syntax).

    from hamiltonian.fdp import parse_file, count
    spec = parse_file("hamiltonian/fdp/specs/ham_paths.fdp")
    value, stats = count(spec.problem("ham_paths"), adj)
"""
from .ir import SpecFile, Problem
from .parser import FdpError, parse, parse_file
from .pretty import pretty
from .interp import Engine, count, bfs_order, frontier_widths
from . import api, oracles

SPEC_DIR = __import__("pathlib").Path(__file__).with_name("specs")

__all__ = ["SpecFile", "Problem", "FdpError", "parse", "parse_file", "pretty",
           "Engine", "count", "bfs_order", "frontier_widths", "api", "oracles", "SPEC_DIR"]
