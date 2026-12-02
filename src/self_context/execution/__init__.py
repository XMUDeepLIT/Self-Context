"""Experiment planning, preflight validation, and managed service lifecycles.

Implements the ``self-context doctor`` and ``self-context run`` execution plane:
validating local model/dataset artifacts, spawning isolated gateway and sandbox
processes, and enforcing strict resume/provenance checks across benchmark runs.
"""
