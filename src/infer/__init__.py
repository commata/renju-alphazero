"""fast8 pre-work (T-014): an inference server for policy / value requests from many games, and the proxies the
engine calls instead of ``RootPolicy`` / ``ValueLeaf`` (docs/h7r/v9/V9-FAST8-PLAN.md).

Nothing here is a runtime step: no runtime identity, no certification. The server's reference mode computes every
request exactly as the in-process callables do (plan 8a); a batched GPU mode is a later, separate step (8b).
"""
