"""ML pipeline: trains, tunes and calibrates models on trade data and turns them into an expected-value score.

Public entry points (see ml/README.md):
  * ``ml.api``     Training Studio-facing API (section 9.3 of the brief)
  * ``ml.ranker``  engine-facing API (section 9.2): ``ModelSet``, ``MLRanker``
  * ``python -m ml.train | ml.check | ml.score | ml.synthetic``
"""
__version__ = "1.0.0"
