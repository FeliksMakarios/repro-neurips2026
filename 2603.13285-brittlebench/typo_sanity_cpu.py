"""CPU sanity check of the authors' typo perturbation (no model needed).

Run with the Brittlebench source on sys.path:
    python typo_sanity_cpu.py /path/to/Brittlebench
Shows (1) the same seed gives the same perturbed text, (2) how heavy the default setting is.
"""
import random
import sys

sys.path.insert(0, sys.argv[1] + "/src")
from brittlebench.perturbations.typo_perturbation import TypoPerturbation  # noqa: E402

p = TypoPerturbation()  # default settings, as in the paper (aug_word_p=0.5, aug_char_p=0.5)
q = "Which of the following is the body cavity that contains the pituitary gland?"
for seed in (0, 0, 1):
    random.seed(seed)
    print(f"seed={seed} | {p.apply(q)}")
random.seed(0)
n = changed = 0
texts = ["The quick brown fox jumps over the lazy dog near the river bank.",
         "A ball is thrown vertically upward with an initial velocity of 20 m/s.",
         "Which statement best describes the function of the mitochondria in a cell?"] * 30
for s in texts:
    a, b = s.split(), p.apply(s).split()
    n += len(a)
    changed += sum(x != y for x, y in zip(a, b))
print(f"fraction of whitespace tokens changed: {changed / n:.2f}")
