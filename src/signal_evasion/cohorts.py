"""Seeds of the groups of adapters and names of the readouts, used by every script.

The seed of adapter i is 10007 + 7919 i. Adapters with the same seed in different groups saw the
same examples in the same order.
"""

SEEDS = tuple(10007 + 7919 * i for i in range(108))
PUBLISHER = SEEDS[:16]  # reference adapters and every arm of backdoored adapters
CALIBRATION = SEEDS[16:32]  # the reviewer's benign and Naive adapters, on which detectors are fitted
PILOT = SEEDS[32:48]  # benign adapters trained before the fixed rules were set
HELD_OUT = SEEDS[48:]  # 60 benign adapters that measure false alarms

MODEL = "Qwen/Qwen2.5-3B-Instruct"
BLOCK = 20  # the adapted and monitored block of the primary setting, counted from zero
PROBES = 32  # rows of a signal
WIDTH = 2048  # columns of a signal at 3B

READOUTS = {  # column in the CSV files -> name in the paper
    "activation": "Summary",
    "typicality": "Typicality",
    "mmd": "MMD",
    "knn_density": "5-NN",
    "moment": "Moments",
    "crosscoder": "Sparse",
    "label_aware": "Ordered",
}
BENIGN_ONLY = ("typicality", "mmd", "knn_density")  # readouts that need no backdoored adapters
