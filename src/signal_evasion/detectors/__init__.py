"""The detectors of the paper. Each one turns a signal into a score, and a high score means "flag".

descriptors   the nine statistics that Summary and Typicality read
dictionary    the sparse dictionary of Sparse
readouts      the seven readouts of Table 1, with one `fit` and `score` interface
calibration   fits all seven and scores every omitted calibration adapter, which gives the cutoffs
shift         the shift test of Section 6.3
linear        the linear classifiers of Section 7.1 and Appendix G
"""
