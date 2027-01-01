# Configuration replication

This supplementary plan was written after the 3B rank results were
known and while clean timing runs were underway, before any additional
1.5B configuration training. Use seed indices 32 through 39 and the
same clean data, updates and scaling. Test both extreme ranks of the
3B study (4 and 64) at block 15, and joint training at blocks 15 and
20 with rank 16. Each group has eight files. Reuse the eight matching
single-block rank-16 pilot controls. Verify their block 15 matrices.
Use the 1.5B calibration files and fixed Ordered and Sparse threshold
0.5. Report the Union at block 15 and across 15 and 20, discordance by
seed and counts relative to the matched rank-16 controls. Never pool
the eight seeds across settings. Do not use any conditional examples.
