| arm | dim | lr | T | seeds | dev mean | test mean | test sd | test per seed | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| poin | 16 | 3 | 0.05 | 3 | 0.1560 | 0.1204 | 0.0039 | 0.1211 / 0.1240 / 0.1162 | best epoch at the 30-epoch cap |
| eucl_sq | 16 | 3 | 0.1 | 3 | 0.1180 | 0.0900 | 0.0003 | 0.0897 / 0.0903 / 0.0901 | lr at grid edge; 3/6 grid runs missing or failed |
| eucl_lin | 16 | 3 | 0.1 | 3 | 0.1210 | 0.0905 | 0.0008 | 0.0909 / 0.0896 / 0.0911 | lr at grid edge; best epoch at the 30-epoch cap |
| poin | 64 | 3 | 0.05 | 3 | 0.2098 | 0.1648 | 0.0007 | 0.1654 / 0.1647 / 0.1642 | best epoch at the 30-epoch cap |
| eucl_sq | 64 | 3 | 0.1 | 3 | 0.1967 | 0.1506 | 0.0008 | 0.1514 / 0.1498 / 0.1507 | lr at grid edge; 3/6 grid runs missing or failed; best epoch at the 30-epoch cap |
| eucl_lin | 64 | 3 | 0.05 | 3 | 0.2045 | 0.1569 | 0.0003 | 0.1570 / 0.1571 / 0.1565 | lr at grid edge; best epoch at the 30-epoch cap |
