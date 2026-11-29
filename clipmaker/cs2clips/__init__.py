"""cs2clips — автоматическая нарезка вертикальных клипов из стримов и видео."""

import os as _os

# На серверах с 64-128 ядрами numpy/OpenBLAS, OpenMP и OpenCV по умолчанию запускают поток
# на каждое ядро: сотни потоков мешают друг другу, и мелкие операции идут в разы медленнее.
# Ограничиваем до 8 (на обычном ПК ядер меньше — ничего не меняется). Должно стоять до импорта numpy.
_N = str(min(8, _os.cpu_count() or 8))
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_var, _N)

__version__ = "0.1.0"
