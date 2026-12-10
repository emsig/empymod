import os

from empymod import transform

# Run the whole test suite with the C-kernel instead of the Numba kernel for
# every DLF Hankel transform (needs `make -C empymod`):
#     EMPYMOD_CKERNEL=1 pytest tests
if os.environ.get('EMPYMOD_CKERNEL'):
    transform.hankel_dlf = transform.hankel_cdlf
