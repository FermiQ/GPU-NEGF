#!/usr/bin/env python3
"""
Minimal runnable example for GPU-NEGF kernels.

Demonstrates shapes, device allocation, and kernel launch for both
Gpu_3d_Block_Recursive (parallel over energy) and Gpu_3d_Recursive (single index).

If CUDA is unavailable, the script exits gracefully after printing guidance.
"""
import argparse
import sys
import numpy as np
from numba import cuda


def have_cuda() -> bool:
    try:
        return cuda.is_available()
    except Exception:
        return False


def run_block_recursive(Np: int = 4, Ne: int = 8, N: int = 4):
    from Gpu_3d_Block_Recursive import Gpu_3d_Block_Recursive

    # Shapes follow (Np, Ne, N, N); off-diagonals use Np-1
    rng = np.random.default_rng(0)
    to_c64 = lambda x: x.astype(np.complex64)

    AD = to_c64(rng.standard_normal((Np, Ne, N, N)) + 1j * rng.standard_normal((Np, Ne, N, N)))
    ALD = to_c64(rng.standard_normal((Np - 1, Ne, N, N)) + 1j * rng.standard_normal((Np - 1, Ne, N, N)))
    AUD = to_c64(rng.standard_normal((Np - 1, Ne, N, N)) + 1j * rng.standard_normal((Np - 1, Ne, N, N)))
    Sigin = to_c64(rng.standard_normal((Np, Ne, N, N)) + 1j * rng.standard_normal((Np, Ne, N, N)))
    Sigout = to_c64(rng.standard_normal((Np, Ne, N, N)) + 1j * rng.standard_normal((Np, Ne, N, N)))

    # Device allocations
    AD_d = cuda.to_device(AD)
    # For ALD/AUD in kernels, indexing uses [q, i] with q up to Np-2; allocate as Np for simplicity
    ALD_pad = np.zeros((Np, Ne, N, N), dtype=np.complex64)
    AUD_pad = np.zeros((Np, Ne, N, N), dtype=np.complex64)
    ALD_pad[: Np - 1] = ALD
    AUD_pad[: Np - 1] = AUD
    ALD_d = cuda.to_device(ALD_pad)
    AUD_d = cuda.to_device(AUD_pad)
    Sigin_d = cuda.to_device(Sigin)
    Sigout_d = cuda.to_device(Sigout)

    grL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    gaL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    ginL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    gipL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)

    Grl_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)
    Grd_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Gru_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)

    Gnl_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)
    Gnd_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Gnu_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)

    Al_cr_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Ad_cr_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Au_cr_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)

    Gal_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)
    Gad_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Gau_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)

    threads = min(128, Ne)
    blocks = (Ne + threads - 1) // threads

    print(f"Launching Gpu_3d_Block_Recursive with blocks={blocks}, threads={threads}")
    Gpu_3d_Block_Recursive[blocks, threads](
        AD_d, ALD_d, AUD_d, Sigin_d, Sigout_d,
        gaL_d, grL_d, ginL_d, gipL_d,
        Grl_d, Grd_d, Gru_d,
        Gnd_d, Gnu_d, Gnl_d,
        Al_cr_d, Ad_cr_d, Au_cr_d,
        Gal_d, Gad_d, Gau_d,
    )
    cuda.synchronize()

    # Return a small diagnostic value (sum of magnitudes) to confirm non-trivial output
    Grd = Grd_d.copy_to_host()
    diag_sum = float(np.abs(Grd).sum())
    print(f"Block-Recursive: |Grd| sum = {diag_sum:.3e}")


def run_single_recursive(Np: int = 4, N: int = 4):
    from Gpu_3d_Recursive import Gpu_3d_Recursive

    rng = np.random.default_rng(1)
    to_c64 = lambda x: x.astype(np.complex64)

    # For the single-index kernel, use Ne=1 second dimension and index i=0 internally
    Ne = 1
    AD = to_c64(rng.standard_normal((Np, Ne, N, N)) + 1j * rng.standard_normal((Np, Ne, N, N)))
    ALD = to_c64(rng.standard_normal((Np - 1, Ne, N, N)) + 1j * rng.standard_normal((Np - 1, Ne, N, N)))
    AUD = to_c64(rng.standard_normal((Np - 1, Ne, N, N)) + 1j * rng.standard_normal((Np - 1, Ne, N, N)))
    Sigin = to_c64(rng.standard_normal((Np, Ne, N, N)) + 1j * rng.standard_normal((Np, Ne, N, N)))
    Sigout = to_c64(rng.standard_normal((Np, Ne, N, N)) + 1j * rng.standard_normal((Np, Ne, N, N)))

    # Pad ALD/AUD to Np along first dimension to match kernel's access pattern
    ALD_pad = np.zeros((Np, Ne, N, N), dtype=np.complex64)
    AUD_pad = np.zeros((Np, Ne, N, N), dtype=np.complex64)
    ALD_pad[: Np - 1] = ALD
    AUD_pad[: Np - 1] = AUD

    AD_d = cuda.to_device(AD)
    ALD_d = cuda.to_device(ALD_pad)
    AUD_d = cuda.to_device(AUD_pad)
    Sigin_d = cuda.to_device(Sigin)
    Sigout_d = cuda.to_device(Sigout)

    grL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    gaL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    ginL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    gipL_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)

    Grl_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)
    Grd_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Gru_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)

    Gnl_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)
    Gnd_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Gnu_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)

    Al_cr_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Ad_cr_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Au_cr_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)

    Gal_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)
    Gad_d = cuda.device_array((Np, Ne, N, N), dtype=np.complex64)
    Gau_d = cuda.device_array((Np - 1, Ne, N, N), dtype=np.complex64)

    print("Launching Gpu_3d_Recursive (single index)")
    Gpu_3d_Recursive[1, 1](
        AD_d, ALD_d, AUD_d, Sigin_d, Sigout_d,
        gaL_d, grL_d, ginL_d, gipL_d,
        Grl_d, Grd_d, Gru_d,
        Gnd_d, Gnu_d, Gnl_d,
        Al_cr_d, Ad_cr_d, Au_cr_d,
        Gal_d, Gad_d, Gau_d,
    )
    cuda.synchronize()
    Grd = Grd_d.copy_to_host()
    diag_sum = float(np.abs(Grd).sum())
    print(f"Single-Recursive: |Grd| sum = {diag_sum:.3e}")


def main():
    parser = argparse.ArgumentParser(description="Minimal GPU-NEGF example")
    parser.add_argument("--Np", type=int, default=4, help="Number of layers (>=3 recommended)")
    parser.add_argument("--Ne", type=int, default=8, help="Number of energies for block-recursive")
    parser.add_argument("--N", type=int, default=4, help="Block matrix size (matches kernels' 4x4 locals)")
    parser.add_argument("--single-only", action="store_true", help="Run only the single-index kernel")
    args = parser.parse_args()

    if not have_cuda():
        print("CUDA is not available in this environment.\n"
              "Install NVIDIA drivers and CUDA Toolkit; then run this script on a CUDA-capable GPU.")
        # Exit 0 so CI or environments without GPU can still succeed
        return 0

    if not args.single_only:
        run_block_recursive(Np=args.Np, Ne=args.Ne, N=args.N)
    run_single_recursive(Np=args.Np, N=args.N)
    return 0


if __name__ == "__main__":
    sys.exit(main())
