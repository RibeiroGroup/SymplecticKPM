import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Debug cuFINUFFT type-3 plan creation.")
    parser.add_argument("--n-source", type=int, default=16)
    parser.add_argument("--n-target", type=int, default=16)
    parser.add_argument("--n-trans", type=int, default=1)
    parser.add_argument("--eps", type=float, default=1e-9)
    parser.add_argument("--dtype", choices=["complex64", "complex128"], default="complex128")
    return parser.parse_args()


def main():
    args = parse_args()

    import cupy as cp
    import cufinufft

    real_dtype = cp.float32 if args.dtype == "complex64" else cp.float64
    complex_dtype = cp.complex64 if args.dtype == "complex64" else cp.complex128

    print("cupy", cp.__version__)
    print("cufinufft", getattr(cufinufft, "__version__", "unknown"))
    print("device", cp.cuda.runtime.getDevice())
    print(
        "plan args",
        {
            "nufft_type": 3,
            "n_modes_or_dim": 2,
            "n_trans": args.n_trans,
            "eps": args.eps,
            "isign": 1,
            "dtype": args.dtype,
        },
    )

    x = cp.linspace(-1.0, 1.0, args.n_source, dtype=real_dtype)
    y = cp.linspace(-0.5, 0.5, args.n_source, dtype=real_dtype)
    s = cp.linspace(-2.0, 2.0, args.n_target, dtype=real_dtype)
    t = cp.linspace(-1.5, 1.5, args.n_target, dtype=real_dtype)
    values = cp.ones((args.n_trans, args.n_source), dtype=complex_dtype)

    plan = cufinufft.Plan(
        3,
        2,
        n_trans=args.n_trans,
        eps=args.eps,
        isign=1,
        dtype=args.dtype,
    )
    print("created plan")
    plan.setpts(x, y, s=s, t=t)
    print("set points")
    out = plan.execute(values)
    cp.cuda.Stream.null.synchronize()
    print("executed", out.shape, out.dtype)


if __name__ == "__main__":
    main()
