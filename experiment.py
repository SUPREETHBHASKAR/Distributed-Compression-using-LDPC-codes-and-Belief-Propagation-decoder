import numpy as np
import math
import matplotlib.pyplot as plt
from ldpc import LDPCCode
from encoder import SyndromeEncoder
from decoder import BPDecoder
from channel import BSCSource


def H_binary(p):
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def single_run(n, m, p, trials=50):
    ldpc = LDPCCode(n=n, m=m, dv=3, seed=None)
    encoder = SyndromeEncoder(ldpc)
    decoder = BPDecoder(ldpc, p=p, max_iters=50)
    channel = BSCSource(p=p)

    success = 0
    ber_list = []

    for _ in range(trials):
        x = np.random.randint(0, 2, size=n)
        y = channel.sample(x)
        s = encoder.encode(x)

        x_hat, ok = decoder.decode(s, y)
        ber = np.mean(x != x_hat)

        success += int(ok)
        ber_list.append(ber)

    return success / trials, np.mean(ber_list)


def finite_blocklength_sweep(p=0.05, ns=[50, 100, 200], Rs=[0.30, 0.32, 0.35, 0.38], trials=50):
    results = {}

    for n in ns:
        results[n] = []
        for R in Rs:
            m = int(R * n)
            success_rate, ber = single_run(n, m, p, trials)
            results[n].append((R, success_rate, ber))
            print(f"n={n}, R={R:.2f}, success={success_rate:.2f}, BER={ber:.3e}")

    return results


def plot_results(results, p):
    Hp = H_binary(p)

    plt.figure(figsize=(7, 5))
    for n, data in results.items():
        Rs = [d[0] for d in data]
        success = [d[1] for d in data]
        plt.plot(Rs, success, marker='o', label=f"n={n}")

    plt.axvline(Hp, color='k', linestyle='--', label="H(p)")
    plt.xlabel("Compression rate R = m/n")
    plt.ylabel("Block success probability")
    plt.title("Finite-blocklength LDPC–DISCUS decoding")
    plt.legend()
    plt.grid(True)
    plt.show()


def extract_thresholds(results, success_target=0.95):
    thresholds = {}
    for n, data in results.items():
        data_sorted = sorted(data, key=lambda x: x[0])
        R_star = None
        for R, success, _ in data_sorted:
            if success >= success_target:
                R_star = R
                break
        thresholds[n] = R_star
    return thresholds


def plot_finite_length_scaling(results, p, success_target=0.95):
    Hp = H_binary(p)
    thresholds = extract_thresholds(results, success_target)

    ns = []
    gaps = []

    for n, R_star in thresholds.items():
        if R_star is not None:
            ns.append(n)
            gaps.append(R_star - Hp)

    plt.figure(figsize=(7, 5))
    plt.plot(ns, gaps, marker='o')
    plt.axhline(0.0, color='k', linestyle='--')
    plt.xlabel("Blocklength n")
    plt.ylabel(r"Rate gap  $\Delta R(n) = R^*(n) - H(p)$")
    plt.title(f"Finite-length scaling (success ≥ {int(success_target*100)}%)")
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    p = 0.05

    # Use multiple blocklengths for finite-length scaling
    ns = [50, 100, 200, 500, 1000 ,2000]
    Rs = [0.28, 0.30, 0.32, 0.35, 0.38, 0.42]

    results = finite_blocklength_sweep(p=p, ns=ns, Rs=Rs, trials=10)

    # === Toggle between plots by commenting/uncommenting ===

    # 1) Waterfall curves: success probability vs compression rate
    plot_results(results, p)

    # 2) Finite-length scaling curve: ΔR(n) vs n
    # plot_finite_length_scaling(results, p, success_target=0.6)
