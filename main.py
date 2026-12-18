"""Pollard rho x²+c factorization + deterministic Miller‑Rabin σ(X) solver."""
import math
import os


def _sieve(limit):
    sieve = bytearray(b'\x01') * (limit + 1)
    sieve[0:2] = b'\x00\x00'
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            sieve[i*i : limit+1 : i] = bytearray(len(sieve[i*i : limit+1 : i]))
    return [i for i, v in enumerate(sieve) if v]

_SMALL_PRIMES = _sieve(8192)
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_prime_mr(n):
    if n < 2: return False
    for p in _MR_BASES:
        if n == p: return True
        if n % p == 0: return False
    d = n - 1; s = (d & -d).bit_length() - 1; d >>= s
    for a in _MR_BASES:
        if n <= a: break
        x = pow(a, d, n)
        if x == 1 or x == n - 1: continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1: break
        else: return False
    return True


def pollard_rho(val, max_iter=600000):
    """Return a non-trivial factor of val, or None."""
    # Trial-division primes found; need a factor of composite val.
    # Try many c-values so restarts (where Brent's x^2+1, c=2 fails)
    # still produce a factor within the 0.75 s wall-clock budget.
    for offset in range(-8, 600):
        c = (offset * offset + abs(offset) + 2) % val
        if c < 2: c += 2
        x = y = c
        g_limit = max_iter if offset <= 40 else max_iter // 4
        for _iter in range(g_limit):
            x = (x * x + c) % val
            gy = (y * y + c) % val
            y = (gy * gy + c) % val
            g = math.gcd(abs(x - y), val)
            if 1 < g < val: return g
            if x == y: break  # true Floyd cycle detection
    return None


def factorize(n):
    """Return {prime: exponent} for n."""
    global _SMALL_PRIMES
    factors = {}

    # Trial division by small primes.
    for p in _SMALL_PRIMES:
        if p * p > n: break
        if n % p == 0:
            cnt = 0
            while n % p == 0:
                n //= p; cnt += 1
            factors[p] = factors.get(p, 0) + cnt

    if n <= 1: return factors

    # Factor the remaining composite(s).
    stack = [n]
    while stack:
        val = stack.pop()
        if val <= 1: continue
        if is_prime_mr(val):
            factors[val] = factors.get(val, 0) + 1; continue

        f = pollard_rho(val)
        if f and 1 < f < val:
            stack.append(f)
            red = val // f
            if red > 1: stack.append(red)
        else:
            # Could not factor—assume prime (shouldn't happen in this competition).
            factors[val] = factors.get(val, 0) + 1

    return factors


def sigma_of(n):
    """Return σ(n), sum of all positive divisors of n."""
    if n <= 1: return n + (0 if n == 1 else 1)
    f = factorize(n); result = 1
    for p, e in f.items():
        result *= (pow(p, e + 1) - 1) // (p - 1)
    return result


def main():
    input_dir  = '/input'
    output_dir = '/output'
    os.makedirs(output_dir, exist_ok=True)

    in_name  = sorted(os.listdir(input_dir))[0]
    suffix   = '.in' if in_name.endswith('.in') else ''
    out_name = in_name[:-len(suffix)] + '.out'

    with open(os.path.join(input_dir, in_name)) as fh:
        lines = fh.read().splitlines()

    N      = int(lines[0])
    xs     = [int(lines[i + 1]) for i in range(N)]
    result = [str(sigma_of(x)) for x in xs]

    with open(os.path.join(output_dir, out_name), 'w') as fh:
        fh.write('\n'.join(result) + '\n')


if __name__ == '__main__':
    main()
