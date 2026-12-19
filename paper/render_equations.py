from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT_DIR = Path(__file__).resolve().parent / "equations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EQUATIONS = [
    r"$c_k=\frac{1}{|S_k|}\sum_{(x_i,y_i)\in S_k}f_{\phi}(x_i)$",
    r"$p_{\phi}(y=k\mid x)=\frac{\exp[-d(f_{\phi}(x),c_k)]}{\sum_j\exp[-d(f_{\phi}(x),c_j)]}$",
    r"$u(x)=-\frac{\sum_{k=1}^{N}p_k(x)\ln p_k(x)}{\ln N}$",
    r"$\bar{p}(y\mid x)=\frac{1}{M+1}\sum_{m=0}^{M}p_{\phi}(y\mid T_m(x)),\quad M=4$",
    r"$C=1+rM$",
]

WIDTHS = [7.0, 9.5, 7.2, 9.2, 4.2]


def main():
    for number, (formula, width) in enumerate(zip(EQUATIONS, WIDTHS), start=1):
        fig = plt.figure(figsize=(width, 0.72), dpi=300)
        fig.patch.set_alpha(0)
        fig.text(0.50, 0.51, formula, ha="center", va="center", fontsize=18, color="black")
        fig.text(0.985, 0.51, f"({number})", ha="right", va="center", fontsize=12,
                 family="Times New Roman", color="black")
        target = OUTPUT_DIR / f"equation_{number}.png"
        fig.savefig(target, dpi=300, transparent=True, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)
        print(target)


if __name__ == "__main__":
    main()
