from pathlib import Path

import numpy as np
import pandas as pd
from estilo import CFG, BASE, DATA, ORANGE, WIDTH, plt, save


def response(x, base_order):
    # Characteristic roots of F'''' + i F = 0. At the base constrain
    # displacement and derivative of order 1 (clamp) or 2 (moment-free).
    roots = np.exp(1j*(-np.pi/8 + np.arange(4)*np.pi/2))
    tip = np.exp(roots*x[-1])
    matrix = np.array([roots**0, roots**base_order, roots**2*tip, roots**3*tip])
    coefficients = np.linalg.solve(matrix, [1, 0, 0, 0])
    return np.exp(np.outer(x, roots)) @ coefficients


def main():
    model = CFG["model_II"]
    directory = BASE / Path(model.get("output", {}).get("directory", "results_model_II_machin_lbm"))
    reference = directory / "machin_reference.csv"
    if not reference.exists():
        reference = DATA / "machin_solution.csv"
    print(f"Reading Machin reference from {reference}")
    data = pd.read_csv(reference)
    x = data.chi.to_numpy()
    sp = CFG["model_I"]["Lambda"]
    wave = (data.F_real + 1j*data.F_imag).to_numpy()
    if len(x) < 2 or not np.allclose(x[[0,-1]], [0, sp]) or not np.all(np.diff(x)>0):
        raise ValueError("Expected increasing s/ell from 0 to the configured sperm number.")
    np.testing.assert_allclose(response(x, 2), wave, atol=1e-7)
    x = np.linspace(0, sp, max(len(x), 1001))
    wave = response(x, 2)
    wave /= wave[0]
    amp = abs(wave)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.05))
    axes[0].plot(x, amp); axes[1].plot(x, np.unwrap(np.angle(wave)), color=ORANGE)
    idx = amp.argmin()
    axes[0].plot(x[idx], amp[idx], "o", ms=3)
    axes[0].annotate(f"Minimum {amp[idx]:.4f}", (x[idx],amp[idx]), xytext=(-58,13),
                     textcoords="offset points", arrowprops={"arrowstyle":"-","lw":.6})
    for ax, title in zip(axes, ["(a)  Relative amplitude","(b)  Unwrapped phase (rad)"]):
        ax.set(xlabel=r"$s/\ell$", xlim=(0,sp)); ax.set_title(title,loc="left",fontsize=9)
    save(fig,1)

    fig,ax = plt.subplots()
    for values,style,label in [(amp,"-","Moment-free base"),(abs(response(x,1)),"--","Translating clamp")]:
        ax.plot(x,values,style,label=label)
        ax.annotate(f"{values[-1]:.5f}",(x[-1],values[-1]),xytext=(-6,5 if style=="--" else -10),
                    textcoords="offset points",ha="right")
    ax.set(xlim=(0,sp),xlabel=r"$s/\ell$",ylabel=r"$A(s)/A(0)$");ax.legend()
    save(fig,2)

    fig,ax = plt.subplots()
    for phase, style in zip([0,.25,.5,.75],["-","--","-.",":"]):
        ax.plot(x/sp, np.real(wave*np.exp(2j*np.pi*phase)),style,label=f"{phase:g}")
    ax.set(xlabel=r"$s/L_f$",ylabel=r"$h/h_0$",xlim=(0,1));ax.legend(title=r"$t/T$",ncols=4)
    save(fig,3)

if __name__ == "__main__":
    main()
