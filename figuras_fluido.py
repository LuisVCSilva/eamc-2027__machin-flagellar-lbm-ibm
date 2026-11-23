from pathlib import Path

import numpy as np
import pandas as pd
from estilo import BLUE, ORANGE, CFG, BASE, OUT, WIDTH, plt, save


def main():
    model = CFG["model_II"]
    directory = BASE / Path(model.get("output", {}).get("directory", "results_model_II_machin_lbm"))
    flag = model["flagellum"]
    period, dt = flag["period"], model["grid"]["dt"]
    stride = model["diagnostics"]["interval"]
    phases = round(period/(dt*stride))
    cycles = int(np.floor(model["grid"]["Nt"]*dt/period))
    if phases < 4 or not np.isclose(phases*dt*stride,period) or cycles < 2:
        raise ValueError("Need two complete cycles and equally spaced phase samples.")
    raw = pd.read_csv(directory/"marker_response.csv")
    data = raw.set_index(["step", "marker"], verify_integrity=True).sort_index()
    required = ["s_over_L", "target_x", "target_y", "fluid_x", "fluid_y"]
    if not np.isfinite(data[required].to_numpy()).all():
        raise ValueError("Nonfinite marker coordinates or velocities.")
    print(f"Reading fluid diagnostics from {directory}")
    markers = np.arange(flag["Nflag"])
    phi = np.arange(phases)/phases
    basis = np.column_stack([np.ones(phases),np.cos(2*np.pi*phi),np.sin(2*np.pi*phi)])
    fig = plt.figure(figsize=(WIDTH, 6.3))
    gs = fig.add_gridspec(4,2)
    axes = [fig.add_subplot(gs[i//2,i%2]) for i in range(6)]
    summary = fig.add_subplot(gs[3,:])
    rows = []
    for cycle in range(1,cycles+1):
        steps = ((cycle-1)*phases + np.arange(phases))*stride
        expected = pd.MultiIndex.from_product([steps, markers], names=data.index.names)
        missing = expected.difference(data.index)
        if len(missing):
            raise ValueError(f"Cycle {cycle} is missing {len(missing)} marker samples.")
        group = data.loc[expected]
        def field(name):
            return group[name].to_numpy().reshape(phases,len(markers))
        s = field("s_over_L")[0]
        ux,uy = field("fluid_x"),field("fluid_y")
        vx,vy = field("target_x"),field("target_y")
        residual2 = (ux-vx)**2 + (uy-vy)**2
        target2 = vx**2 + vy**2
        if target2.sum() == 0:
            raise ValueError("Undefined relative error for a stationary target.")
        global_slip = 100*np.sqrt(residual2.sum()/target2.sum())
        rows.append((cycle,global_slip))
        if cycle < cycles-1:
            continue
        yt = np.linalg.lstsq(basis,vy,rcond=None)[0]
        yf = np.linalg.lstsq(basis,uy,rcond=None)[0]
        fluid = yf[1] - 1j*yf[2]
        target = yt[1] - 1j*yt[2]
        valid = abs(target) > np.finfo(float).eps * abs(target).max()
        transfer = np.full(target.shape, np.nan + 0j)
        np.divide(fluid, target, out=transfer, where=valid)
        energy = target2.sum(axis=0)
        local = 100*np.sqrt(np.divide(residual2.sum(axis=0), energy,
                                      out=np.full_like(energy, np.nan), where=energy > 0))
        for ax,values in zip(axes[:3],[abs(transfer),-np.rad2deg(np.angle(transfer)),local]):
            ax.plot(s,values, "-" if cycle<cycles else "--",label=f"Cycle {cycle}")
        if cycle == cycles:
            target_ratio = target[-1] / target[0]
            fluid_ratio = fluid[-1] / fluid[0]
            print(f"Cycle {cycle}: tip/base harmonic amplitude ratio "
                  f"(target, fluid) = {abs(target_ratio):.6f}, {abs(fluid_ratio):.6f}")
            print(f"Base-to-tip phase difference (fluid minus target, modulo 360 deg): "
                  f"{np.angle(fluid_ratio / target_ratio, deg=True):.3f} deg")
            for ax,position,letter in zip(axes[3:], [0,.5,1],"def"):
                j = np.argmin(abs(s-position))
                # Close the phase portrait using the first sample of the same cycle.
                for values,style,label in [(vy,"-","Target"),(uy,"--","Fluid")]:
                    ax.plot(np.r_[phi,1],1000*np.r_[values[:,j],values[0,j]],style,label=label,
                            marker="o" if label == "Fluid" else None,
                            ms=2.5, mfc="none", markevery=2)
                ax.set(xlim=(0,1),xlabel="Cycle phase",ylabel=r"$10^3 u_y$ (l.u.)")
                ax.set_title(f"({letter})  s/L = {s[j]:.2f}",loc="left",fontsize=9)
    for ax,title,ref in zip(axes[:3],["(a)  Harmonic gain","(b)  Phase lag (deg)","(c)  Local RMS slip (%)"],[1,0,0]):
        ax.axhline(ref,color=".55",lw=.7);ax.set(xlim=(0,1),xlabel=r"$s/L_f$");ax.set_title(title,loc="left",fontsize=9)
    axes[0].legend(fontsize=7);axes[3].legend(fontsize=7,ncols=2)
    stats=pd.DataFrame(rows,columns=["cycle","global_slip_pct"])
    summary.plot(stats.cycle,stats.global_slip_pct,"o-",ms=3)
    summary.set(xticks=stats.cycle,xlabel="Forcing cycle",ylabel="RMS slip (%)")
    summary.set_ylim(bottom=0)
    summary.annotate(f"{stats.global_slip_pct.iloc[-1]:.3f}%",
                     (cycles, stats.global_slip_pct.iloc[-1]), xytext=(-5,-13),
                     ha="right", textcoords="offset points")
    summary.set_title("(g)  Global marker mismatch",loc="left",fontsize=9)
    print(stats.to_string(index=False))
    save(fig,4);stats.to_csv(OUT/"cycle_slip.csv",index=False)

    tip = pd.read_csv(directory/"tip_history.csv")
    omega = 2*np.pi/period
    time = tip.time.to_numpy() / period
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(WIDTH, 3.1))
    panels = [
        ("h_tip", flag["h0"], np.cos(2*np.pi*time), r"$h/h_0$", "(a) Displacement"),
        ("vy_tip", omega*flag["h0"], -np.sin(2*np.pi*time),
         r"$v_y/(\omega h_0)$", "(b) Velocity"),
    ]
    for ax, (column, scale, base, ylabel, title) in zip(axes, panels):
        ax.plot(time, base, color=".53", lw=1, ls="--", label="Imposed base")
        ax.plot(time, tip[column]/scale, color=BLUE, label="Prescribed tip")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=9)
    axes[0].legend(loc="upper right", ncols=2, fontsize=7)
    axes[1].set(xlabel=r"$t/T$", xlim=(0, time.max()))
    save(fig, "5_kinematics")

    d = pd.read_csv(directory/"lbm_history.csv")
    rho0 = model["fluid"]["rho0"]
    t = d.time/period
    low, high = d.rho_min/rho0, d.rho_max/rho0
    fig,ax = plt.subplots()
    t, low, high = (v.to_numpy(dtype=float) for v in (t, low, high))
    ax.fill_between(t,low,high,color=BLUE,alpha=.08)
    ax.plot(t,high,color=ORANGE,label="Spatial maximum")
    ax.plot(t,low,"--",color=BLUE,label="Spatial minimum")
    ax.axhline(1,color=".4",lw=.8)
    for vals,idx in [(low,low.argmin()),(high,high.argmax())]:
        ax.plot(t[idx],vals[idx],"o",color=".15",ms=3)
    ax.set(xlabel=r"$t/T$",ylabel=r"$\rho/\rho_0$",xlim=(0,t.max()))
    ax.ticklabel_format(useOffset=False,axis="y")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,1.25),ncols=2)
    save(fig, "6_density")

if __name__ == "__main__":
    main()
