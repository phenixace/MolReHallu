"""Generate the revised Figs. 4 and 5 from the archived data and revision/cohort.csv.

Run at the repository root after reconstructing attribution and paired coverage.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from check_figure_tables import HERE, records, fig4, draft_statistics, MODELS as FIG4_MODELS
import nature_figures as nf

R, F, C, E = 'Chem-R', 'Chem-R-Faithful', 'ChemDFM-R', 'ether-0'
MODELS = [R, F, C, E]
PAL = {R: '#3E6DA0', F: '#3B4E86', C: '#5B9B79', E: '#8A8E99'}
SHORT = {R: R, F: 'Chem-RF', C: C, E: E}
GRAYD = '#4F5866'
GRAYL = '#C7CBD2'
INK = '#172c40'
GREY = '#555f6b'
LIGHT = '#dbe2e7'


def plabel(ax, letter):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-3, 9),
                textcoords="offset points", fontsize=8, fontweight="bold",
                ha="left", va="bottom", annotation_clip=False)


def title4(ax, text):
    ax.set_title(text, fontsize=7, fontweight="bold", pad=4)


def plot4(data, out):
    ap = pd.read_csv(HERE / 'fig4a/revised.csv').pivot(index='model', columns='operation', values='plotted')
    matched = pd.read_csv(HERE / 'fig6/revised/fig4c_matched.csv').set_index("model")
    ap = ap.reindex(FIG4_MODELS)
    ap['matched_ratio_input_over_cot'] = matched['clean_correct_matched_ratio_input_over_cot']
    stats = fig4(data)
    fig = plt.figure(figsize=(nf.COL2, nf.COL2 * 0.82), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1], hspace=0.12, wspace=0.08)

    # (a) teacher-forced Delta log p — lollipop
    axa = fig.add_subplot(gs[0, 0])
    plabel(axa, "a")
    rows = [("Chem-R", "Chem-R"), ("ChemDFM-R", "ChemDFM-R")]
    conds = [("replace group\nin trace", "d_wrong_cot"), ("synonym\ncontrol", "d_syn_cot"),
             ("replace group\nin input", "d_wrong_input")]
    y = np.arange(len(conds))
    for off, (disp, raw) in zip([0.16, -0.16], rows):
        vals = [float(ap.loc[raw, c]) for _, c in conds]
        for v, yy in zip(vals, y + off):
            axa.plot([0, v], [yy, yy], color=PAL[disp], lw=1.0, zorder=1)
        axa.plot(vals, y + off, ls="", marker="o", ms=4, color=PAL[disp], label=disp, zorder=3)
        axa.annotate(f"{vals[2]:.2f}", (vals[2], y[2] + off), xytext=(-3, 0),
                     textcoords="offset points", ha="right", va="center", fontsize=5.0,
                     color=PAL[disp])
    axa.axvline(0, color="0.3", lw=0.6)
    for off, (_, model) in zip([0.16, -0.16], rows):
        for j, (_, key) in enumerate(conds[:2]):
            v = float(ap.loc[model, key])
            axa.annotate(f"{v:+.5f}", (v, y[j]+off), xytext=(6, 0),
                         textcoords="offset points", ha="left", va="center",
                         fontsize=5.0, color=PAL[model])
    axa.set_yticks(y); axa.set_yticklabels([c for c, _ in conds], fontsize=5.6)
    axa.set_xlabel(r"$\Delta\log p$(correct answer)")
    xmin = min(float(ap.loc[m, "d_wrong_input"]) for _, m in rows)
    axa.set_xlim(1.36*xmin, -.46*xmin)
    axa.legend(loc="lower left", fontsize=5.2, handletextpad=0.2, borderpad=0.3)
    title4(axa, "Group substitution in trace and input")

    # (b) Same plotted conditions as before. Use each condition's actual denominator
    # and unrounded rate for its confidence interval.
    axb = fig.add_subplot(gs[0, 1])
    plabel(axb, "b")
    dconds = [("syn_cot", "synonym\n(ctrl)"), ("all_wrong_cot", "FG claims\nin trace"),
              ("swap_cot", "whole trace\nswapped")]
    x = np.arange(len(dconds)); w = 0.36
    for off, (disp, raw) in zip([-w / 2, w / 2], [("Chem-R", "Chem-R"), ("ChemDFM-R", "ChemDFM-R")]):
        vals, errs = [], []
        for cond, _ in dconds:
            result = next(r for r in stats["panel_b"]
                          if r["model"] == raw and r["condition"] == cond)
            vals.append(result["pct"])
            errs.append(result["ci95_pct"][1] - result["pct"])
        axb.bar(x + off, vals, w, yerr=errs, color=PAL[disp], label=disp,
                error_kw=dict(lw=0.6, ecolor="0.3"))
    axb.set_xticks(x); axb.set_xticklabels([l for _, l in dconds], fontsize=5.6)
    axb.set_ylabel("Correct replays that\nbecame incorrect (%)")
    axb.legend(loc="upper left", fontsize=5.2, borderpad=0.3)
    title4(axb, "Group substitution and whole-trace swap")

    # (c) for a functional-group word that appears in BOTH the input and the trace,
    #     what share of the answer's attention lands on each copy?  This reframes the
    #     input/trace ratio as a 100%-split bar.
    axc = fig.add_subplot(gs[1, 0])
    plabel(axc, "c")
    order = [("Chem-R", "Chem-R"), ("Chem-RF", "Chem-R-Faithful"),
             ("ChemDFM-R", "ChemDFM-R")]
    y = np.arange(len(order))[::-1]
    C_IN, C_TR = GRAYD, GRAYL              # input copy (dark), trace copy (light)
    for yy, (disp, raw) in zip(y, order):
        ratio = float(ap.loc[raw, "matched_ratio_input_over_cot"])
        pin = ratio / (ratio + 1) * 100
        axc.barh(yy, pin, color=C_IN, edgecolor="white", linewidth=0.5)
        axc.barh(yy, 100 - pin, left=pin, color=C_TR, edgecolor="white", linewidth=0.5)
        axc.text(pin / 2, yy, f"{pin:.0f}%", ha="center", va="center", color="white",
                 fontsize=5.8, fontweight="bold")
        axc.text(102, yy, f"{ratio:.0f}$\\times$", ha="left", va="center", fontsize=5.2,
                 color="0.35")
    axc.set_xlim(0, 117); axc.set_ylim(-0.6, len(order) - 0.4)
    axc.set_yticks(y); axc.set_yticklabels([d for d, _ in order], fontsize=5.6)
    axc.set_xticks([0, 50, 100])
    axc.set_xlabel("attention on the input (dark)\nvs trace (light) copy, %")
    title4(axc, "Attention to the same FG string")

    # (d) Each connected pair is computed on the SAME originally-correct responses.
    # Translation and S2 are kept separate: the 77.6% input effect is ChemDFM-R/S2.
    axd = fig.add_subplot(gs[1, 1])
    plabel(axd, "d")
    ticks, ticklabels = [], []
    for group, ytop, header in [("translate", 6.5, "Translation"), ("s2", 2.5, "S2")]:
        group_rows = [r for r in stats["panel_d"] if r["task_group"] == group]
        axd.text(0, ytop + 0.75, header, fontsize=6, fontweight="bold", va="center")
        max_p = max(r["mcnemar_p_two_sided"] for r in group_rows)
        ptext = r"all $p<10^{-15}$" if max_p < 1e-15 else f"max paired p = {max_p:.2g}"
        axd.text(89, ytop + 0.75, ptext, fontsize=5.4, ha="right", va="center", color="0.35")
        for i, model in enumerate(FIG4_MODELS):
            result = next(r for r in group_rows if r["model"] == model)
            yy = ytop - i
            color = PAL[model]
            trace_pct, input_pct = result["trace"]["pct"], result["input"]["pct"]
            axd.plot([trace_pct, input_pct], [yy, yy], color="0.75", lw=0.7, zorder=1)
            for condition, filled in [("trace", False), ("input", True)]:
                point = result[condition]
                p = point["pct"]
                lower, upper = point["ci95_pct"]
                axd.errorbar(p, yy, xerr=[[p - lower], [upper - p]], fmt="o",
                             ms=3.7, mfc=color if filled else "white", mec=color,
                             mew=0.8, ecolor=color, elinewidth=0.6, capsize=1.5, zorder=3)
                axd.annotate(f"{p:.1f}%", (p, yy), xytext=(0, 6),
                             textcoords="offset points", ha="center", va="bottom",
                             fontsize=5.1, color=color)
            ticks.append(yy)
            ticklabels.append(f"{SHORT[model]}\n(n={result['n_paired']})")
    axd.axhline(3.65, color="0.88", lw=0.5)
    axd.set_yticks(ticks); axd.set_yticklabels(ticklabels, fontsize=5.5)
    axd.tick_params(axis="y", length=0)
    axd.spines["left"].set_visible(False)
    axd.set_xlim(-2, 90); axd.set_ylim(-0.4, 7.85)
    axd.set_xticks([0, 20, 40, 60, 80])
    axd.set_xlabel("flip-to-wrong on paired samples (%)")
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=GRAYD, ms=3.7,
                      label="Trace FG substitution"),
               Line2D([], [], marker="o", ls="", mfc=GRAYD, mec=GRAYD, ms=3.7,
                      label="Input FG substitution")]
    axd.legend(handles=handles, loc="lower left", ncol=2, fontsize=5.0,
               columnspacing=0.8, handletextpad=0.3, borderpad=0.1)
    title4(axd, "Input versus trace: paired answer flips")
    nf.save(fig,out/'fig4_mechanism')


def title(ax, letter, text, y=1.115, x=-0.05):
    ax.text(x,y,letter,transform=ax.transAxes,fontsize=8,fontweight='bold',ha='left',va='baseline')
    ax.text(x+.056,y,text,transform=ax.transAxes,fontsize=7,fontweight='bold',ha='left',va='baseline')
def axes(fig, box, y=''):
    ax=fig.add_axes(box)
    ax.set_ylabel(y,fontsize=6)
    ax.tick_params(labelsize=5.9)
    return ax

def panel_e(fig, root):
    df=pd.read_csv(root/'fig5e'/'plot.csv')
    intervals=pd.read_csv(root/'fig5e'/'patent_bootstrap.csv').query('classification=="reread"')
    fig.text(.014,.304,'e',fontsize=8,fontweight='bold')
    fig.text(.04,.304,'Retrosynthesis by reference reactant coverage',fontsize=7,fontweight='bold')
    h=[Line2D([],[],marker='o',ms=4,ls='',mfc='white',mec=GREY,label='Substitute FG names'),
       Line2D([],[],marker='o',ms=4,ls='',mfc=GREY,mec=GREY,label='Replace SMILES')]
    fig.legend(handles=h,bbox_to_anchor=(.982,.329),loc='upper right',fontsize=5.9,ncol=2,
               handletextpad=.3,handlelength=1.1,columnspacing=1.45,borderaxespad=0)
    for i,m in enumerate([R,F]):
        ax=axes(fig,[.203+.493*i,.079,.284,.172])
        a=df[df.model==m].set_index('stratum')
        b=intervals[intervals.model==m].set_index('stratum')
        ylabels=[]
        for y,(key,txt) in zip([2,1,0],[('single_span','All in one span'),('distributed','Across spans only'),('incomplete','Some undetected')]):
            n=int(a.loc[key,'n'])
            ylabels.append(f'{txt}  ({n:,})')
            x1,x2=a.loc[key,'fg_pct'],a.loc[key,'draft_pct']
            assert np.isclose(x1,b.loc[key,'fg_pct']) and np.isclose(x2,b.loc[key,'draft_pct'])
            ax.plot([x1,x2],[y,y],lw=.65,color='#b3c2d0')
            for x,cond,fill in [(x1,'fg','white'),(x2,'draft',PAL[m])]:
                lo,hi=[b.loc[key,f'{cond}_pct_cluster_{k}'] for k in ['lo','hi']]
                ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=PAL[m],mfc=fill,fmt='o',mew=.8,ms=3.8,
                            lw=.7,capsize=1.6,zorder=4)
                ax.annotate(f'{x:.1f}',(x,y),xytext=(0,5.2 if cond=='draft' else -6.1),
                            textcoords='offset points',ha='center',va='bottom' if cond=='draft' else 'top',
                            fontsize=5.5,color=INK)
        ax.set(xlim=(-2,60),ylim=(-.61,2.6),yticks=[2,1,0],yticklabels=ylabels,xticks=[0,15,30,45,60])
        ax.tick_params(axis='y',length=0,pad=4,labelsize=5.9)
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.38,color=LIGHT)
        ax.spines['left'].set_visible(False)
        ax.set_xlabel('Correct answers that became incorrect (%)',fontsize=5.9)
        ax.set_title(SHORT[m],loc='left',color=PAL[m],fontsize=6.5,fontweight='bold',pad=2)

def plot5(data,out):
    root = HERE
    r = HERE / 'fig6/revised'
    DATA = pd.DataFrame([dict(model=m, coverage_pct_of_correct=100*drafted/total,
                              all_wrong_flip_pct=edits['all_wrong_cot']['pct'],
                              mask_draft_flip_pct=edits['mask_draft']['pct'],
                              corrupt_draft_flip_pct=edits['corrupt_draft']['pct'],
                              swap_flip_pct=edits['swap_cot']['pct'])
                         for m,total,drafted,edits,_ in draft_statistics(data)]).set_index('model')
    fig=plt.figure(figsize=(nf.COL2,nf.COL2*.766))
    a=axes(fig,[.093,.742,.393,.193],'Correct answers that\nbecame incorrect (%)')
    title(a,'a','Effect of editing the trace',x=-.19)
    cl=['all_wrong_flip_pct','mask_draft_flip_pct','corrupt_draft_flip_pct','swap_flip_pct']
    for delta,m in [(-.19,R),(.19,F)]:
        h=a.bar(np.arange(4)+delta,DATA.loc[m,cl],.38,label=SHORT[m],color=PAL[m])
        a.bar_label(h,fmt='%.1f',padding=1.7,fontsize=5.3)
    a.set_xticks(range(4),['Substitute\nFG names','Mask\ndraft','Replace\ndraft','Swap\ntrace'])
    a.set_ylim(0,69)
    a.legend(loc='upper left',fontsize=5.8,handlelength=1.0)
    b=axes(fig,[.596,.742,.368,.193],'Correct replays with\na detected draft (%)')
    title(b,'b','SMILES drafts in correct replays',x=-.19)
    vals=DATA.loc[MODELS[:3],'coverage_pct_of_correct']
    bars=b.bar(range(3),vals,.58,color=[PAL[m] for m in MODELS[:3]])
    b.bar_label(bars,fmt='%.1f',fontsize=5.8,padding=1.7)
    b.set_xticks(range(3),[SHORT[m] for m in MODELS[:3]])
    b.set_ylim(0,100)
    c=axes(fig,[.093,.433,.393,.179],'Incorrect after draft\nreplacement (%)')
    title(c,'c','Draft replacement and saliency',x=-.19)
    enrich=pd.read_csv(r/'fig6b_gradient.csv').query('stratum=="all" and token_type=="SMILES_frag"').set_index('model')
    x=enrich.loc[MODELS[:3],'enrichment'].to_numpy(float)
    spread=max(np.ptp(x),.5)
    c.set_xlim(max(0,x.min()-.19*spread),x.max()+.32*spread)
    c.set_ylim(0,41)
    for j,m in enumerate(MODELS[:3]):
        y=DATA.loc[m,'corrupt_draft_flip_pct']
        c.scatter(x[j],y,color=PAL[m],s=21)
        side=-1 if x[j]>x.mean() else 1
        c.annotate(SHORT[m],(x[j],y),xytext=(side*5,2),va='center',
                   ha='right' if side<0 else 'left',fontsize=5.8,color=INK,textcoords='offset points')
    c.set_xlabel('SMILES saliency enrichment',fontsize=6)
    d=axes(fig,[.596,.433,.368,.179],'Traces matching the\nanswer in one span (%)')
    title(d,'d','A single span can match the answer',x=-.19)
    cp=pd.read_csv(r/'fig5d_copy.csv').set_index('model')
    y=100*cp.loc[MODELS[:3],'draft_copy']
    bars=d.bar(range(3),y,.58,color=[PAL[m] for m in MODELS[:3]])
    d.bar_label(bars,fmt='%.1f',fontsize=5.8,padding=1.7)
    d.set_xticks(range(3),[SHORT[m] for m in MODELS[:3]])
    d.set_ylim(0,max(y)*1.25)
    panel_e(fig,root)
    nf.save(fig,out/'fig_draft')



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('figures45_output'))
    args = parser.parse_args()
    data = records()
    plot4(data,args.out)
    plot5(data,args.out)
