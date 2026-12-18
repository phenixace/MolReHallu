"""Render Fig. 6 from the public attribution summaries. Run from the repository root."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path.cwd() / "figures"))
import nature_figures as nf

R,F,C,E='Chem-R','Chem-R-Faithful','ChemDFM-R','ether-0'
MODELS=[R,F,C,E]
SHORT={R:R,F:'Chem-RF',C:C,E:E}
C_SMILES='#3E6DA0'
PAL={R:C_SMILES,F:'#3B4E86',C:'#5B9B79',E:'#8A8E99'}
CMAP=LinearSegmentedColormap.from_list('cool_seq',['#F3F3F1','#CAD3DA','#8FA3B8','#546B8C','#2C3E5C'])
INK='#172c40'
GREY='#555f6b'
FG='#727982'


def check_strips(r, data):
    traces = pd.read_csv(r/'fig6a_traces.csv', keep_default_na=False, float_precision="round_trip")
    for (m, task, uid), strip in data.groupby(["model", "task", "id"]):
        trace = traces[(traces.model == m) & (traces.task == task) & (traces.id == uid)]
        np.testing.assert_allclose(trace.sal_norm, trace.sal / trace.sal.sum(), atol=0, rtol=1e-12)
        visible = trace[trace.token_index.isin(strip.token_index)]
        assert visible.token_index.tolist() == strip.token_index.tolist()
        assert visible.region_text.tolist() == strip.region_text.tolist()
        np.testing.assert_allclose(visible.sal_norm, strip.sal_norm, atol=0, rtol=1e-12)
        val = strip.sal_norm.to_numpy()
        np.testing.assert_allclose(strip.strip_value, (val - val.min()) / np.ptp(val), atol=1e-14)
        if m == E and uid == "uspto_test_76":
            with gzip.open('data/responses/ether-0/retrosynthesis/output.json.gz', 'rt') as f:
                product = next(x['question'] for x in json.load(f) if x['id'] == uid)
            assert ''.join(strip.region_text).count(product) == 2
            assert strip.token_index.tolist() == list(range(340, 485))
            print("Record 76 contains two complete copies of the input product.")


def title(ax, letter, text, y=1.115, x=-0.05):
    ax.text(x,y,letter,transform=ax.transAxes,fontsize=8,fontweight='bold',ha='left',va='baseline')
    ax.text(x+.056,y,text,transform=ax.transAxes,fontsize=7,fontweight='bold',ha='left',va='baseline')
def axes(fig, box, y=''):
    ax=fig.add_axes(box)
    ax.set_ylabel(y,fontsize=6)
    ax.tick_params(labelsize=5.9)
    return ax

def fig6(r,out):
    data=pd.read_csv(r/'fig6a_windows.csv', keep_default_na=False, float_precision='round_trip')
    check_strips(r, data)
    fig=plt.figure(figsize=(nf.COL2,nf.COL2*.710))
    fig.text(.012,.968,'a',fontsize=8,fontweight='bold')
    fig.text(.039,.968,'Answer saliency in retrosynthesis traces',fontsize=7,fontweight='bold')
    fig.legend(handles=[Rectangle((0,0),1,1,color=C_SMILES), Line2D([],[],color=FG,lw=1.3)],
               labels=['SMILES','FG term'],fontsize=5.8,ncol=2,handlelength=1.4,loc='upper right',
               bbox_to_anchor=(.994,.992),borderpad=0,columnspacing=1.7)
    cases=[(F,1,'Both precursors are correct. The wording leaves the reacting oxygen ambiguous.'),
           (C,31,'The model writes –CHO to –OH. The predicted precursor retains the carbon as –CH$_2$OH.'),
           (E,76,'The SMILES repeat the product. The text links its aldehyde to the alcohol in the precursor.')]
    for i,(m,u,caption) in enumerate(cases):
        y=.898-i*.149
        sub=data[(data.model==m)&(data.id==f'uspto_test_{u}')].sort_values('token_index')
        cats=sub['cat'].to_numpy()
        values=sub['strip_value'].to_numpy(float)
        n=len(cats)
        assert n>0 and np.isfinite(values).all()
        fig.text(.023,y,f'{SHORT[m]}  ·  USPTO {u}',fontsize=6.1,color=INK,fontweight='bold')
        fig.text(.20,y,caption,fontsize=6.05)
        ax=fig.add_axes([.024,y-.104,.958,.09])
        for k,(v,cat) in enumerate(zip(values,cats)):
            ax.add_patch(Rectangle((k,0),1.006,1,color=CMAP(v),lw=0))
            if cat=='SMILES_frag':
                ax.add_patch(Rectangle((k,-.36),1.01,.25,color=C_SMILES,lw=0))
            if cat=='FG_word':
                ax.plot([k+.5]*2,[1.12,1.40],lw=1,color=FG,solid_capstyle='butt')
        ax.set(xlim=(0,n),ylim=(-.39,1.43))
        ax.set_axis_off()
    cax=fig.add_axes([.684,.471,.20,.016])
    cax.imshow(np.linspace(0,1,128)[None,:],cmap=CMAP,aspect='auto')
    cax.set_axis_off()
    fig.text(.672,.47,'Lower saliency',ha='right',fontsize=5.6)
    fig.text(.895,.47,'Higher',fontsize=5.6)
    b=axes(fig,[.088,.106,.39,.285],'Saliency enrichment')
    title(b,'b','Saliency by token type',x=-.18)
    grad=pd.read_csv(r/'fig6b_gradient.csv').query('stratum=="all"')
    types=['SMILES_frag','FG_word','position_digit']
    for i,m in enumerate(MODELS):
        z=grad[grad.model==m].set_index('token_type').loc[types,'enrichment']
        bars=b.bar(np.arange(3)+(i-1.5)*.196,z,.19,color=PAL[m],label=SHORT[m])
        b.bar_label(bars,fmt='%.1f',fontsize=5.2,padding=1.2, bbox=dict(facecolor='white',edgecolor='none',pad=.34))
    b.axhline(1,lw=.55,ls='--',color=GREY,zorder=.4)
    b.set_xticks(range(3),['SMILES','FG term','Other digits'])
    b.set_ylim(0,grad.loc[grad.token_type.isin(types),'enrichment'].max()*1.27)
    b.legend(fontsize=5.6,loc='upper right',handlelength=1.1)
    c=axes(fig,[.594,.106,.38,.285],'Mean attention per token ($\\times10^{-3}$)')
    title(c,'c','Attention within the same traces',x=-.18)
    att=pd.read_csv(r/'fig6c_paired.csv').set_index('model').loc[MODELS]
    for dx,col,color,lab in [(-.18,'attn_smiles',C_SMILES,'SMILES'),(.18,'attn_fg',FG,'FG term')]:
        z=1000*att[col]
        bars=c.bar(np.arange(4)+dx,z,.35,color=color,label=lab)
        c.bar_label(bars,fmt='%.2f',fontsize=5.1,padding=1.5)
    c.set_ylim(0,1000*att[['attn_smiles','attn_fg']].max().max()*1.43)
    c.set_xticks(range(4),[f'{SHORT[m]}\n({int(att.loc[m,"n_both"]):,})' for m in MODELS],fontsize=5.7)
    c.legend(loc='upper right',ncol=2,fontsize=5.6,handlelength=1.1)
    nf.save(fig,out/'fig_scratchpad')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revised', type=Path, default=Path(__file__).resolve().parent / 'revised')
    parser.add_argument('--out', type=Path, default=Path('fig6_output'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig6(args.revised, args.out)
