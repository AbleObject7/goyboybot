"""Phase 0 diagnostic (development only): real vs placebo by distance of the activation close from the zone."""
import numpy as np, pandas as pd
from research.phase0_v1 import ELIGIBLE
f="runs/phase0/dev_2011_2019_liquid/"
def prep(df):
    df=df.copy()
    df["dist_act"]=np.where(df.side=="support",df.activation_close-df.upper,df.lower-df.activation_close)/df.atr_a
    df["inside"]=df.dist_act<=0
    df["y"]=(df.resolution=="reaction").astype(float)
    return df
r=prep(pd.read_parquet(f+"events_real.parquet")); p=prep(pd.read_parquet(f+"events_placebo.parquet"))
print("share activated inside zone (all events): real %.3f placebo %.3f"%(r.inside.mean(),p.inside.mean()))
er,ep=r[r.resolution.isin(ELIGIBLE)],p[p.resolution.isin(ELIGIBLE)]
print("share inside (eligible): real %.3f placebo %.3f"%(er.inside.mean(),ep.inside.mean()))
for nm,b in [("dist_act",[-99,-0.5,-0.25,0,.25,.5,.75]),("width_atr",[0,.5001,.75,1.01])]:
    print("\nraw P(reaction) by",nm)
    gr=er.groupby(pd.cut(er[nm],b),observed=True).y.agg(["mean","size"]); gp=ep.groupby(pd.cut(ep[nm],b),observed=True).y.agg(["mean","size"])
    t=gr.join(gp,lsuffix="_real",rsuffix="_plac"); t["delta_pp"]=100*(t.mean_real-t.mean_plac); print(t.round(3).to_string())
print("\nraw by side x inside")
print(er.groupby(["side","inside"]).y.agg(["mean","size"]).join(ep.groupby(["side","inside"]).y.agg(["mean","size"]),lsuffix="_r",rsuffix="_p").round(3).to_string())
# outside-only delta, stratified by side x dist bucket (weights = real counts)
o_r,o_p=er[~er.inside],ep[~ep.inside]
def strat(a,b,keys):
    ga=a.groupby(keys).y.agg(["mean","size"]); gb=b.groupby(keys).y.mean()
    j=ga.join(gb.rename("pb"),how="inner"); return 100*((j["mean"]-j.pb)*j["size"]).sum()/j["size"].sum()
for d in (o_r,o_p,er,ep): d["db"]=pd.cut(d.dist_act,[-99,-0.5,-0.25,0,.25,.5,.75]); d["wb"]=pd.cut(d.width_atr,[0,.5001,.75,1.01]); d["pb"]=pd.cut(d.pos_in_range,[-.01,.2,.4,.6,.8,1.01])
print("\ndelta stratified side x dist bucket x width x pos (all eligible): %+.2f pp"%strat(er,ep,["side","db","wb","pb"]))
print("delta outside-zone activations only, same strata: %+.2f pp"%strat(o_r,o_p,["side","db","wb","pb"]))
print("delta inside-zone activations only, same strata: %+.2f pp"%strat(er[er.inside],ep[ep.inside],["side","db","wb","pb"]))
# inside: prev close side. what is the price doing? close location vs zone
ins=er[er.inside]; print("\ninside real events: position of close in zone (0=lower,1=upper) by side")
ins_pos=(ins.activation_close-ins.lower)/(ins.upper-ins.lower); print(ins_pos.groupby(ins.side).describe().round(2).to_string())
