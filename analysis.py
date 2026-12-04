"""P04 - AI-assisted breast-mass triage: model comparison + cost-based decision threshold."""
import sys, os, re, numpy as np, pandas as pd, duckdb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt, plotly.graph_objects as go
from kit import theme, dash, xl, readme
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, roc_curve
HERE=os.path.dirname(os.path.abspath(__file__)); SRC="Wisconsin Diagnostic Breast Cancer dataset (scikit-learn); 569 biopsy samples, 30 image features"
COST_FN,COST_FP=50,1
b=load_breast_cancer(); X=pd.DataFrame(b.data,columns=b.feature_names); y=(b.target==0).astype(int)  # 1 = malignant
cv=StratifiedKFold(5,shuffle=True,random_state=0)
models={"Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),"Gradient boosting":HistGradientBoostingClassifier(random_state=0)}
P={k:cross_val_predict(m,X,y,cv=cv,method='predict_proba')[:,1] for k,m in models.items()}
auc={k:roc_auc_score(y,p) for k,p in P.items()}; print(auc)
best=max(auc,key=auc.get); p=P[best]
ths=np.round(np.arange(0.02,0.99,0.01),2)
def costs(t): f=p>=t; return COST_FN*((y==1)&~f).sum()+COST_FP*((y==0)&f).sum()
sweep=pd.DataFrame({'threshold':ths,'missed':[((y==1)&(p<t)).sum() for t in ths],'false_alarms':[((y==0)&(p>=t)).sum() for t in ths]})
sweep['total_cost']=COST_FN*sweep.missed+COST_FP*sweep.false_alarms
T=float(sweep.loc[sweep.total_cost.idxmin(),'threshold']); c_def=int(sweep.loc[sweep.threshold==0.5,'total_cost'].iloc[0]); c_opt=int(sweep.total_cost.min())
all_flag=COST_FP*int((y==0).sum()); none_flag=COST_FN*int(y.sum())
S=pd.DataFrame({'patient_id':np.arange(1,570),'mean_radius':X['mean radius'].round(2),'malignant':y,'prob':p.round(4)})
S['size_tier']=pd.qcut(S.mean_radius,4,labels=['Q1 smallest','Q2','Q3','Q4 largest']).astype(str); S['flagged']=(S.prob>=T).astype(int)
con=duckdb.connect(); con.register('scored',S); tier=con.sql(open(os.path.join(HERE,'queries.sql')).read().split('-- name: outcomes')[0].split('\n',2)[2]).df()
out=con.sql("SELECT sum(CASE WHEN malignant=1 AND flagged=1 THEN 1 ELSE 0 END) caught, sum(CASE WHEN malignant=1 AND flagged=0 THEN 1 ELSE 0 END) missed, sum(CASE WHEN malignant=0 AND flagged=1 THEN 1 ELSE 0 END) false_alarms, sum(CASE WHEN malignant=0 AND flagged=0 THEN 1 ELSE 0 END) correct_clear FROM scored").df().iloc[0]
sens=out.caught/(out.caught+out.missed); spec=out.correct_clear/(out.correct_clear+out.false_alarms)
print(f"best={best} T={T} cost opt {c_opt} vs default {c_def} vs flag-all {all_flag} vs flag-none {none_flag}; sens {sens:.3f} spec {spec:.3f}; {out.to_dict()}")
for n,d in dict(scored=S,threshold_sweep=sweep,tier_summary=tier).items(): d.to_csv(os.path.join(HERE,'data',n+'.csv'),index=False)
# charts
fig,ax=plt.subplots(figsize=(8.5,5))
for (k,pp),c in zip(P.items(),[theme.BLUE,theme.NAVY]): fpr,tpr,_=roc_curve(y,pp); ax.plot(fpr,tpr,color=c,lw=2.4,label=f"{k} (AUC {auc[k]:.3f})")
ax.plot([0,1],[0,1],color=theme.GREY,ls='--',lw=1); ax.set_xlabel("False alarm rate"); ax.set_ylabel("Share of cancers caught"); ax.legend(loc='lower right')
theme.titled(fig,"Both models rank malignant cases almost perfectly; the simple model is as good as the advanced one","Cross-validated ROC curves, 569 samples",SRC); theme.save(fig,os.path.join(HERE,'charts','01_model_comparison.png'))
fig,ax=plt.subplots(figsize=(8.5,4.8)); ax.plot(sweep.threshold,sweep.total_cost,color=theme.BLUE,lw=2.4); ax.axvline(T,color=theme.RED,ls='--'); ax.text(T+.01,ax.get_ylim()[1]*.85,f"Chosen threshold {T:.2f}",color=theme.RED)
ax.set_xlabel("Flag a patient when risk is at least"); ax.set_ylabel("Total cost (false-alarm units)")
theme.titled(fig,f"Choosing the threshold by cost cuts total error cost from {c_def} to {c_opt} units versus the default 0.5","Assumes a missed cancer costs 50x a false alarm (illustrative)",SRC); theme.save(fig,os.path.join(HERE,'charts','02_cost_threshold.png'))
fig,ax=plt.subplots(figsize=(8.5,4.6)); lab=['Cancers caught','Cancers missed','False alarms','Correctly cleared']; vals=[out.caught,out.missed,out.false_alarms,out.correct_clear]
ax.bar(lab,vals,color=[theme.BLUE,theme.RED,theme.AMBER,theme.GREY]); [ax.text(i,v+4,int(v),ha='center') for i,v in enumerate(vals)]; ax.set_ylabel("Patients")
theme.titled(fig,f"At the chosen threshold the model catches {sens:.1%} of cancers and clears {spec:.0%} of healthy cases","Cross-validated outcomes, 569 patients",SRC); theme.save(fig,os.path.join(HERE,'charts','03_outcomes.png'))
fig,ax=plt.subplots(figsize=(8.5,4.6)); ax.bar(tier.size_tier,tier.malignant_pct,color=theme.NAVY); [ax.text(i,v+1,f"{v:.0f}%",ha='center') for i,v in enumerate(tier.malignant_pct)]; ax.set_ylabel("Malignant share of patients (%)")
theme.titled(fig,"Malignancy rises steeply with tumour size, from "+f"{tier.malignant_pct.iloc[0]:.0f}% to {tier.malignant_pct.iloc[-1]:.0f}% across size quartiles","Share of samples malignant, by mean-radius quartile",SRC); theme.save(fig,os.path.join(HERE,'charts','04_size_tiers.png'))
# dashboard
f1=go.Figure(); [f1.add_scatter(x=roc_curve(y,pp)[0],y=roc_curve(y,pp)[1],name=f"{k} ({auc[k]:.3f})") for k,pp in P.items()]
f2=go.Figure(go.Scatter(x=sweep.threshold,y=sweep.total_cost,line=dict(color=theme.BLUE))); f2.update_xaxes(title="Threshold"); f2.update_yaxes(title="Total cost")
f3=go.Figure(go.Bar(x=lab,y=[int(v) for v in vals],marker_color=[theme.BLUE,theme.RED,theme.AMBER,theme.GREY]))
f4=go.Figure(go.Bar(x=tier.size_tier,y=tier.malignant_pct,marker_color=theme.NAVY)); f4.update_yaxes(title="Malignant %")
dash.page(os.path.join(HERE,'dashboard.html'),"AI-Assisted Screening Triage: Catching Cancer at the Lowest Total Cost",f"Cross-validated models separate malignant from benign with AUC {auc[best]:.3f}. A cost-based threshold catches {sens:.1%} of cancers.",
 [("Model AUC",f"{auc[best]:.3f}",best),("Cancers caught",f"{sens:.1%}",f"{int(out.caught)} of {int(out.caught+out.missed)}"),("Healthy cleared",f"{spec:.0%}",f"{int(out.false_alarms)} false alarms"),("Cost vs default threshold",f"{(1-c_opt/c_def):.0%} lower" if c_def>c_opt else "same","illustrative 50:1 cost ratio")],
 [("Model comparison (ROC)",f1,1),("Cost by decision threshold",f2,1),("Outcomes at chosen threshold",f3,1),("Malignancy by tumour size quartile",f4,1)],
 ["Use the model as a second reader that prioritises cases, with clinician review of every flag.","Set the alert threshold from the cost of errors, not the default 0.5.","Validate on an external hospital dataset before any real use.","Start with the simple, explainable model."],SRC)
# excel
n=len(S); r=n+1
xl.build(os.path.join(HERE,'excel','P04_Executive_Dashboard.xlsx'),"AI screening triage","Formula-driven KPIs over 569 scored patients.",
 [("Patients",f"=COUNTA(Data!A2:A{r})","0"),("Malignant cases",f"=SUM(Data!C2:C{r})","0"),("Flagged by model",f"=SUM(Data!F2:F{r})","0"),
  ("Cancers caught",f"=COUNTIFS(Data!C2:C{r},1,Data!F2:F{r},1)","0"),("Sensitivity",f"=COUNTIFS(Data!C2:C{r},1,Data!F2:F{r},1)/SUM(Data!C2:C{r})","0.0%")],
 {"Data":S[['patient_id','mean_radius','malignant','prob','size_tier','flagged']],"Threshold_sweep":sweep,"Tier_summary":tier},
 [dict(table="Threshold_sweep",type="line",cat="threshold",vals=["total_cost"],title="Total cost by threshold",anchor="B10",w=620,h=320),
  dict(table="Tier_summary",type="bar",cat="size_tier",vals=["malignant_pct"],title="Malignant % by size quartile",anchor="J10",w=520,h=320)],
 ["Use as a second reader, not a replacement.","Set the threshold by cost of errors.","Validate externally."],SRC)
xl.pivot_workbook(os.path.join(HERE,'excel','P04_Pivot_Analysis.xlsx'),S[['size_tier','malignant','prob','flagged']],[
  dict(name="Average model risk by size tier",rows=["size_tier"],cols=[],data=[("prob","avg")],row=0,col=0),
  dict(name="Malignant cases by size tier",rows=["size_tier"],cols=[],data=[("malignant","sum")],row=10,col=0),
  dict(name="Patients flagged by size tier",rows=["size_tier"],cols=[],data=[("flagged","sum")],row=20,col=0)])
readme.write(os.path.join(HERE,'README.md'),"AI-assisted screening triage: catching cancer at the lowest total cost",
 f"**A cross-validated model separates malignant from benign samples with AUC {auc[best]:.3f}. Choosing the alert threshold by cost, not the default 0.5, catches {sens:.1%} of cancers ({int(out.caught)} of {int(out.caught+out.missed)}) with {int(out.false_alarms)} false alarms.**",
 [f"**A simple model is enough.** Logistic regression AUC {auc['Logistic regression']:.3f} vs gradient boosting {auc['Gradient boosting']:.3f}.",
  f"**The threshold is a business decision.** Under an illustrative 50:1 miss-to-false-alarm cost, the best threshold is {T:.2f}, cutting total error cost from {c_def} to {c_opt} units versus 0.5. Flagging everyone would cost {all_flag}; flagging no one {none_flag}.",
  f"**Size is a strong signal.** Malignancy goes from {tier.malignant_pct.iloc[0]:.0f}% to {tier.malignant_pct.iloc[-1]:.0f}% across tumour-size quartiles."],
 ["Deploy as a second reader that prioritises cases, with clinician review of every flag.","Set thresholds from the cost of errors.","Validate on external data and check subgroup bias before real use.","Prefer the explainable model."],
 "1. Score all 569 samples with 5-fold cross-validation so every prediction is out-of-sample.\n2. Compare logistic regression and gradient boosting by AUC.\n3. Sweep thresholds and pick the minimum-cost one under an assumed 50:1 cost ratio.\n4. Summarise results with SQL (DuckDB) by size tier (see `ML_EXPLAINED.md`).",
 SRC,[("analysis.py","Pipeline"),("queries.sql","SQL summaries"),("ML_EXPLAINED.md","Plain-English ML guide + interview Q&A"),("dashboard.html","Interactive dashboard"),("charts/","Four charts"),("excel/","Formula dashboard + native PivotTables"),("data/","Outputs")],
 "pip install pandas scikit-learn matplotlib plotly xlsxwriter duckdb\npython analysis.py",
 caveat="Small public research dataset (569 samples); not a clinical tool. The 50:1 cost ratio is an assumption. Real deployment needs external validation and regulatory review.")
print("DONE")
