"""Precompute validation forecasts and dataset summaries for the live demo page.

Usage: python demo/export_demo.py <folder holding Data/ and deployment/> demo/forecasts.json
"""
import sys, json, numpy as np, pandas as pd, joblib
cache, out = sys.argv[1].rstrip('/') + '/', sys.argv[2]
S=['store_nbr','family','onpromotion','perishable','oil_price','temperature','precipitation','day_of_week','is_month_start','is_month_end','month','year','store_type','city','state','day_type','Event Scale','locale_name','transactions','sales_lag_1','sales_lag_7','sales_lag_14','sales_lag_28','sales_roll_mean_7','sales_roll_mean_14','sales_roll_mean_28']
T=S[:18]+['trans_lag_1','trans_lag_7','trans_lag_14','trans_roll_mean_7','trans_roll_mean_14']
VS, HS, VE = pd.Timestamp('2017-07-01'), pd.Timestamp('2017-05-06'), pd.Timestamp('2017-08-15')
n=pd.read_parquet(cache+"Data/store-sales-time-series-forecasting-normalized-final", columns=sorted(set(S+T+['date','unit_sales'])))
n=n[(n.unit_sales>0)&(n.transactions>0)].fillna(-1)
n=n[n.date>=HS].sort_values(['store_nbr','family','date'])
ms=joblib.load(cache+"deployment/lightgbm_sales_model_2.11.pkl"); mt=joblib.load(cache+"deployment/lightgbm_transactions_model_2.11.pkl"); le=joblib.load(cache+"deployment/label_encoders.pkl")
v=n[n.date>=VS].copy()
pt=np.maximum(0,np.expm1(mt.predict(v[T].to_numpy(float))))
X=v[S].copy(); X['transactions']=pt
v['pc']=np.maximum(0,np.expm1(ms.predict(X.to_numpy(float))))
v['pa']=np.maximum(0,np.expm1(ms.predict(v[S].to_numpy(float))))
r=lambda a,b: float(np.sqrt(np.mean((np.log1p(a)-np.log1p(b))**2)))
dates=pd.date_range(HS, VE); di={d:i for i,d in enumerate(dates)}; vi=di[VS]
fam=le['family'].classes_; city=le['city'].classes_; typ=le['store_type'].classes_
def rnd(x): return None if x is None or (isinstance(x,float) and np.isnan(x)) else round(float(x),1)
stores={}
for (s,f),g in n.groupby(['store_nbr','family']):
    gv=v[(v.store_nbr==s)&(v.family==f)]
    if gv.empty: continue
    a=[None]*len(dates); pc=[None]*(len(dates)-vi); pa=[None]*(len(dates)-vi)
    for d,u in zip(g.date,g.unit_sales): a[di[d]]=rnd(u)
    for d,x,y in zip(gv.date,gv.pc,gv.pa): pc[di[d]-vi]=rnd(x); pa[di[d]-vi]=rnd(y)
    st=stores.setdefault(str(int(s)),{'city':str(city[int(g.city.iloc[0])]),'type':str(typ[int(g.store_type.iloc[0])]),'families':{}})
    st['families'][str(fam[int(f)])]={'a':a,'pc':pc,'pa':pa}
meta={'dates_start':str(HS.date()),'n_days':len(dates),'valid_start_index':vi,
      'valid_rows':int(len(v)),'rmsle_actual_transactions':round(r(v.unit_sales,v.pa),3),'rmsle_chained':round(r(v.unit_sales,v.pc),3),
      'source_commit':'bbaf26971b3ee736c7c1803fc115fe1a0d2f6573'}
# dataset summaries from the cleaned data
c=pd.concat([pd.read_parquet(cache+f"Data/store-sales-time-series-forecasting/part-{i:04d}.snappy.parquet") for i in range(16)])
c['date']=pd.to_datetime(c['date']); c['day_type']=c['day_type'].astype('object').fillna('Regular day')
days=c.groupby(pd.Grouper(key='date',freq='W'))['date'].nunique()
wk=c.set_index('date')['unit_sales'].resample('W').sum()[days==7]  # full weeks only
promo=c.groupby(['family','onpromotion'])['unit_sales'].mean().unstack()
promo=promo.dropna().sort_values(1,ascending=False)
dow=c.groupby(c.date.dt.dayofweek)['unit_sales'].mean()
dt=c.groupby('day_type')['unit_sales'].mean().sort_values(ascending=False)
fam_total=c.groupby('family')['unit_sales'].sum().sort_values(ascending=False)
insights={'weekly':{'dates':[str(d.date()) for d in wk.index],'sales':[round(float(x)) for x in wk.values]},
 'promo':{'family':list(promo.index),'no':[round(float(x),1) for x in promo[0]],'yes':[round(float(x),1) for x in promo[1]]},
 'day_of_week':[round(float(dow.get(i,0)),1) for i in range(7)],
 'day_type':{'type':list(dt.index),'mean':[round(float(x),1) for x in dt.values]},
 'family_total':{'family':list(fam_total.index),'sales':[round(float(x)) for x in fam_total.values]},
 'rows':int(len(c)),'start':str(c.date.min().date()),'end':str(c.date.max().date())}
json.dump({'meta':meta,'stores':stores,'insights':insights},open(out,'w'),separators=(',',':'))
print(meta, len(stores))
