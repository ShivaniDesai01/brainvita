from pathlib import Path
import pandas as pd

def check(ok,msg):
    if not ok: raise ValueError(msg)
r=Path('results')
m=pd.read_csv(r/'dataset_reconstruction/final_dataset_manifest.csv',dtype=str,keep_default_na=False)
v=m.loc[m.new_split.eq('Validation'),['destination_path','class','group_id']].copy()
p=pd.read_csv(r/'corrective_audit/combined_matched.csv',usecols=['path','class'],dtype=str,keep_default_na=False)
v['path']=v.destination_path.str.replace('\\','/',regex=False).str.extract(r'(?:^|/)(Validation/[^/]+/[^/]+)$',expand=False)
for x in (v,p):
    check(len(x)==977 and x.path.notna().all() and x.path.is_unique,'Unexpected count, path format or duplicates')
    check(x.path.str.split('/').str[1].eq(x['class']).all(),'Path class mismatch')
check(v.group_id.str.strip().ne('').all(),'Empty group ID')
check(not m.loc[m.new_split.ne('Validation'),'group_id'].isin(v.group_id).any(),'Group crosses splits')
check(v.groupby('group_id')['class'].nunique().eq(1).all(),'Mixed class group')
x=p.merge(v[['path','class','group_id']],on=['path','class'],how='outer',indicator=True,validate='one_to_one')
check(x._merge.eq('both').all(),'Unmatched paths or labels')
s=x.groupby('class').group_id.agg(['size','nunique'])
print(s)
check(s.T.to_dict('list')=={'glioma':[253,253],'meningioma':[213,213],'notumor':[249,140],'pituitary':[262,257]},'Unexpected totals')
print('Group size -> number of groups')
print(x.groupby('group_id').size().value_counts().sort_index())
out=r/'corrective_audit/validation_groups.csv'
x[['path','class','group_id']].sort_values('path').to_csv(out,index=False,mode='x')
print('PASS: 977 images, 863 groups.',out)
