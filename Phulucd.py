
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             roc_auc_score, roc_curve, auc)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

root = Path(__file__).resolve().parent
folder = root / 'Ket_qua'
folder.mkdir(exist_ok=True)
raw = pd.read_excel(root / 'Khao_sat.xlsx', sheet_name='Câu trả lời biểu mẫu 1')
Q = [f'Q{i:02d}' for i in range(1,37)]
assert raw.shape == (500,38) and not raw.isna().any().any()
assert raw.iloc[:,1].str.contains('đồng ý tự nguyện').all()
assert list(raw.columns[2:].str[:3]) == Q
df = raw.iloc[:,2:].copy()
df.columns = Q
df.index = pd.RangeIndex(1,501,name='ID')
for q,limit in zip(Q,[2,3,3,2,4]+[4]*31):
    if q in Q[:5]:
        df[q] = pd.to_numeric(df[q].str.extract(r'^(\d+)\s*-')[0])
    assert df[q].isin(range(limit+1)).all(), q
df = df.astype(int)
X = df[Q[6:]].copy()
rev = Q[12:24]+Q[30:]
X[rev] = 4-X[rev]
G = pd.DataFrame({f'G{i+1}':X.iloc[:,6*i:6*i+6].mean(axis=1) for i in range(5)})
S = X.sum(axis=1)/30
y = pd.Series(np.select([S<1.33,S<2.67],[0,1],2),index=X.index)
names = ['Thấp','Trung bình','Cao']
groups = X.groupby(list(X.columns),sort=False).ngroup()
# Tìm phần chia đúng kích thước và hạn ngạch lớp, không xét dự đoán.
def partitions(x,t,seed):
    cv = StratifiedGroupKFold(5,shuffle=True,random_state=seed)
    return [(x.index[i],x.index[j]) for i,j in cv.split(x,t,groups.loc[x.index])]
quota = np.rint(np.bincount(y)/5).astype(int)
train,test = next((a,b) for a,b in partitions(X,y,42)
                  if np.array_equal(np.bincount(y[b]),quota))
folds = partitions(X.loc[train],y[train],42)
assert not set(groups[train]) & set(groups[test])
data = df.join(G).assign(S=S,Nhan=y,Nhom_X=groups,Trung_36=df.duplicated(keep=False),
                          Tap='Huấn luyện',Fold=0)
data.loc[test,'Tap']='Kiểm thử'
for i,(a,b) in enumerate(folds,1):
    assert not set(groups[a]) & set(groups[b])
    data.loc[b,'Fold']=i
print(pd.crosstab(data.Fold,y))
def rf():
    return RandomForestClassifier(n_estimators=300,min_samples_split=5,
        max_features='sqrt',class_weight='balanced',random_state=42)
def dt():
    return DecisionTreeClassifier(class_weight='balanced',random_state=42)
def rank(model):
    return X.columns[np.argsort(-model.feature_importances_,kind='stable')]
def subset(order,k):
    return X.columns[X.columns.isin(order[:k])]
scores = []
for a,b in folds:
    row = {}
    forest = rf().fit(X.loc[a],y[a])
    for k in range(5,31,5):
        cols = subset(rank(forest),k)
        m = forest if k==30 else rf().fit(X.loc[a,cols],y[a])
        row[k] = f1_score(y[b],m.predict(X.loc[b,cols]),average='macro')
    pred = dt().fit(X.loc[a],y[a]).predict(X.loc[b])
    row['DT'] = f1_score(y[b],pred,average='macro')
    scores.append(row)
cv = pd.DataFrame(scores,index=range(1,6))
best = cv.iloc[:,:6].mean().idxmax()
print(cv,cv.mean(),cv.std(),best)
forest = rf().fit(X.loc[train],y[train])
tree = dt().fit(X.loc[train],y[train])
sample = X.loc[train].sample(100,random_state=42)
sv = shap.TreeExplainer(forest)(sample).values
importance = pd.DataFrame({'Gini':forest.feature_importances_,
    'SHAP':np.abs(sv).mean(axis=(0,2))},index=X.columns)
print(importance.sort_values('Gini',ascending=False),importance.corr('spearman'))
models = {'RF':(forest,X.columns),'DT':(tree,X.columns)}
if best<30:
    cols = subset(rank(forest),best)
    models['RF_k'] = (rf().fit(X.loc[train,cols],y[train]),cols)
paired = pd.DataFrame({'Nhan':y[test]})
tables = {'Phieu':data,'Quy_doi':X,'CV':cv,'Xep_hang':importance,
          'SHAP_ID':sample,'Cau_hoi':pd.DataFrame({'Câu hỏi':raw.columns[2:]},index=Q)}
for name,(model,cols) in models.items():
    prob = model.predict_proba(X.loc[test,cols])
    paired[name] = model.predict(X.loc[test,cols])
    report = classification_report(y[test],paired[name],target_names=names,
                                    output_dict=True,zero_division=0)
    cm = confusion_matrix(y[test],paired[name])
    tables[name] = pd.DataFrame(report).T
    tables['CM_'+name] = pd.DataFrame(cm,index=names,columns=names)
    tables['P_'+name] = pd.DataFrame(prob,index=test,columns=names)
    print(name,tables[name],cm,roc_auc_score(y[test],prob,multi_class='ovr'))
tables['Du_doan'] = paired
r,d = paired.RF==paired.Nhan,paired.DT==paired.Nhan
b,c = (r&~d).sum(), (~r&d).sum()
p = stats.binomtest(b,b+c).pvalue if b+c else 1
tables['McNemar'] = pd.DataFrame([[(r&d).sum(),b,c,(~r&~d).sum(),p]],
    columns=['Cả hai đúng','Chỉ RF đúng','Chỉ DT đúng','Cả hai sai','p'])
print(tables['McNemar'])
# Thống kê mô tả và kiểm định
def alpha(x):
    k = x.shape[1]
    return k/(k-1)*(1-x.var().sum()/x.sum(axis=1).var())
summary = G.assign(S=S).agg(['mean','std','min','max']).T
summary['Alpha'] = [alpha(X.iloc[:,i:i+6]) for i in range(0,30,6)]+[alpha(X)]
tables['Thong_ke'] = summary
tables['Theo_lop'] = S.groupby(y).describe()
tables['Chi_bao'] = X.agg(['mean','std']).T
print(summary,tables['Theo_lop'],tables['Chi_bao'].sort_values('mean').iloc[[0,1,-2,-1]])
chi = []
for q in Q[:6]:
    ct = pd.crosstab(df[q],y)
    tables[q] = ct
    val,_,dof,expected = stats.chi2_contingency(ct)
    mc = stats.chi2_contingency(ct,correction=False,
        method=stats.MonteCarloMethod(n_resamples=49999,rng=np.random.default_rng(42)))
    chi.append([val,dof,mc.pvalue,np.sqrt(val/(len(X)*min(np.array(ct.shape)-1))),
                (expected<5).sum()])
tables['Lien_he'] = pd.DataFrame(chi,index=Q[:6],columns=['Chi2','df','p_MC','V','E<5'])
tables['Spearman'] = pd.DataFrame([stats.spearmanr(df[q],S) for q in Q[4:6]],
                                 index=Q[4:6],columns=['rho','p'])
print(tables['Lien_he'],tables['Spearman'],tables['Q05'],tables['Q06'])
# Phân tích song song, trục chính và xoay Varimax
R = X.corr('spearman').values
ranks = stats.rankdata(X,axis=0)
eig = np.linalg.eigvalsh(R)[::-1]
rng = np.random.default_rng(42)
null = []
for _ in range(1000):
    z = np.column_stack([rng.permutation(u) for u in ranks.T])
    null.append(np.linalg.eigvalsh(np.corrcoef(z.T))[::-1])
cut = np.quantile(null,.95,axis=0)
m = next(i for i in range(30) if eig[i]<=cut[i])
tables['Song_song'] = pd.DataFrame({'Quan sát':eig,'P95':cut},index=range(1,31))
inv = np.linalg.inv(R)
partial = -inv/np.sqrt(np.outer(inv.diagonal(),inv.diagonal()))
mask = ~np.eye(30,dtype=bool)
ss = (R[mask]**2).sum()
kmo = ss/(ss+(partial[mask]**2).sum())
h = 1-1/inv.diagonal()
for _ in range(1000):
    reduced = R.copy()
    np.fill_diagonal(reduced,h)
    w,v = np.linalg.eigh(reduced)
    L = v[:,-m:]*np.sqrt(w[-m:])
    new = (L**2).sum(axis=1)
    if np.max(abs(new-h))<1e-8:
        break
    h = new
else:
    raise RuntimeError('PAF')
T = np.eye(m)
last = 0
for _ in range(1000):
    A = L@T
    u,s,vt = np.linalg.svd(L.T@(A**3-A*(A**2).mean(axis=0)))
    T = u@vt
    if s.sum()-last<1e-10:
        break
    last = s.sum()
else:
    raise RuntimeError('Varimax')
A = L@T
A *= np.sign(A.sum(axis=0))
A = A[:,np.argsort(np.argmax(np.abs(A),axis=0))]
tables['Tai'] = pd.DataFrame(A,index=X.columns,columns=[f'F{i+1}' for i in range(m)])
tables['EFA'] = pd.DataFrame({'KMO':[kmo],'Số nhân tố':[m],'Phương sai':[new.mean()]})
print(tables['Song_song'].head(6),tables['EFA'],tables['Tai'].round(3))
# Xuất hình và bảng
colors = ['#126863','#27578C','#B75522']
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
def axes(height=3.4):
    return plt.subplots(figsize=(7.6,height),layout='constrained')[1]
def save(i):
    plt.savefig(folder/f'Hinh_3_{i}.png',dpi=265,bbox_inches='tight')
    plt.close()
for i,series,labels in [(1,df.Q04,['Facebook','Zalo','TikTok']),(3,y,names)]:
    counts = np.bincount(series)
    ax = axes(2.5)
    bars = ax.barh(labels,counts,color=colors,height=.56)
    ax.bar_label(bars,labels=[f'{n} ({n/5:.1f}%)' for n in counts],padding=5)
    ax.set(xlim=(0,max(counts)*1.35),xlabel='Số phiếu')
    ax.invert_yaxis()
    save(i)
ax = axes()
bars = ax.barh(['G1 · Chia sẻ','G2 · Quyền riêng tư','G3 · Bảo mật','G4 · Tương tác',
                'G5 · Nhận thức và ứng phó'],G.mean(),color=colors[1],height=.62)
ax.bar_label(bars,fmt='%.3f',padding=5)
ax.invert_yaxis()
ax.set(xlim=(0,4),xlabel='Điểm rủi ro trung bình sau quy đổi')
save(2)
ax = axes(3.8)
cm = tables['CM_RF'].values
ax.imshow(cm,cmap='Blues')
for (i,j),val in np.ndenumerate(cm):
    ax.text(j,i,str(val),ha='center',va='center',fontsize=14,color='white' if val>44 else 'black')
ax.set_xticks(range(3),names)
ax.set_yticks(range(3),names)
ax.set(xlabel='Nhãn dự đoán',ylabel='Nhãn theo điểm')
save(4)
ax = axes(4)
aucs = {}
for key in models:
    values = []
    for j,n in enumerate(names):
        f,t,_ = roc_curve(y[test]==j,tables['P_'+key][n])
        values.append(auc(f,t))
        if key=='RF':
            ax.plot(f,t,color=colors[j],ls=['-','--',':'][j],lw=2.3,
                    label=f'{n} (AUC = {values[-1]:.4f})')
    aucs[key] = values+[np.mean(values)]
tables['AUC'] = pd.DataFrame(aucs,index=names+['Macro'])
print(tables['AUC'])
ax.plot([0,1],[0,1],color='gray',ls='--')
ax.set(xlabel='Tỷ lệ dương tính giả',ylabel='Tỷ lệ dương tính thật')
ax.legend(loc='lower right')
save(5)
for i,key in enumerate(importance,6):
    ax = axes(5)
    values = importance[key].nlargest(15).sort_values()
    bars = ax.barh(values.index,values,color=colors[i-6],height=.68)
    ax.bar_label(bars,fmt='%.4f',padding=4,fontsize=9)
    ax.set(xlim=(0,1.2*values.max()),xlabel=['Mức giảm tạp chất Gini chuẩn hóa','Trung bình |SHAP|'][i-6])
    save(i)
ax = axes()
scores = cv.iloc[:,:6]
ax.errorbar(scores.columns.to_numpy(dtype=int),scores.mean(),yerr=scores.std(),fmt='o-',capsize=5,color=colors[1])
ax.set(xlabel='Số chỉ báo',ylabel='Macro-F1 trung bình ± SD',ylim=(0,.8))
ax.set_xticks(scores.columns.to_numpy(dtype=int))
ax.grid(axis='y',alpha=.25)
save(8)
tables['CV_tong_hop'] = cv.agg(['mean','std']).T
tables['Kiem_tra'] = pd.DataFrame({'Giá trị':[len(df),df.duplicated().sum(),X.duplicated().sum(),
    (df.Q02==0).sum(),len(train),len(test),best,(paired.RF==paired.get("RF_k",paired.RF)).sum()]},
    index=['Phiếu','Trùng Q01–36 ngoài lần đầu','Trùng Q07–36 ngoài lần đầu',
           'Dưới 18 tuổi','Train','Test','k','RF và RF_k cùng nhãn'])
from openpyxl.styles import PatternFill,Font
from openpyxl.utils import get_column_letter
with pd.ExcelWriter(folder/'Ket_qua.xlsx',engine='openpyxl') as writer:
    for title,tab in tables.items():
        tab.to_excel(writer,sheet_name=title)
        sheet = writer.sheets[title]
        sheet.freeze_panes='B2'
        sheet.auto_filter.ref=sheet.dimensions
        for j,col in enumerate(sheet.columns,1):
            col[0].fill = PatternFill('solid',fgColor='174C68')
            col[0].font = Font(color='FFFFFF',bold=True)
            for cell in col[1:]:
                if isinstance(cell.value,float):
                    cell.number_format='0.00000'
            sheet.column_dimensions[get_column_letter(j)].width = min(135,max(9,max(
                len(str(c.value)) if isinstance(c.value,str) else 9 for c in col)+3))
print(tables['Kiem_tra'])
