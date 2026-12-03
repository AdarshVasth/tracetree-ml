"""A small global surrogate tree trained on a teacher's predictions."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor,export_text
from sklearn.metrics import mean_absolute_error

FEATURES=['pages','images','duplex','quality']
BOUNDS=np.array([[1,1000],[0,50],[0,1],[0,2]])


def values(frame):
    if not isinstance(frame,pd.DataFrame) or list(frame.columns)!=FEATURES:
        raise ValueError('Expected pages, images, duplex, quality in that order')
    x=frame.to_numpy(dtype=float)
    if not len(x) or not np.isfinite(x).all() or ((x<BOUNDS[:,0])|(x>BOUNDS[:,1])|(x!=np.floor(x))).any():
        raise ValueError('Require finite integer features inside documented bounds')
    return x


def features(n=1000,seed=17):
    if not isinstance(n,int) or not 20<=n<=5000:
        raise ValueError('n must be an integer from 20 to 5000')
    rng=np.random.default_rng(seed)
    return pd.DataFrame({'pages':rng.integers(1,1001,n),'images':rng.integers(0,51,n),
                         'duplex':rng.integers(0,2,n),'quality':rng.integers(0,3,n)},
                         index=[f's{seed}-{i}' for i in range(n)])


def labeled(n,seed):
    frame=features(n,seed);x=values(frame)
    mean=5+.03*x[:,0]+.2*x[:,1]+2*x[:,2]+5*x[:,3]+.01*x[:,0]*x[:,3]
    mean+=4*np.sin(x[:,0]/150)+3*((x[:,1]>15)&(x[:,3]==2))
    y=np.maximum(1,mean+np.random.default_rng(seed+1000).normal(0,1,n))
    return frame,pd.Series(y,index=frame.index,name='duration_min')


def train_teacher(frame,target):
    x=values(frame)
    if not isinstance(target,pd.Series) or not target.index.equals(frame.index):
        raise ValueError('Target must have the same ordered index')
    y=target.to_numpy(dtype=float)
    if not np.isfinite(y).all() or (y<0).any():
        raise ValueError('Target durations must be finite and nonnegative')
    teacher=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=15,
                learning_rate=.1,early_stopping=False,random_state=7)
    teacher.fit(x,y)
    return teacher


def distill(teacher,unlabeled,depth=3):
    if depth not in (2,3,4):
        raise ValueError('Choose student depth 2, 3 or 4')
    x=values(unlabeled)
    targets=teacher.predict(x)
    student=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=20,random_state=7)
    student.fit(x,targets)
    return student


@dataclass
class Experiment:
    teacher: HistGradientBoostingRegressor
    student: DecisionTreeRegressor
    train: pd.DataFrame
    train_y: pd.Series
    distillation: pd.DataFrame
    test: pd.DataFrame
    test_y: pd.Series

    def predict(self,frame):
        x=values(frame)
        return pd.DataFrame({'teacher_minutes':self.teacher.predict(x),
                             'student_minutes':self.student.predict(x)},index=frame.index)

    def rules(self):
        return export_text(self.student,feature_names=FEATURES,decimals=6,max_depth=10)

    def trace(self,frame):
        x=values(frame)
        if len(x)!=1:
            raise ValueError('Trace exactly one input row')
        tree=self.student.tree_
        path=self.student.decision_path(x).indices
        leaf=int(self.student.apply(x)[0])
        rows=[]
        for node in path:
            feature=int(tree.feature[node])
            if feature<0: continue
            threshold=float(tree.threshold[node]);observed=float(x[0,feature])
            rows.append({'node':int(node),'feature':FEATURES[feature],'input_value':observed,
                         'condition_taken':'<=' if observed<=threshold else '>',
                         'threshold':threshold})
        return pd.DataFrame(rows),leaf,float(tree.value[leaf,0,0])


def setup(depth=3):
    train,y=labeled(1000,17)
    unlabeled=features(600,23)  # no true target is generated or supplied for these rows
    test,test_y=labeled(400,31)
    teacher=train_teacher(train,y)
    student=distill(teacher,unlabeled,depth)
    return Experiment(teacher,student,train,y,unlabeled,test,test_y)


def evaluate(exp):
    p=exp.predict(exp.test)
    gap=np.abs(p.student_minutes-p.teacher_minutes)
    summary={'train_rows':len(exp.train),'distillation_rows':len(exp.distillation),'test_rows':len(exp.test),
        'student_depth':int(exp.student.get_depth()),'student_leaves':int(exp.student.get_n_leaves()),
        'teacher_mae_vs_outcome':float(mean_absolute_error(exp.test_y,p.teacher_minutes)),
        'student_mae_vs_outcome':float(mean_absolute_error(exp.test_y,p.student_minutes)),
        'mean_baseline_mae_vs_outcome':float(mean_absolute_error(exp.test_y,np.full(len(p),exp.train_y.mean()))),
        'student_mae_vs_teacher':float(gap.mean()),'p95_absolute_teacher_gap':float(np.quantile(gap,.95))}
    return summary,exp.test.join(exp.test_y).join(p).assign(absolute_teacher_gap=gap)
