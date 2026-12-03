import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from model import FEATURES,features,labeled,values,setup,distill,evaluate,train_teacher

@pytest.fixture(scope='module')
def experiment(): return setup()


def test_reproducible_disjoint_feature_generation():
    a,y=labeled(100,17);b,yb=labeled(100,17)
    pd.testing.assert_frame_equal(a,b);pd.testing.assert_series_equal(y,yb)
    assert set(a.index).isdisjoint(features(100,23).index)
    assert list(a)==FEATURES and (y>0).all()


@pytest.mark.parametrize('bad',[pd.DataFrame(),pd.DataFrame([[0,1,0,1]],columns=FEATURES),pd.DataFrame([[1,1,0,np.nan]],columns=FEATURES),pd.DataFrame([[1,1.5,0,1]],columns=FEATURES)])
def test_invalid_inputs(bad):
    with pytest.raises(ValueError): values(bad)


def test_teacher_and_student_training_boundaries(monkeypatch):
    import model
    original_teacher=HistGradientBoostingRegressor.fit
    original_student=DecisionTreeRegressor.fit
    original_distill=model.distill
    calls=[];expected=[]
    def teacher_fit(self,x,y,*args,**kwargs):
        assert x.shape==(1000,4) and len(y)==1000
        calls.append('teacher');return original_teacher(self,x,y,*args,**kwargs)
    def checked_distill(teacher,frame,depth):
        assert list(frame)==FEATURES and len(frame)==600
        assert all(str(i).startswith('s23-') for i in frame.index)
        before=teacher.predict(values(frame));expected.append(before)
        student=original_distill(teacher,frame,depth)
        assert np.array_equal(before,teacher.predict(values(frame)))
        return student
    def student_fit(self,x,y,*args,**kwargs):
        assert x.shape==(600,4) and np.array_equal(y,expected[-1])
        calls.append('student');return original_student(self,x,y,*args,**kwargs)
    monkeypatch.setattr(HistGradientBoostingRegressor,'fit',teacher_fit)
    monkeypatch.setattr(DecisionTreeRegressor,'fit',student_fit)
    monkeypatch.setattr(model,'distill',checked_distill)
    exp=setup()
    assert calls==['teacher','student']
    sets=[set(f.index) for f in [exp.train,exp.distillation,exp.test]]
    assert sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2])
    evaluate(exp)
    assert calls==['teacher','student']


def test_student_leaf_is_mean_of_teacher_targets(experiment):
    exp=experiment;x=values(exp.distillation)
    leafs=exp.student.apply(x);targets=exp.teacher.predict(x)
    for leaf in np.unique(leafs):
        assert exp.student.tree_.value[leaf,0,0]==pytest.approx(targets[leafs==leaf].mean())
    assert exp.student.get_depth()<=3 and exp.student.get_n_leaves()<=8


def test_trace_matches_real_path_and_prediction(experiment):
    exp=experiment
    for i in [0,19,100,399]:
        row=exp.test.iloc[[i]];path,leaf,pred=exp.trace(row)
        x=values(row);tree=exp.student.tree_
        assert leaf==exp.student.apply(x)[0]
        assert pred==pytest.approx(exp.student.predict(x)[0])
        assert path.node.tolist()==exp.student.decision_path(x).indices[:-1].tolist()
        for _,step in path.iterrows():
            current=float(row.iloc[0][step.feature])
            assert (current<=step.threshold)==(step.condition_taken=='<=')
        assert tree.children_left[leaf]==-1
    with pytest.raises(ValueError): exp.trace(exp.test.head(2))


def test_teacher_outcomes_change_fitted_predictions():
    x,y=labeled(200,17);test=features(50,31)
    a=train_teacher(x,y);b=train_teacher(x,y+10)
    assert np.allclose(b.predict(values(test))-a.predict(values(test)),10,atol=.001)
    with pytest.raises(ValueError): train_teacher(x,y.iloc[::-1])
    with pytest.raises(ValueError): distill(a,test,8)


def test_evaluation_fidelity_is_distinct_from_outcome_error(experiment):
    report,audit=evaluate(experiment)
    assert len(audit)==400 and np.isfinite(audit.to_numpy()).all()
    assert report['student_mae_vs_teacher']==pytest.approx(audit.absolute_teacher_gap.mean())
    assert report['teacher_mae_vs_outcome']<report['mean_baseline_mae_vs_outcome']
    assert report['student_mae_vs_teacher']>=0 and report['p95_absolute_teacher_gap']>=0
    assert 'pages' in experiment.rules() and 'value:' in experiment.rules()
