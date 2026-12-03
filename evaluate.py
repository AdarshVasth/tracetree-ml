import json
from pathlib import Path
import pandas as pd
from model import setup,evaluate

if __name__=='__main__':
    out=Path(__file__).resolve().parent/'data';out.mkdir(exist_ok=True)
    reports=[]
    for depth in [2,3,4]:
        exp=setup(depth);report,audit=evaluate(exp);reports.append(report)
        if depth==3:
            exp.train.join(exp.train_y).head(100).to_csv(out/'sample_teacher_train.csv',index_label='synthetic_row',float_format='%.6f')
            exp.distillation.assign(teacher_target=exp.teacher.predict(exp.distillation.to_numpy())).head(100).to_csv(out/'sample_distillation.csv',index_label='synthetic_row',float_format='%.6f')
            audit.head(100).to_csv(out/'sample_test_predictions.csv',index_label='synthetic_row',float_format='%.6f')
            (out/'student_rules_depth3.txt').write_text(exp.rules())
    (out/'metrics.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports,indent=2))
