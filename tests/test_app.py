from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_demo_depth_profile_and_rules():
    a=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=30).run()
    assert not a.exception and len(a.metric)==3
    initial=a.metric[0].value
    a.selectbox[0].set_value(4)
    a.slider[0].set_value(900)
    a.checkbox[0].check().run()
    assert not a.exception and a.metric[0].value!=initial
    assert len(a.dataframe[0].value)<=4
    assert 'pages' in a.code[0].value
