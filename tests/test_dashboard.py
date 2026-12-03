import io
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from spectraseek.dataset import simulate

DASHBOARD = Path(__file__).resolve().parents[1] / 'dashboard.py'


def test_synthetic_dashboard_and_measured_empty_states():
    app = AppTest.from_file(str(DASHBOARD), default_timeout=60).run()
    assert not app.exception
    assert {metric.label for metric in app.metric} >= {'Sites', 'Held-out sessions'}
    assert any(tab.label == 'Adaptive replay' for tab in app.tabs)
    assert app.selectbox[1].options

    for mode, message in (
        ('Measured pilot', 'Upload two pilot CSVs'),
        ('Measured survey', 'Upload a complete measured survey'),
    ):
        app.sidebar.radio[0].set_value(mode).run()
        assert not app.exception
        assert any(message in info.value for info in app.info)
        assert not app.metric


def test_measured_survey_upload_reaches_evaluation(monkeypatch):
    data = simulate(sessions=8, sites=2, targets=2).assign(source='measured')
    csv = data.to_csv(index=False).encode('utf-8')
    app = AppTest.from_file(str(DASHBOARD), default_timeout=60).run()

    monkeypatch.setattr(st.sidebar, 'file_uploader', lambda *args, **kwargs: io.BytesIO(csv))
    app.sidebar.radio[0].set_value('Measured survey').run()

    assert not app.exception
    assert not app.error
    assert {metric.label: metric.value for metric in app.metric} == {
        'Survey records': '32', 'Sites': '2', 'Targets': '2', 'Held-out sessions': '2',
    }
    assert any(tab.label == 'ML evaluation' for tab in app.tabs)


@pytest.mark.parametrize('scenario', ['insufficient', 'invalid', 'supported'])
def test_measured_pilot_dashboard(tmp_path, scenario):
    from test_pilot import write_matched_rounds, write_pilot

    first, second = tmp_path / 'a.csv', tmp_path / 'b.csv'
    write_pilot(first, 'S01', [1, 50], 'networkmanager')
    write_pilot(second, 'S02', [0], 'windows-wlan')
    if scenario == 'supported':
        write_matched_rounds(first, second)
    if scenario == 'invalid':
        second.write_text('bad,columns\n')
    app = AppTest.from_string(
        f"""import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import streamlit
files = [Path({str(first)!r}), Path({str(second)!r})]
with patch.object(streamlit.sidebar, 'radio', return_value='Measured pilot'), patch.object(
    streamlit.sidebar, 'file_uploader',
    side_effect=[SimpleNamespace(getvalue=file.read_bytes) for file in files],
):
    runpy.run_path({str(DASHBOARD)!r})
""",
        default_timeout=30,
    ).run()
    assert not app.exception
    if scenario == 'invalid':
        assert 'Unexpected pilot CSV columns' in app.error[0].value
        assert not app.metric
        return
    assert not app.error
    if scenario == 'supported':
        assert any('Exploratory scores' in entry.value for entry in app.info)
        assert not app.warning
        return
    assert {metric.label: metric.value for metric in app.metric} == {
        'S01 scans': '2', 'S02 scans': '1', 'Candidate pairs': '1', 'Unmatched scans': '1',
    }
    assert any('at least 4' in warning.value for warning in app.warning)
