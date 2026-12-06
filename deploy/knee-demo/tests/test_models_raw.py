import copy
import hashlib
import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from knee_demo.bundle import admit_release, restricted_load, validate_bundle
from knee_demo.common import AppError, write_json, sha256_file
from knee_demo.exports import CSV_COLUMNS, result_csv, summarize
from knee_demo.forest import forest_mean, peak_from_minimum_rom, predict_batch, validate_forest
from knee_demo.raw import FeatureBatch, extract_features, parse_raw, validate_and_segment
from tests.fixtures import expected_fixture, leaf_tree, profile, raw_csv


@pytest.mark.parametrize("newline",["\n","\r\n"])
@pytest.mark.parametrize("bom",[False,True])
@pytest.mark.parametrize("final",[False,True])
def test_raw_variants(settings,tmp_path,newline,bom,final):
    path=tmp_path/"input.csv"; path.write_bytes(raw_csv(newline,bom,final))
    assert parse_raw(path,settings).row_count==25
    batch=extract_features(validate_and_segment(path,profile(),settings),profile())
    expected_items,expected_features,_=expected_fixture()
    assert batch.items==expected_items
    np.testing.assert_allclose(batch.values,expected_features,rtol=1e-7,atol=1e-8)


@pytest.mark.parametrize("mutation",["header","width","quote","nonfinite","timestamp","partial","encoding","late"])
def test_whole_raw_rejection(settings,tmp_path,mutation):
    data=raw_csv()
    if mutation=="header": data=data.replace(b"Left Arduino Timestamp",b"Wrong Arduino Timestamp",1)
    if mutation=="width": data += b"broken,row\r\n"
    if mutation=="quote": data += b'"unfinished\r\n'
    if mutation=="nonfinite": data=data.replace(b",100.0,",b",NaN,",1)
    if mutation=="timestamp": data=data.replace(b"2026-11-15T00:00:00+00:00",b"invalid",1)
    if mutation=="partial": data=data.replace(b",100.0,",b",,",1)
    if mutation=="encoding": data+=b"\xff"
    if mutation=="late": data=data[:-8]+b"invalid\r\n"
    path=tmp_path/"input.csv";path.write_bytes(data)
    with pytest.raises(AppError): parse_raw(path,settings)


def test_limits(settings,tmp_path):
    path=tmp_path/"input.csv";path.write_bytes(raw_csv())
    with pytest.raises(AppError): parse_raw(path,replace(settings,max_raw_rows=24))
    with pytest.raises(AppError): parse_raw(path,replace(settings,max_file_bytes=10))
    with pytest.raises(AppError): parse_raw(path,replace(settings,max_field_bytes=3))
    with pytest.raises(AppError): parse_raw(path,replace(settings,max_record_bytes=100))


def test_quality_and_no_silent_unilateral_fallback(settings,tmp_path):
    import csv,io
    rows=list(csv.reader(io.StringIO(raw_csv().decode())))
    for row in rows[7:]:
        for index in list(range(10,20))+[21]: row[index]=""
    output=io.StringIO(newline="");csv.writer(output).writerows(rows)
    path=tmp_path/"missing.csv";path.write_text(output.getvalue())
    assert parse_raw(path,settings).row_count==25
    with pytest.raises(AppError,match="RECORDING_QUALITY_INVALID"):
        validate_and_segment(path,profile(),settings)
    with pytest.raises(ValueError):
        altered=profile();altered["required_signals_by_stage"]["segmentation"].append("L.thigh.quaternion")
        validate_and_segment(path,altered,settings)


def test_valid_rest_is_not_bad_sensor(settings,tmp_path,release):
    path=tmp_path/"rest.csv";path.write_bytes(raw_csv(negative_only=True))
    batch=extract_features(validate_and_segment(path,profile(),settings),profile())
    rows=predict_batch(batch,release)
    assert rows and all(r["exercise"]["label"]=="none_detected" for r in rows)
    assert all(r["flexion"]["value_deg"] is None for r in rows)
    assert summarize(rows,"test")["outcome"]=="none_detected"


def test_split_equality_and_probability_mean(release):
    x=np.zeros((3,22));x[:,9]=[10,10.000001,0]
    p=forest_mean(x,release["classifier"],True)
    np.testing.assert_allclose(p,[[0,0,0,1],[.9,.05,.025,.025],[0,0,0,1]])
    raw = forest_mean(x,release["regressor"],False)
    np.testing.assert_allclose(raw,[[15,65],[15,65],[15,65]])
    np.testing.assert_allclose(peak_from_minimum_rom(raw),[80,80,80])


@pytest.mark.parametrize("defect",["cycle","unreachable","bool","probability","nan","shared","target","three_classes"])
def test_invalid_forests(release,defect):
    bundle=copy.deepcopy(release)
    head=bundle["classifier"];tree=head["trees"][0]
    if defect=="cycle":tree["children_left"][0]=0
    if defect=="unreachable":
        for key,val in tree.items():val.append(val[-1])
    if defect=="bool":tree["feature_index"][0]=True
    if defect=="probability":tree["leaf_value"][1]=[.1,.1,.1,.1]
    if defect=="nan":tree["threshold"][0]=float("nan")
    if defect=="shared":tree["children_right"][0]=1
    if defect=="target":bundle["regressor"]["target"]="rom_deg"
    if defect=="three_classes":head["classes"]=head["classes"][:3]
    with pytest.raises(ValueError):validate_bundle(bundle)


def test_ties_uncertainty_and_background_do_not_regress(release):
    items,features,_=expected_fixture()
    test=copy.deepcopy(release)
    test["classifier"]["trees"]=[leaf_tree([.5,.5,0.,0.])]
    batch=FeatureBatch(items,np.array(features),[],0,0)
    rows=predict_batch(batch,test)
    assert all(r["exercise"]["status"]=="abstained" and r["flexion"]["value_deg"] is None for r in rows)
    assert summarize(rows,"test")["outcome"]=="uncertain"
    test["classifier"]["trees"]=[leaf_tree([1.,0.,0.,0.])]
    rows=predict_batch(batch,test)
    for row in rows:
        assert (row["flexion"]["status"]=="predicted")== (row["segment_kind"]=="repetition_candidate")
    summary=summarize(rows,"test")
    assert sum(g["repetition_count"] for g in summary["groups"])==2


def test_outside_domain_abstains_only_regression(release):
    items,features,_=expected_fixture()
    bundle=copy.deepcopy(release)
    bundle["preprocessing"]["regression_feature_ranges"]=[[0.,0.] for _ in range(22)]
    rows=predict_batch(FeatureBatch(items,np.array(features),[],0,0),bundle)
    assert any(row["exercise"]["label"]=="heel_slide" for row in rows)
    assert all(row["flexion"]["value_deg"] is None for row in rows)


@pytest.mark.parametrize("payload",[pickle.dumps(Path("should_never_be_constructed")),pickle.dumps({"x":float("nan")}),
                                  pickle.dumps({})+b"trailing"])
def test_restricted_pickle_rejects(tmp_path,payload):
    path=tmp_path/"hostile.pkl";path.write_bytes(payload)
    with pytest.raises(ValueError):restricted_load(path,hashlib.sha256(payload).hexdigest())


def test_default_service_rejects_test_approval(settings,release):
    with pytest.raises(ValueError):admit_release(settings.release_dir,replace(settings,allow_test_release=False))
    assert admit_release(settings.release_dir,settings)["bundle_id"].startswith("TEST_ONLY")
    (settings.release_dir/"synthetic.csv").write_bytes(b"changed")
    with pytest.raises(ValueError):admit_release(settings.release_dir,settings)


def test_export_exact_columns_nulls_and_formula_guard():
    import csv,io,json
    _,_,rows=expected_fixture()
    summary=summarize(rows,"=formula-like free text")
    metadata={"target_provenance":"simulated","model_bundle_version":"test","processing_version":"test",
              "applicability":"=formula-like free text"}
    raw=result_csv({"id":"test","recorded_at":None,"created_at":"2026-11-15T00:00:00Z"},rows,summary,[],metadata)
    assert raw.endswith(b"\r\n") and not raw.startswith(b"\xef\xbb\xbf")
    reader=csv.DictReader(io.StringIO(raw.decode(),newline=""))
    result=list(reader)
    assert reader.fieldnames==CSV_COLUMNS and len(result)==11
    assert result[0]["row_type"]=="session" and result[0]["recorded_at"]==""
    assert result[0]["applicability"].startswith("'=")
    assert result[1]["peak_flexion_deg"]==""
    assert json.loads(result[0]["summary_json"])==summary
    assert result[1]["probabilities_calibrated"]=="false"

